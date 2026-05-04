"""
src/preprocessing.py
====================
Full preprocessing pipeline:
  • Drop irrelevant / high-null columns
  • Impute missing values
  • Encode categorical variables
  • Scale numeric features
  • Handle class imbalance (SMOTE / under-sampling)
  • Train / validation / test split

Usage:
    from src.preprocessing import Preprocessor
    pp = Preprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(df)
    joblib.dump(pp.pipeline, 'models/pipeline.pkl')
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)

ROOT       = Path(__file__).resolve().parent.parent
MODEL_DIR  = ROOT / "models"

# ─── Constants ───────────────────────────────────────────────────
# Columns to always drop (meta / label columns not used as features)
DROP_ALWAYS = [
    "label1", "label2", "label3",
    "device_name", "timestamp", "Timestamp",
    "src_ip", "dst_ip", "Source_IP", "Destination_IP",
    "src_port", "dst_port",
]

# Max null fraction before dropping a column
NULL_THRESH = 0.50

# Minimum variance to keep a feature
VAR_THRESH  = 1e-8

# Train / val / test split ratios
SPLIT_TEST  = 0.15
SPLIT_VAL   = 0.15   # of remaining after test split

RANDOM_SEED = 42


class Preprocessor:
    """
    End-to-end sklearn-compatible preprocessing pipeline.

    Attributes
    ----------
    pipeline : sklearn.pipeline.Pipeline | None
        Fitted sklearn Pipeline (imputer → scaler). Save with joblib.
    feature_names : list[str]
        Names of features after preprocessing.
    label_encoder : sklearn.preprocessing.LabelEncoder
        Fitted encoder for the binary label (label1).
    """

    def __init__(self, scaler: str = "standard"):
        """
        Parameters
        ----------
        scaler : {'standard', 'minmax'}
            Scaling strategy for numeric features.
        """
        self.scaler_type   = scaler
        self.pipeline      = None
        self.feature_names = []
        self.label_encoder = LabelEncoder()
        self._drop_cols    = []

    # ── Main API ──────────────────────────────────────────────────

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_col: str = "label1",
        balance: bool = True,
    ):
        """
        Full pipeline: clean → encode → split → scale → (optionally balance).

        Returns
        -------
        X_train, X_val, X_test : np.ndarray
        y_train, y_val, y_test : np.ndarray  (int-encoded 0/1)
        """
        logger.info("=== Preprocessing start: %d rows, %d cols ===", *df.shape)

        # 1. Select feature matrix
        X_raw, y_raw = self._extract_features(df, target_col)

        # 2. Encode labels
        y = self.label_encoder.fit_transform(y_raw)
        logger.info("Label classes: %s", list(self.label_encoder.classes_))

        # 3. Split BEFORE fitting the pipeline (prevents data leakage)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_raw, y, test_size=SPLIT_TEST, random_state=RANDOM_SEED, stratify=y
        )
        val_frac = SPLIT_VAL / (1 - SPLIT_TEST)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_frac, random_state=RANDOM_SEED, stratify=y_temp
        )

        # 4. Fit pipeline on training data only
        self.pipeline = self._build_pipeline(X_train)
        self.pipeline.fit(X_train)

        X_train_pp = self.pipeline.transform(X_train)
        X_val_pp   = self.pipeline.transform(X_val)
        X_test_pp  = self.pipeline.transform(X_test)

        # 5. Optional balancing (only on training split)
        if balance:
            X_train_pp, y_train = self._balance(X_train_pp, y_train)

        logger.info(
            "Split sizes — Train: %d | Val: %d | Test: %d",
            len(X_train_pp), len(X_val_pp), len(X_test_pp),
        )
        logger.info(
            "Train class dist — %s",
            dict(zip(*np.unique(y_train, return_counts=True)))
        )

        # Save pipeline
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, MODEL_DIR / "pipeline.pkl")
        logger.info("Pipeline saved → models/pipeline.pkl")

        return X_train_pp, X_val_pp, X_test_pp, y_train, y_val, y_test

    def transform(self, df: pd.DataFrame, target_col: str = "label1"):
        """Transform new data using the already-fitted pipeline."""
        if self.pipeline is None:
            raise RuntimeError("Call fit_transform() first, or load a saved pipeline.")
        X_raw, y_raw = self._extract_features(df, target_col)
        y = self.label_encoder.transform(y_raw)
        return self.pipeline.transform(X_raw), y

    # ── Internal helpers ──────────────────────────────────────────

    def _extract_features(self, df: pd.DataFrame, target_col: str):
        """Drop non-feature columns and return X, y."""
        drop = [c for c in DROP_ALWAYS if c in df.columns]
        X_raw = df.drop(columns=drop, errors="ignore")

        # Drop high-null columns
        null_frac = X_raw.isnull().mean()
        high_null = null_frac[null_frac > NULL_THRESH].index.tolist()
        if high_null:
            logger.info("Dropping %d high-null columns: %s…", len(high_null), high_null[:5])
        X_raw = X_raw.drop(columns=high_null, errors="ignore")

        # Keep only numeric + one-hot-able object columns
        num_cols  = X_raw.select_dtypes(include="number").columns.tolist()
        cat_cols  = [c for c in X_raw.select_dtypes(include="object").columns
                     if X_raw[c].nunique() < 30 and c not in drop]
        X_raw = X_raw[num_cols + cat_cols]

        # One-hot encode low-cardinality categoricals
        if cat_cols:
            X_raw = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True)

        # Drop near-zero-variance columns
        variances = X_raw.var(numeric_only=True)
        low_var   = variances[variances < VAR_THRESH].index.tolist()
        if low_var:
            logger.info("Dropping %d low-variance columns", len(low_var))
        X_raw = X_raw.drop(columns=low_var, errors="ignore")

        self.feature_names = X_raw.columns.tolist()
        logger.info("Feature matrix: %d features", len(self.feature_names))

        y_raw = df[target_col].values
        return X_raw, y_raw

    def _build_pipeline(self, X: pd.DataFrame) -> Pipeline:
        """Build sklearn Pipeline: imputer → scaler."""
        scaler = (
            StandardScaler() if self.scaler_type == "standard" else MinMaxScaler()
        )
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  scaler),
        ])
        return pipeline

    def _balance(self, X: np.ndarray, y: np.ndarray):
        """
        Balance classes using SMOTE if available, else random under-sampling.
        """
        counts = dict(zip(*np.unique(y, return_counts=True)))
        logger.info("Class distribution before balancing: %s", counts)
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(random_state=RANDOM_SEED, k_neighbors=3)
            X_res, y_res = sm.fit_resample(X, y)
            logger.info("SMOTE applied → %d samples", len(X_res))
        except ImportError:
            logger.warning("imbalanced-learn not installed; using random under-sampling.")
            X_res, y_res = self._undersample(X, y)
        return X_res, y_res

    @staticmethod
    def _undersample(X: np.ndarray, y: np.ndarray):
        """Random majority-class under-sampling."""
        classes, counts = np.unique(y, return_counts=True)
        min_count = counts.min()
        idx_keep  = []
        rng = np.random.default_rng(RANDOM_SEED)
        for cls in classes:
            idx_cls = np.where(y == cls)[0]
            chosen  = rng.choice(idx_cls, size=min_count, replace=False)
            idx_keep.append(chosen)
        idx_keep = np.concatenate(idx_keep)
        rng.shuffle(idx_keep)
        return X[idx_keep], y[idx_keep]


def get_feature_names(pipeline_path: str = None) -> list:
    """Load feature names from a saved pipeline."""
    path = Path(pipeline_path or (MODEL_DIR / "pipeline.pkl"))
    if not path.exists():
        return []
    pp = joblib.load(path)
    return getattr(pp, "feature_names_in_", [])
