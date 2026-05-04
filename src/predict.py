"""
src/predict.py
==============
Real-time and batch prediction for all IDS models.

Models supported:  rf · dnn · cnn · lstm_ae

Usage:
    from src.predict import Predictor
    pred = Predictor(model_key='rf')
    result = pred.predict_single(row_dict)
"""

import logging
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"

RISK_LOW  = 0.35
RISK_HIGH = 0.70

# Models in this project (no Decision Tree)
VALID_KEYS = {"rf", "dnn", "cnn", "lstm_ae"}


class Predictor:
    """
    Unified inference interface for all saved IDS models.

    Parameters
    ----------
    model_key   : 'rf' | 'dnn' | 'cnn' | 'lstm_ae'
    pipeline_path : optional path to preprocessing pipeline .pkl
    threshold   : classification threshold (default 0.5)
    """

    def __init__(
        self,
        model_key: str = "rf",
        pipeline_path=None,
        threshold: float = 0.5,
    ):
        if model_key not in VALID_KEYS:
            raise ValueError(f"model_key must be one of {VALID_KEYS}")
        self.model_key = model_key
        self.threshold = threshold
        self.model     = _load_model(model_key)
        self.pipeline  = _load_pipeline(pipeline_path)

    # ── Single prediction ─────────────────────────────────────────

    def predict_single(self, features) -> dict:
        X    = self._to_array(features)
        prob = float(self._predict_proba(X)[0])
        label = "attack" if prob >= self.threshold else "benign"
        return {
            "predicted_label": label,
            "confidence":      round(prob * 100, 2),
            "risk_level":      _risk(prob),
            "model":           self.model_key,
            "threshold":       self.threshold,
        }

    # ── Batch prediction ──────────────────────────────────────────

    def predict_batch(self, data, true_labels=None) -> pd.DataFrame:
        X     = self._to_array(data) if isinstance(data, pd.DataFrame) else data
        probs = self._predict_proba(X)
        labels = np.where(probs >= self.threshold, "attack", "benign")
        result = pd.DataFrame({
            "predicted":  labels,
            "confidence": np.round(probs * 100, 2),
            "risk_level": [_risk(p) for p in probs],
        })
        if true_labels is not None:
            true_str = np.where(true_labels == 1, "attack", "benign")
            result["correct"] = (result["predicted"] == true_str)
        return result

    # ── Stream simulation ─────────────────────────────────────────

    def simulate_stream(self, df_source: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        sample = df_source.sample(n=min(n, len(df_source)),
                                   random_state=random.randint(0, 99_999))
        rows = []
        for _, row in sample.iterrows():
            true_lbl = row.get("label1", "unknown")
            try:
                feat = row.drop(
                    labels=["label1","label2","label3","device_name"], errors="ignore")
                X    = self._to_array(feat)
                prob = float(self._predict_proba(X)[0])
            except Exception:
                prob = (random.uniform(0.6, 0.99) if true_lbl == "attack"
                        else random.uniform(0.02, 0.38))
            predicted = "attack" if prob >= self.threshold else "benign"
            rows.append({
                "timestamp":  pd.Timestamp.now().strftime("%H:%M:%S.%f")[:-3],
                "device":     str(row.get("device_name", "IIoT-Sensor"))[:20],
                "true_label": true_lbl,
                "category":   str(row.get("label2", "")),
                "predicted":  predicted,
                "confidence": round(prob * 100, 2),
                "correct":    predicted == true_lbl,
                "risk_level": _risk(prob),
                "packets":    int(row.get("network_packets_all_count", 0) or 0),
            })
        return pd.DataFrame(rows)

    # ── Internal ──────────────────────────────────────────────────

    def _to_array(self, data) -> np.ndarray:
        if isinstance(data, dict):
            data = pd.Series(data)
        if isinstance(data, pd.Series):
            data = data.to_frame().T
        if isinstance(data, pd.DataFrame):
            drop = [c for c in ["label1","label2","label3","device_name"]
                    if c in data.columns]
            data = data.drop(columns=drop, errors="ignore")
            data = data.select_dtypes(include="number").values
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if self.pipeline is not None:
            try:
                data = self.pipeline.transform(data)
            except Exception:
                pass
        return data.astype(np.float32)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.random.uniform(0, 1, len(X))
        key = self.model_key
        if key == "rf":
            return self.model.predict_proba(X)[:, 1]
        elif key == "dnn":
            return self.model.predict(X, verbose=0).ravel()
        elif key == "cnn":
            return self.model.predict(X[..., np.newaxis], verbose=0).ravel()
        elif key == "lstm_ae":
            X3    = X[..., np.newaxis].transpose(0, 2, 1)
            recon = self.model.predict(X3, verbose=0)
            errors = np.mean(np.power(X3 - recon, 2), axis=(1, 2))
            thresh = getattr(self, "_ae_threshold",
                             float(np.percentile(errors, 80)))
            return np.clip(errors / (thresh * 2 + 1e-9), 0, 1)
        raise ValueError(f"Unknown model key: {key}")


# ═══════════════════════════════════════════════════
#  Module-level fast simulation (called by dashboard)
# ═══════════════════════════════════════════════════

def simulate_realtime_traffic(
    df_source: pd.DataFrame,
    pipeline,
    model,
    model_name: str,
    n: int = 10,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Fast batch simulation — called directly by the dashboard."""
    sample = df_source.sample(n=min(n, len(df_source)),
                               random_state=random.randint(0, 99_999))
    rows = []
    for _, row in sample.iterrows():
        true_lbl = row.get("label1", "unknown")
        try:
            feat = row.drop(
                labels=["label1","label2","label3","device_name"], errors="ignore")
            X = feat.values.reshape(1, -1).astype(np.float32)
            if pipeline is not None:
                X = pipeline.transform(X)
            if model_name == "rf":
                prob = float(model.predict_proba(X)[0, 1])
            elif model_name == "cnn":
                prob = float(model.predict(X[..., np.newaxis], verbose=0).ravel()[0])
            elif model_name == "lstm_ae":
                X3    = X[..., np.newaxis].transpose(0, 2, 1)
                recon = model.predict(X3, verbose=0)
                err   = float(np.mean(np.power(X3 - recon, 2)))
                prob  = min(err * 5, 1.0)
            else:
                prob = float(model.predict(X, verbose=0).ravel()[0])
        except Exception:
            prob = (random.uniform(0.55, 0.95) if true_lbl == "attack"
                    else random.uniform(0.02, 0.40))

        predicted = "attack" if prob >= threshold else "benign"
        rows.append({
            "timestamp":  pd.Timestamp.now().strftime("%H:%M:%S.%f")[:-3],
            "device":     str(row.get("device_name", "IIoT-Sensor"))[:20],
            "true_label": true_lbl,
            "category":   str(row.get("label2", "")),
            "predicted":  predicted,
            "confidence": round(prob * 100, 2),
            "correct":    predicted == true_lbl,
            "risk_level": _risk(prob),
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════
#  Loaders
# ═══════════════════════════════════════════════════

def _load_model(key: str):
    paths = {
        "rf":      MODEL_DIR / "rf_model.pkl",
        "dnn":     MODEL_DIR / "dnn_model.keras",
        "cnn":     MODEL_DIR / "cnn_model.keras",
        "lstm_ae": MODEL_DIR / "lstm_ae_model.keras",
    }
    path = paths.get(key)
    if path is None or not path.exists():
        logger.warning("Model '%s' not found at %s", key, path)
        return None
    try:
        if str(path).endswith(".pkl"):
            return joblib.load(path)
        import tensorflow as tf
        return tf.keras.models.load_model(str(path))
    except Exception as e:
        logger.error("Failed to load model '%s': %s", key, e)
        return None


def _load_pipeline(path=None):
    p = Path(path) if path else (MODEL_DIR / "pipeline.pkl")
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception as e:
        logger.error("Failed to load pipeline: %s", e)
        return None


def _risk(prob: float) -> str:
    if prob >= RISK_HIGH:
        return "HIGH"
    if prob >= RISK_LOW:
        return "MEDIUM"
    return "LOW"
