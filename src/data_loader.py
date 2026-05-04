"""
src/data_loader.py
==================
Handles dataset discovery, loading, and merging for the
CIC IIoT IDS 2025 dataset (attack_samples_5sec.csv + Benign_samples_5sec.csv).

Usage:
    from src.data_loader import load_dataset
    df = load_dataset()
"""

import os
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data"
ATK_FILE   = DATA_DIR / "attack_samples_5sec.csv"
BEN_FILE   = DATA_DIR / "Benign_samples_5sec.csv"
COMBINED   = DATA_DIR / "combined_dataset.csv"

# ─── Column name mappings ─────────────────────────────────────────
# The raw CSVs may use different casing or naming conventions.
# We normalise to a standard schema.
RENAME_MAP = {
    # Attack category / subtype labels
    "Attack_Category": "label2",
    "attack_category": "label2",
    "Category":        "label2",
    "category":        "label2",
    "Attack_Type":     "label3",
    "attack_type":     "label3",
    "Type":            "label3",
    # Device identifier
    "Device_Name":     "device_name",
    "device":          "device_name",
    "Source_IP":       "device_name",   # fallback
}

# Attack categories present in the dataset
ATTACK_CATEGORIES = [
    "DDoS", "DoS", "Recon", "Web", "Brute Force", "MITM", "Malware",
]


# ══════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════

def load_dataset(force_rebuild: bool = False) -> pd.DataFrame:
    """
    Load the CIC IIoT IDS 2025 dataset.

    Strategy (in order):
    1.  Return cached combined_dataset.csv if it exists (and force_rebuild is False).
    2.  Merge attack_samples_5sec.csv + Benign_samples_5sec.csv if both exist.
    3.  Raise FileNotFoundError with instructions.

    Parameters
    ----------
    force_rebuild : bool
        If True, ignore the cached combined file and re-merge raw CSVs.

    Returns
    -------
    pd.DataFrame
        Merged, label-enriched dataframe ready for preprocessing.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1 ─ Cache hit
    if COMBINED.exists() and not force_rebuild:
        logger.info("Loading cached combined dataset from %s", COMBINED)
        df = pd.read_csv(COMBINED, low_memory=False)
        _validate(df)
        return df

    # 2 ─ Merge from raw files
    if ATK_FILE.exists() and BEN_FILE.exists():
        logger.info("Merging raw CSVs …")
        df = _merge_raw()
        logger.info("Saving combined dataset → %s", COMBINED)
        df.to_csv(COMBINED, index=False)
        return df

    # 3 ─ Failure with help message
    raise FileNotFoundError(
        "\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "  Dataset files not found!\n\n"
        "  Please download from Kaggle:\n"
        "  https://www.kaggle.com/datasets/mryoussefmahdi/cic-iiot-dataset-unb\n\n"
        "  Files needed:\n"
        f"    • {ATK_FILE}\n"
        f"    • {BEN_FILE}\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a summary dictionary for reporting / dashboard."""
    n_total  = len(df)
    n_attack = int((df["label1"] == "attack").sum())
    n_benign = int((df["label1"] == "benign").sum())

    summary = {
        "total_records":  n_total,
        "attack_samples": n_attack,
        "benign_samples": n_benign,
        "attack_pct":     round(n_attack / n_total * 100, 2) if n_total else 0,
        "benign_pct":     round(n_benign / n_total * 100, 2) if n_total else 0,
        "num_features":   df.select_dtypes(include="number").shape[1],
        "num_columns":    df.shape[1],
        "categories":     sorted(df["label2"].dropna().unique().tolist())
                          if "label2" in df.columns else [],
        "devices":        int(df["device_name"].nunique())
                          if "device_name" in df.columns else 0,
        "missing_total":  int(df.isnull().sum().sum()),
    }
    return summary


# ══════════════════════════════════════════════════════════════════
#  INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════

def _load_csv(path: Path, label1: str) -> pd.DataFrame:
    """Load a single CSV, add binary label, and normalise column names."""
    logger.info("  Reading %s …", path.name)
    df = pd.read_csv(path, low_memory=False)

    # Apply rename map
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})

    # Binary label
    df["label1"] = label1

    # Ensure label2 / label3 / device_name always exist
    if "label2" not in df.columns:
        df["label2"] = label1          # benign → "benign"
    if "label3" not in df.columns:
        df["label3"] = label1
    if "device_name" not in df.columns:
        df["device_name"] = "IIoT-Device"

    # Clean up category values: strip whitespace
    for col in ["label2", "label3"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df


def _merge_raw() -> pd.DataFrame:
    """Read and merge the two raw CSV files."""
    atk = _load_csv(ATK_FILE, label1="attack")
    ben = _load_csv(BEN_FILE, label1="benign")

    # Align columns: fill missing cols with NaN
    all_cols = list(dict.fromkeys(list(atk.columns) + list(ben.columns)))
    atk = atk.reindex(columns=all_cols)
    ben = ben.reindex(columns=all_cols)

    df = pd.concat([atk, ben], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(
        "Merged dataset: %d rows | %d attacks | %d benign",
        len(df),
        (df["label1"] == "attack").sum(),
        (df["label1"] == "benign").sum(),
    )
    return df


def _validate(df: pd.DataFrame) -> None:
    """Lightweight schema check on loaded data."""
    required = ["label1"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    valid_labels = {"attack", "benign"}
    bad = set(df["label1"].unique()) - valid_labels
    if bad:
        logger.warning("Unexpected label1 values: %s", bad)
