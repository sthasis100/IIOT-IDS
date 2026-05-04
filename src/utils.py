"""
src/utils.py
============
Shared utility functions used across the project:
  • Logging setup
  • Directory management
  • Metric formatting
  • Plot helpers (matplotlib / seaborn)
  • JSON / Pickle I/O
  • Reproducibility seed
"""

import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT      = Path(__file__).resolve().parent.parent
LOG_DIR   = ROOT / "logs"
MODEL_DIR = ROOT / "models"


# ══════════════════════════════════════════════════════════════════
#  Logging
# ══════════════════════════════════════════════════════════════════

def setup_logging(level: str = "INFO", log_file: bool = True) -> logging.Logger:
    """
    Configure root logger with console + optional file handler.

    Parameters
    ----------
    level    : str   — 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR'
    log_file : bool  — Whether to write logs/iiot_ids.log

    Returns
    -------
    logging.Logger — root logger
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        fh = logging.FileHandler(
            LOG_DIR / f"iiot_ids_{datetime.now():%Y%m%d}.log",
            encoding="utf-8",
        )
        handlers.append(fh)

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
        force=True,
    )
    # Silence noisy libraries
    for lib in ("tensorflow", "sklearn", "matplotlib", "PIL"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    return logging.getLogger()


# ══════════════════════════════════════════════════════════════════
#  Reproducibility
# ══════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


# ══════════════════════════════════════════════════════════════════
#  Directory helpers
# ══════════════════════════════════════════════════════════════════

def ensure_dirs(*paths) -> None:
    """Create directories if they don't exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════
#  JSON / Pickle I/O
# ══════════════════════════════════════════════════════════════════

def save_json(obj: Any, path: str | Path, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=float)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj: Any, path: str | Path) -> None:
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_pickle(path: str | Path) -> Any:
    import joblib
    return joblib.load(path)


# ══════════════════════════════════════════════════════════════════
#  Metric formatting
# ══════════════════════════════════════════════════════════════════

def format_metrics(metrics: dict) -> str:
    """Return a pretty-printed string of evaluation metrics."""
    lines = [
        f"  Accuracy  : {metrics.get('accuracy',  0):.4f}",
        f"  Precision : {metrics.get('precision', 0):.4f}",
        f"  Recall    : {metrics.get('recall',    0):.4f}",
        f"  F1-Score  : {metrics.get('f1_score',  0):.4f}",
        f"  ROC-AUC   : {metrics.get('roc_auc',   0):.4f}",
    ]
    return "\n".join(lines)


def fmt_num(n: int | float) -> str:
    """Format a large number with K / M suffix."""
    n = float(n)
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(int(n))


# ══════════════════════════════════════════════════════════════════
#  Plot helpers (matplotlib / seaborn)
# ══════════════════════════════════════════════════════════════════

def save_confusion_matrix_plot(cm, class_names, model_name: str,
                                output_dir: str | Path | None = None) -> Path:
    """
    Save a styled confusion-matrix heatmap as PNG.

    Returns the path to the saved file.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_dir = Path(output_dir or (ROOT / "models"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cm_{model_name.lower().replace(' ','_')}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_roc_plot(fpr_dict: dict, tpr_dict: dict, auc_dict: dict,
                   output_dir: str | Path | None = None) -> Path:
    """
    Overlay ROC curves for multiple models and save as PNG.
    
    Parameters
    ----------
    fpr_dict, tpr_dict, auc_dict : {model_name: array} mappings
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    COLORS = ["#2196f3", "#4caf50", "#ff5722", "#9c27b0"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (name, fpr) in enumerate(fpr_dict.items()):
        tpr = tpr_dict[name]
        auc = auc_dict.get(name, 0)
        ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], lw=2,
                label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_dir  = Path(output_dir or (ROOT / "models"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "roc_curves.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# ══════════════════════════════════════════════════════════════════
#  Misc
# ══════════════════════════════════════════════════════════════════

def elapsed(start: float) -> str:
    """Return elapsed time as human-readable string."""
    secs = time.time() - start
    if secs < 60:
        return f"{secs:.1f}s"
    mins = int(secs // 60)
    secs = secs % 60
    return f"{mins}m {secs:.0f}s"


try:
    import time
except ImportError:
    pass
