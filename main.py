"""
main.py
=======
IIoT Cyber Shield — Main Orchestration Script

Full end-to-end pipeline:
  1. Load dataset (attack_samples_5sec.csv + Benign_samples_5sec.csv)
  2. Preprocess  (clean → encode → scale → split → SMOTE)
  3. Train       Random Forest · DNN · CNN · LSTM Autoencoder
  4. Evaluate    accuracy · precision · recall · F1 · ROC-AUC
  5. Launch      Streamlit dashboard (optional)

Usage:
    python main.py                   # full pipeline
    python main.py --skip-train      # use saved models
    python main.py --dashboard-only  # dashboard only
    python main.py --scaler minmax   # use MinMaxScaler
"""

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader   import load_dataset, get_data_summary
from src.preprocessing import Preprocessor
from src.train_model   import ModelTrainer
from src.utils         import setup_logging, set_seed, ensure_dirs

MODEL_DIR = ROOT / "models"
DATA_DIR  = ROOT / "data"


def parse_args():
    p = argparse.ArgumentParser(
        description="IIoT Cyber Shield — AI Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--skip-train",     action="store_true",
                   help="Skip training; use saved models")
    p.add_argument("--dashboard-only", action="store_true",
                   help="Launch dashboard immediately without training")
    p.add_argument("--scaler", default="standard",
                   choices=["standard", "minmax"],
                   help="Feature scaling strategy (default: standard)")
    p.add_argument("--no-balance",  action="store_true",
                   help="Disable SMOTE class balancing")
    p.add_argument("--log-level",   default="INFO",
                   choices=["DEBUG","INFO","WARNING","ERROR"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args   = parse_args()
    logger = setup_logging(level=args.log_level)
    set_seed(args.seed)
    ensure_dirs(DATA_DIR, MODEL_DIR, ROOT / "logs")

    _banner(logger)

    if args.dashboard_only:
        _launch_dashboard()
        return

    # ── 1. Load ──────────────────────────────────────────────────
    t0 = time.time()
    logger.info("\n[1/4]  Loading dataset …")
    try:
        df = load_dataset()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    s = get_data_summary(df)
    logger.info("  Total    : %s", f"{s['total_records']:,}")
    logger.info("  Attacks  : %s  (%.1f%%)", f"{s['attack_samples']:,}", s['attack_pct'])
    logger.info("  Benign   : %s  (%.1f%%)", f"{s['benign_samples']:,}", s['benign_pct'])
    logger.info("  Features : %d", s['num_features'])
    logger.info("  Categories: %s", s['categories'])

    # ── 2. Preprocess ────────────────────────────────────────────
    logger.info("\n[2/4]  Preprocessing …")
    pp = Preprocessor(scaler=args.scaler)
    X_train, X_val, X_test, y_train, y_val, y_test = pp.fit_transform(
        df, balance=not args.no_balance
    )
    logger.info("  Train %s | Val %s | Test %s", X_train.shape, X_val.shape, X_test.shape)

    # ── 3. Train ─────────────────────────────────────────────────
    if not args.skip_train:
        logger.info("\n[3/4]  Training  Random Forest · DNN · CNN · LSTM-AE …")
        trainer = ModelTrainer(X_train, X_val, X_test, y_train, y_val, y_test)
        results = trainer.train_all()
    else:
        import json
        logger.info("\n[3/4]  Skipping training (--skip-train).")
        path = MODEL_DIR / "test_evaluation.json"
        results = json.load(open(path)) if path.exists() else {}

    # ── 4. Report ────────────────────────────────────────────────
    logger.info("\n[4/4]  Results")
    logger.info("  %-22s  %s  %s  %s  %s  %s",
                "Model","Accuracy","Precision","Recall","F1","ROC-AUC")
    logger.info("  " + "─" * 72)
    for key, m in results.items():
        logger.info(
            "  %-22s  %.4f    %.4f     %.4f  %.4f  %.4f",
            m.get("name", key),
            m.get("accuracy",  0), m.get("precision", 0),
            m.get("recall",    0), m.get("f1_score",  0),
            m.get("roc_auc",   0),
        )

    logger.info("\n  Done in %.1fs", time.time() - t0)
    logger.info("  Models → %s", MODEL_DIR)
    logger.info("\n  To launch dashboard:")
    logger.info("    streamlit run dashboard/dashboard_app.py\n")

    _launch_dashboard()


def _banner(logger):
    logger.info("=" * 62)
    logger.info("  IIoT Cyber Shield — Intrusion Detection System")
    logger.info("  Models: Random Forest · DNN · CNN · LSTM Autoencoder")
    logger.info("  Dataset: CIC IIoT IDS 2025 · UNB")
    logger.info("=" * 62)


def _launch_dashboard():
    import subprocess
    for candidate in [
        ROOT / "dashboard" / "dashboard_app.py",
        ROOT / "dashboard_app.py",
    ]:
        if candidate.exists():
            logging.getLogger().info("Launching dashboard → %s", candidate)
            subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(candidate)],
                cwd=str(ROOT),
            )
            return
    logging.getLogger().warning("Dashboard file not found.")


if __name__ == "__main__":
    main()
