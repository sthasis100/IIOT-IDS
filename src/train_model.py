"""
src/train_model.py
==================
Train and evaluate four models:
  1. Random Forest       (sklearn)          — rf
  2. Deep Neural Network (TensorFlow/Keras) — dnn
  3. 1-D CNN             (TensorFlow/Keras) — cnn
  4. LSTM Autoencoder    (TensorFlow/Keras) — lstm_ae  (anomaly detection)

Saves models to models/ and writes metrics to models/test_evaluation.json.

Usage:
    from src.train_model import ModelTrainer
    trainer = ModelTrainer(X_train, X_val, X_test, y_train, y_val, y_test)
    trainer.train_all()
"""

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)

logger = logging.getLogger(__name__)

ROOT      = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ─── Hyper-parameters ─────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators=200,
    max_depth=None,
    min_samples_split=4,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
DNN_EPOCHS  = 40
CNN_EPOCHS  = 40
LSTM_EPOCHS = 40
BATCH_SIZE  = 512


class ModelTrainer:
    """
    Train, evaluate, and save all IDS models.
    Models: Random Forest · DNN · 1-D CNN · LSTM Autoencoder

    Parameters
    ----------
    X_train, X_val, X_test : np.ndarray
    y_train, y_val, y_test : np.ndarray  (0=benign, 1=attack)
    """

    def __init__(self, X_train, X_val, X_test, y_train, y_val, y_test):
        self.X_train = X_train
        self.X_val   = X_val
        self.X_test  = X_test
        self.y_train = y_train
        self.y_val   = y_val
        self.y_test  = y_test
        self.n_feat  = X_train.shape[1]
        self.results = {}

    # ── Public API ────────────────────────────────────────────────

    def train_all(self) -> dict:
        """Train all four models and return combined evaluation dict."""
        self.train_random_forest()
        self.train_dnn()
        self.train_cnn()
        self.train_lstm_autoencoder()
        self._save_results()
        return self.results

    # ── 1. Random Forest ─────────────────────────────────────────

    def train_random_forest(self):
        logger.info("── Training Random Forest ──")
        clf = RandomForestClassifier(**RF_PARAMS)
        clf.fit(self.X_train, self.y_train)
        joblib.dump(clf, MODEL_DIR / "rf_model.pkl")
        self.results["rf"] = self._evaluate_sklearn(clf, "Random Forest")
        self.results["rf"]["feature_importances"] = clf.feature_importances_.tolist()
        logger.info("RF saved  |  ACC %.4f", self.results["rf"]["accuracy"])

    # ── 2. Deep Neural Network ────────────────────────────────────

    def train_dnn(self):
        logger.info("── Training Deep Neural Network ──")
        tf = _import_tf()
        if tf is None:
            logger.warning("TensorFlow not available — skipping DNN.")
            return

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.n_feat,)),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=6, restore_best_weights=True, monitor="val_loss"),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=3, factor=0.5, verbose=0, monitor="val_loss"),
        ]
        history = model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=DNN_EPOCHS, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0,
        )
        model.save(str(MODEL_DIR / "dnn_model.keras"))
        self.results["dnn"] = self._evaluate_keras(model, "Deep Neural Net")
        self.results["dnn"]["history"] = _serialise_history(history)
        logger.info("DNN saved  |  ACC %.4f", self.results["dnn"]["accuracy"])

    # ── 3. 1-D CNN ────────────────────────────────────────────────

    def train_cnn(self):
        logger.info("── Training 1-D CNN ──")
        tf = _import_tf()
        if tf is None:
            logger.warning("TensorFlow not available — skipping CNN.")
            return

        Xtr = self.X_train[..., np.newaxis]
        Xv  = self.X_val[...,   np.newaxis]
        Xte = self.X_test[...,  np.newaxis]

        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.n_feat, 1)),
            # Block 1
            tf.keras.layers.Conv1D(64, 7, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            # Block 2
            tf.keras.layers.Conv1D(128, 5, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(2),
            # Block 3
            tf.keras.layers.Conv1D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling1D(),
            # Head
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(64,  activation="relu"),
            tf.keras.layers.Dropout(0.20),
            tf.keras.layers.Dense(1,   activation="sigmoid"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=6, restore_best_weights=True, monitor="val_loss"),
        ]
        history = model.fit(
            Xtr, self.y_train,
            validation_data=(Xv, self.y_val),
            epochs=CNN_EPOCHS, batch_size=BATCH_SIZE,
            callbacks=callbacks, verbose=0,
        )
        model.save(str(MODEL_DIR / "cnn_model.keras"))
        y_prob = model.predict(Xte, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        self.results["cnn"] = _build_metrics("1-D CNN", self.y_test, y_pred, y_prob)
        self.results["cnn"]["history"] = _serialise_history(history)
        logger.info("CNN saved  |  ACC %.4f", self.results["cnn"]["accuracy"])

    # ── 4. LSTM Autoencoder ───────────────────────────────────────

    def train_lstm_autoencoder(self):
        logger.info("── Training LSTM Autoencoder ──")
        tf = _import_tf()
        if tf is None:
            logger.warning("TensorFlow not available — skipping LSTM-AE.")
            return

        mask_train = self.y_train == 0   # trained on benign only
        X_benign   = self.X_train[mask_train]
        if len(X_benign) < 20:
            logger.warning("Too few benign samples — skipping LSTM-AE.")
            return

        # Reshape → (N, 1, features)
        Xb   = X_benign[..., np.newaxis].transpose(0, 2, 1)
        Xall = self.X_test[...,  np.newaxis].transpose(0, 2, 1)
        n    = self.n_feat

        # Encoder → Bottleneck → Decoder
        inp  = tf.keras.layers.Input(shape=(1, n))
        enc  = tf.keras.layers.LSTM(128, return_sequences=True)(inp)
        enc  = tf.keras.layers.LSTM(64,  return_sequences=False)(enc)
        rep  = tf.keras.layers.RepeatVector(1)(enc)
        dec  = tf.keras.layers.LSTM(64,  return_sequences=True)(rep)
        dec  = tf.keras.layers.LSTM(128, return_sequences=True)(dec)
        out  = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(n))(dec)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, monitor="val_loss"),
        ]
        history = model.fit(
            Xb, Xb,
            epochs=LSTM_EPOCHS, batch_size=BATCH_SIZE,
            validation_split=0.10,
            callbacks=callbacks, verbose=0,
        )
        model.save(str(MODEL_DIR / "lstm_ae_model.keras"))

        # Anomaly threshold = mean + 2σ on benign reconstruction errors
        recon_ben   = model.predict(Xb, verbose=0)
        errors_ben  = np.mean(np.power(Xb - recon_ben, 2), axis=(1, 2))
        threshold   = float(np.mean(errors_ben) + 2.0 * np.std(errors_ben))

        recon_all  = model.predict(Xall, verbose=0)
        errors_all = np.mean(np.power(Xall - recon_all, 2), axis=(1, 2))
        y_pred     = (errors_all > threshold).astype(int)
        y_prob     = np.clip(errors_all / (threshold * 2 + 1e-9), 0.0, 1.0)

        self.results["lstm_ae"] = _build_metrics(
            "LSTM Autoencoder", self.y_test, y_pred, y_prob)
        self.results["lstm_ae"]["threshold"]    = threshold
        self.results["lstm_ae"]["recon_errors"] = errors_all[:600].tolist()
        self.results["lstm_ae"]["history"]      = _serialise_history(history)
        logger.info("LSTM-AE saved  |  threshold=%.5f  |  ACC %.4f",
                    threshold, self.results["lstm_ae"]["accuracy"])

    # ── Internal ──────────────────────────────────────────────────

    def _evaluate_sklearn(self, clf, name):
        y_pred = clf.predict(self.X_test)
        y_prob = (clf.predict_proba(self.X_test)[:, 1]
                  if hasattr(clf, "predict_proba") else y_pred.astype(float))
        return _build_metrics(name, self.y_test, y_pred, y_prob)

    def _evaluate_keras(self, model, name):
        y_prob = model.predict(self.X_test, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        return _build_metrics(name, self.y_test, y_pred, y_prob)

    def _save_results(self):
        path  = MODEL_DIR / "test_evaluation.json"
        clean = json.loads(json.dumps(self.results, default=float))
        with open(path, "w") as f:
            json.dump(clean, f, indent=2)
        logger.info("Metrics → models/test_evaluation.json")


# ═══════════════════════════════════════════════════
#  Shared helpers
# ═══════════════════════════════════════════════════

def _build_metrics(name, y_true, y_pred, y_prob) -> dict:
    cm = confusion_matrix(y_true, y_pred).tolist()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5
    return {
        "name":             name,
        "accuracy":         float(accuracy_score(y_true, y_pred)),
        "precision":        float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":           float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score":         float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":          auc,
        "confusion_matrix": cm,
        "class_names":      ["benign", "attack"],
    }


def _serialise_history(history) -> dict:
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def _import_tf():
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        return tf
    except ImportError:
        return None
