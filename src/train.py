"""Entraînement d'une expérience : reproductible, suivie dans TensorBoard."""
import json
import shutil
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorboard.plugins.hparams import api as hp
from tensorflow import keras

from .evaluate import compute_metrics
from .models import build_model, make_targets, predict_classes, to_class_probabilities
from .preprocessing import RACINE

tf.config.experimental.enable_op_determinism()


def load_data(*splits):
    a = np.load(RACINE / "data" / "processed" / "arrays.npz")
    return [(a[f"X_{s}"], a[f"y_{s}"]) for s in splits]


class ValF1(keras.callbacks.Callback):
    """Ajoute val_f1_macro aux journaux de chaque époque."""
    def __init__(self, X, y, head):
        super().__init__()
        self.X, self.y, self.head = X, y, head

    def on_epoch_end(self, epoch, logs=None):
        out = self.model(self.X, training=False).numpy()
        pred = predict_classes(to_class_probabilities(out, self.head), self.head)
        logs["val_f1_macro"] = f1_score(self.y, pred, average="macro",
                                        labels=[0, 1, 2, 3, 4], zero_division=0)


def class_weights(y, mode):
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=5)
    w = len(y) / (5 * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return w


def train_one(name: str, cfg: dict, seed: int = 42, log: bool = True):
    """Retourne (modèle, historique, résumé). N'utilise QUE le train et la validation."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    (X_train, y_train), (X_val, y_val) = load_data("train", "val")
    head = cfg["head"]
    model = build_model(cfg, X_train.shape[1])

    callbacks = [ValF1(X_val, y_val, head)]          # doit précéder les autres
    if cfg["early_stopping"]:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_f1_macro", mode="max", patience=cfg["patience"],
            restore_best_weights=True))
    if cfg["reduce_lr"]:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5))
    logdir = RACINE / "logs" / f"{name}_seed{seed}"
    if log:
        shutil.rmtree(logdir, ignore_errors=True)
        callbacks.append(keras.callbacks.TensorBoard(str(logdir)))

    # Poids de classes passés en poids d'exemples : même mécanisme pour les deux sorties
    w = class_weights(y_train, cfg["class_weight"])
    sample_weight = None if w is None else w[y_train].astype("float32")

    start = time.perf_counter()
    history = model.fit(
        X_train, make_targets(y_train, head), sample_weight=sample_weight,
        validation_data=(X_val, make_targets(y_val, head)),
        epochs=cfg["epochs"], batch_size=cfg["batch_size"],
        callbacks=callbacks, verbose=0, shuffle=True)
    duration = time.perf_counter() - start

    history = {k: [float(v) for v in values] for k, values in history.history.items()}
    summary = {"modele": name, "seed": seed, "duree_s": round(duration, 1),
               "epoques": len(history["loss"]),
               "meilleure_epoque": int(np.argmax(history["val_f1_macro"])) + 1,
               "parametres": int(model.count_params())}
    for split, X, y in (("train", X_train, y_train), ("val", X_val, y_val)):
        proba = to_class_probabilities(model.predict(X, verbose=0, batch_size=1024), head)
        metrics = compute_metrics(y, predict_classes(proba, head), proba)
        summary.update({f"{split}_{k}": v for k, v in metrics.items()})

    if log:
        writer = tf.summary.create_file_writer(str(logdir / "resume"))
        with writer.as_default():
            hp.hparams({k: (str(v) if isinstance(v, list) else v) for k, v in cfg.items()})
            for k in ("val_f1_macro", "val_accuracy", "val_mae_ordinal", "duree_s"):
                if k in summary:
                    tf.summary.scalar(f"final/{k}", summary[k], step=1)
            tf.summary.text("architecture", f"`{json.dumps(cfg)}`", step=1)
        writer.close()
    return model, history, summary
