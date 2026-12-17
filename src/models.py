"""Construction des réseaux ANN (TensorFlow/Keras)."""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configuration de référence : chaque expérience n'en modifie qu'un élément
BASE = dict(
    units=[64, 32], activation="relu", optimizer="adam", learning_rate=1e-3,
    batch_size=64, epochs=80, early_stopping=True, patience=12,
    dropout=0.0, l1=0.0, l2=0.0, batch_norm=False, init="glorot_uniform",
    class_weight="none", reduce_lr=False, head="softmax",
)


def build_model(cfg: dict, n_features: int) -> keras.Model:
    """head='softmax' : 5 probabilités. head='ordinal' : 4 probabilités P(condition > k)."""
    reg = keras.regularizers.L1L2(l1=cfg["l1"], l2=cfg["l2"]) if (cfg["l1"] or cfg["l2"]) else None
    model = keras.Sequential(name="ann_condition")
    model.add(keras.Input(shape=(n_features,), name="variables"))
    for i, units in enumerate(cfg["units"], start=1):
        model.add(layers.Dense(units, kernel_initializer=cfg["init"],
                               kernel_regularizer=reg, name=f"dense_{i}"))
        if cfg["batch_norm"]:
            model.add(layers.BatchNormalization(name=f"batchnorm_{i}"))
        if cfg["activation"] == "leaky_relu":
            model.add(layers.LeakyReLU(negative_slope=0.1, name=f"activation_{i}"))
        else:
            model.add(layers.Activation(cfg["activation"], name=f"activation_{i}"))
        if cfg["dropout"]:
            model.add(layers.Dropout(cfg["dropout"], name=f"dropout_{i}"))

    ordinal = cfg["head"] == "ordinal"
    model.add(layers.Dense(4 if ordinal else 5,
                           activation="sigmoid" if ordinal else "softmax", name="sortie"))
    optimizers = {
        "adam": lambda lr: keras.optimizers.Adam(lr),
        "rmsprop": lambda lr: keras.optimizers.RMSprop(lr),
        "sgd": lambda lr: keras.optimizers.SGD(lr),
        "sgd_momentum": lambda lr: keras.optimizers.SGD(lr, momentum=0.9, nesterov=True),
    }
    model.compile(
        optimizer=optimizers[cfg["optimizer"]](cfg["learning_rate"]),
        loss="binary_crossentropy" if ordinal else "sparse_categorical_crossentropy",
        metrics=[] if ordinal else ["accuracy"],
    )
    return model


def make_targets(y: np.ndarray, head: str) -> np.ndarray:
    """Encodage ordinal : la classe 2 (condition 3) devient [1, 1, 0, 0]."""
    if head == "ordinal":
        return (y[:, None] > np.arange(4)).astype("float32")
    return y


def to_class_probabilities(output: np.ndarray, head: str) -> np.ndarray:
    """Ramène les deux types de sortie à 5 probabilités par classe."""
    if head != "ordinal":
        return output
    cumulative = np.minimum.accumulate(output, axis=1)        # P(y>k) décroissante
    ones, zeros = np.ones((len(output), 1)), np.zeros((len(output), 1))
    return -np.diff(np.hstack([ones, cumulative, zeros]), axis=1)


def predict_classes(probabilities: np.ndarray, head: str) -> np.ndarray:
    """Softmax : classe la plus probable. Ordinal : nombre de seuils franchis (médiane)."""
    if head == "ordinal":
        above = 1 - np.cumsum(probabilities, axis=1)[:, :4]
        return (above > 0.5).sum(axis=1)
    return probabilities.argmax(axis=1)
