"""Constantes et transformations SANS dépendance à scikit-learn.

Ce module est utilisé par l'application : il permet de prédire même si la version
de scikit-learn installée diffère de celle de l'entraînement.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
TARGET = "condition"
CLASSES = [1, 2, 3, 4, 5]
REFERENCE_YEAR = 2015          # dernière année de vente du jeu de données

# Colonnes que l'utilisateur doit fournir (ni id, ni date, ni price, ni la cible)
RAW_FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
    "view", "grade", "sqft_above", "sqft_basement", "yr_built", "yr_renovated",
    "zipcode", "lat", "long", "sqft_living15", "sqft_lot15",
]
LOG_COLS = ["sqft_living", "sqft_lot", "sqft_above", "sqft_basement",
            "sqft_living15", "sqft_lot15"]
NUM_COLS = ["bedrooms", "bathrooms", "floors", "view", "grade", "lat", "long",
            "age", "years_since_renovation"]
BIN_COLS = ["waterfront", "renovated"]
CAT_COLS = ["zipcode"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transformations ligne par ligne : elles n'apprennent rien des données."""
    manquantes = [c for c in RAW_FEATURES if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {manquantes}")
    X = df[RAW_FEATURES].copy()
    renovated = X["yr_renovated"] > 0
    X["age"] = REFERENCE_YEAR - X["yr_built"]
    X["renovated"] = renovated.astype(int)
    X["years_since_renovation"] = np.where(renovated, REFERENCE_YEAR - X["yr_renovated"], 0)
    return X.drop(columns=["yr_built", "yr_renovated"])


class NumpyPreprocessor:
    """Équivalent exact du ColumnTransformer entraîné, écrit en NumPy pur.

    Les paramètres (moyennes, écarts-types, codes postaux connus) viennent du jeu
    d'ENTRAÎNEMENT uniquement et sont stockés dans un fichier JSON lisible.
    """

    def __init__(self, params: dict):
        self.p = params

    @classmethod
    def from_sklearn(cls, ct) -> "NumpyPreprocessor":
        log = ct.named_transformers_["log"].named_steps["scale"]
        num = ct.named_transformers_["num"]
        zipenc = ct.named_transformers_["zip"]
        return cls({
            "format": 1,
            "log_cols": LOG_COLS, "log_mean": log.mean_.tolist(), "log_scale": log.scale_.tolist(),
            "num_cols": NUM_COLS, "num_mean": num.mean_.tolist(), "num_scale": num.scale_.tolist(),
            "bin_cols": BIN_COLS,
            "zip_col": CAT_COLS[0], "zip_categories": [int(c) for c in zipenc.categories_[0]],
        })

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.p, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "NumpyPreprocessor":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        p = self.p
        log = (np.log1p(X[p["log_cols"]].to_numpy("float64")) - np.array(p["log_mean"])) / np.array(p["log_scale"])
        num = (X[p["num_cols"]].to_numpy("float64") - np.array(p["num_mean"])) / np.array(p["num_scale"])
        binary = X[p["bin_cols"]].to_numpy("float64")
        zips = X[p["zip_col"]].to_numpy().astype("int64")[:, None] == np.array(p["zip_categories"])[None, :]
        return np.hstack([log, num, binary, zips.astype("float64")])   # code postal inconnu -> que des 0

    def get_feature_names_out(self):
        p = self.p
        return ([f"log__{c}" for c in p["log_cols"]] + [f"num__{c}" for c in p["num_cols"]]
                + [f"bin__{c}" for c in p["bin_cols"]]
                + [f"zip__{p['zip_col']}_{c}" for c in p["zip_categories"]])


def transform(preprocessor, df: pd.DataFrame) -> np.ndarray:
    """Variables brutes -> matrice float32 attendue par le réseau (87 colonnes)."""
    return preprocessor.transform(add_features(df)).astype("float32")


def encode_target(df: pd.DataFrame) -> np.ndarray:
    """Keras attend des classes 0..4 : classe = condition - 1."""
    return (df[TARGET].to_numpy() - 1).astype("int32")
