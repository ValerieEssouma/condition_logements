"""Découpage et prétraitement de kc_house_data (ajustement avec scikit-learn).

Exécution depuis la racine du projet :  python -m src.preprocessing
Le préprocesseur est sauvegardé en deux formats : joblib (scikit-learn) et JSON (NumPy pur,
utilisé par l'application).
"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from .features import (BIN_COLS, CAT_COLS, CLASSES, LOG_COLS, NUM_COLS, RACINE,  # noqa: F401
                       RAW_FEATURES, REFERENCE_YEAR, TARGET, NumpyPreprocessor,
                       add_features, encode_target, transform)

SEED = 42
ID_33_CHAMBRES = 2402100895    # erreur de saisie repérée en phase 1


def split_by_house(df: pd.DataFrame, seed: int = SEED):
    """70/15/15 stratifié, en découpant les logements (id) et non les ventes."""
    houses = df.drop_duplicates("id")[["id", TARGET]]
    train_ids, temp = train_test_split(
        houses, test_size=0.30, stratify=houses[TARGET], random_state=seed)
    val_ids, test_ids = train_test_split(
        temp, test_size=0.50, stratify=temp[TARGET], random_state=seed)
    return tuple(df[df["id"].isin(part["id"])].copy()
                 for part in (train_ids, val_ids, test_ids))


def build_preprocessor() -> ColumnTransformer:
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("log", log_then_scale, LOG_COLS),
        ("num", StandardScaler(), NUM_COLS),
        ("bin", "passthrough", BIN_COLS),
        ("zip", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])


def run():
    df = pd.read_csv(RACINE / "data" / "kc_house_data.csv")
    train, val, test = split_by_house(df)

    # Correction appliquée au train uniquement ; validation et test restent intacts
    erreur = (train["id"] == ID_33_CHAMBRES) & (train["bedrooms"] == 33)
    train.loc[erreur, "bedrooms"] = 3

    preprocessor = build_preprocessor().fit(add_features(train))   # fit : TRAIN seul
    portable = NumpyPreprocessor.from_sklearn(preprocessor)
    ecart = float(np.abs(portable.transform(add_features(train))
                         - preprocessor.transform(add_features(train))).max())
    assert ecart < 1e-9, f"Le préprocesseur JSON diffère de scikit-learn ({ecart})"

    dossier = RACINE / "data" / "processed"
    dossier.mkdir(parents=True, exist_ok=True)
    (RACINE / "models").mkdir(exist_ok=True)
    arrays = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(dossier / f"{name}.csv", index=False)
        arrays[f"X_{name}"] = transform(preprocessor, part)
        arrays[f"y_{name}"] = encode_target(part)
    np.savez_compressed(dossier / "arrays.npz", **arrays)
    joblib.dump(preprocessor, RACINE / "models" / "preprocessor.joblib")
    portable.save(RACINE / "models" / "preprocessor.json")

    weights = compute_class_weight("balanced", classes=np.arange(5), y=arrays["y_train"])
    metadata = {
        "seed": SEED, "target": TARGET, "classes": CLASSES,
        "raw_features": RAW_FEATURES,
        "model_features": preprocessor.get_feature_names_out().tolist(),
        "reference_year": REFERENCE_YEAR,
        "class_weights": {str(i): float(w) for i, w in enumerate(weights)},
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "ecart_json_vs_sklearn": ecart,
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
    }
    (RACINE / "models" / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
