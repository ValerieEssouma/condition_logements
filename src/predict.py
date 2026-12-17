"""Prédiction partagée par le test final et l'application Streamlit.

Aucune dépendance à scikit-learn : le préprocesseur est lu depuis un JSON, et le modèle
peut être reconstruit à partir de poids NumPy si le fichier .keras ne se charge pas
(versions de Keras différentes).
"""
import json

import numpy as np
import pandas as pd

from .features import RACINE, RAW_FEATURES, NumpyPreprocessor, transform
from .models import build_model, predict_classes, to_class_probabilities

PROBA_COLS = [f"proba_condition_{c}" for c in range(1, 6)]
MODELS = RACINE / "models"


def export_weights(model, path=MODELS / "best_model_weights.npz"):
    """Poids du réseau au format NumPy, lisible quelle que soit la version de Keras."""
    np.savez(path, **{f"w{i}": w for i, w in enumerate(model.get_weights())})


def load_model(metadata: dict, n_features: int):
    from tensorflow import keras
    try:
        model = keras.models.load_model(MODELS / "best_model.keras", compile=False)
        source = "best_model.keras"
    except Exception:                                      # version de Keras incompatible
        weights = MODELS / "best_model_weights.npz"
        if not weights.exists():
            raise
        model = build_model(metadata["config"], n_features)
        data = np.load(weights)
        model.set_weights([data[f"w{i}"] for i in range(len(data.files))])
        source = "best_model_weights.npz (reconstruction)"
    return model, source


def load_artifacts():
    preprocessor = NumpyPreprocessor.load(MODELS / "preprocessor.json")
    metadata = json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))
    model, source = load_model(metadata, len(preprocessor.get_feature_names_out()))
    metadata["_model_source"] = source
    return model, preprocessor, metadata


def validate(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des erreurs bloquantes (liste vide = fichier exploitable)."""
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        return [f"Colonnes manquantes : {', '.join(missing)}"]
    if df.empty:
        return ["Le fichier ne contient aucune ligne."]
    errors = []
    X = df[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = X.columns[~np.isfinite(X).all()]
    if len(bad):
        errors.append(f"Valeurs vides ou non numériques dans : {', '.join(bad)}")
    negative = [c for c in RAW_FEATURES if c != "long" and (X[c] < 0).any()]
    if negative:
        errors.append(f"Valeurs négatives dans : {', '.join(negative)}")
    if ((X.yr_renovated > 0) & (X.yr_renovated < X.yr_built)).any():
        errors.append("Une année de rénovation précède l'année de construction.")
    return errors


def warnings_for(df: pd.DataFrame, metadata: dict) -> list[str]:
    """Signale les valeurs hors du domaine vu à l'entraînement (prédiction moins fiable)."""
    out = []
    for col, (low, high) in metadata["ranges"].items():
        n = int(((df[col] < low) | (df[col] > high)).sum())
        if n:
            out.append(f"{col} : {n} valeur(s) hors de l'intervalle appris [{low:g} ; {high:g}]")
    unknown = sorted(set(df["zipcode"].astype(int)) - {int(z) for z in metadata["zipcodes"]})
    if unknown:
        out.append(f"Codes postaux jamais vus : {unknown}")
    return out


def predict(df: pd.DataFrame, model, preprocessor, metadata) -> pd.DataFrame:
    X = df[RAW_FEATURES].apply(pd.to_numeric)
    X["zipcode"] = X["zipcode"].astype("int64")
    head = metadata["config"]["head"]
    output = model.predict(transform(preprocessor, X), verbose=0, batch_size=1024)
    proba = to_class_probabilities(output, head)
    result = pd.DataFrame(proba, columns=PROBA_COLS, index=df.index)
    result.insert(0, "condition_predite", predict_classes(proba, head) + 1)
    return result
