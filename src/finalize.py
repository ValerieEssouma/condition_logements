"""Sauvegarde du modèle retenu puis évaluation UNIQUE sur le test.

Exécution :  python -m src.finalize
"""
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .evaluate import compute_metrics
from .predict import PROBA_COLS, export_weights, load_artifacts, predict
from .preprocessing import RACINE, RAW_FEATURES
from .train import train_one

RESULTS, MODELS = RACINE / "results", RACINE / "models"


def save_best_model():
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    model, history, summary = train_one("BEST_MODEL", selection["config"], seed=42)
    model.save(MODELS / "best_model.keras")
    export_weights(model)                      # poids portables (secours si Keras diffère)
    train = pd.read_csv(RACINE / "data" / "processed" / "train.csv")
    zips = train.groupby("zipcode")[["lat", "long"]].median()
    metadata = {
        "nom": selection["modele"], "config": selection["config"],
        "selection": selection, "raw_features": RAW_FEATURES,
        "classes": [1, 2, 3, 4, 5], "seed": 42,
        "defaults": {c: float(train[c].median()) for c in RAW_FEATURES},
        "ranges": {c: [float(train[c].min()), float(train[c].max())]
                   for c in RAW_FEATURES if c != "zipcode"},
        "zipcodes": {str(int(z)): [float(r.lat), float(r.long)] for z, r in zips.iterrows()},
        "validation": {k[4:]: v for k, v in summary.items() if k.startswith("val_")},
        "tensorflow": tf.__version__,
    }
    (MODELS / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (RESULTS / "historique_meilleur.json").write_text(json.dumps(history), encoding="utf-8")
    return model


def evaluate_test():
    model, preprocessor, metadata = load_artifacts()      # relecture depuis le disque
    metrics, outputs = {}, {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(RACINE / "data" / "processed" / f"{split}.csv")
        pred = predict(df, model, preprocessor, metadata)
        y, p = df.condition.to_numpy() - 1, pred.condition_predite.to_numpy() - 1
        metrics[split] = compute_metrics(y, p, pred[PROBA_COLS].to_numpy())
        outputs[split] = (df, pred, y, p)

    df, pred, y, p = outputs["test"]
    table = pd.DataFrame({"id": df.id, "condition_reelle": y + 1, "condition_predite": p + 1,
                          "resultat": np.where(y == p, "correct", "incorrect")})
    table = pd.concat([table, pred[PROBA_COLS].round(4)], axis=1)
    table.to_csv(RESULTS / "predictions_test.csv", index=False)

    names = [f"condition {c}" for c in range(1, 6)]
    report = classification_report(y, p, labels=range(5), target_names=names,
                                   zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(RESULTS / "rapport_classification_test.csv")
    pd.DataFrame(confusion_matrix(y, p, labels=range(5)), index=names, columns=names
                 ).to_csv(RESULTS / "matrice_confusion_test.csv")

    # Incertitude : intervalle à 95 % par rééchantillonnage du test
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        scores.append(f1_score(y[i], p[i], average="macro", labels=range(5), zero_division=0))
    majority = np.full_like(y, 2)
    summary = {**metrics,
               "intervalle_95_f1_macro_test": np.percentile(scores, [2.5, 97.5]).tolist(),
               "reference_toujours_3_test": compute_metrics(y, majority)}
    (RESULTS / "metriques_finales.json").write_text(json.dumps(summary, indent=2),
                                                    encoding="utf-8")
    # Exemple de fichier pour la prédiction en lot (issu de la validation)
    outputs["val"][0][RAW_FEATURES].head(20).to_csv(RACINE / "data" / "exemple_lot.csv",
                                                    index=False)
    return summary


if __name__ == "__main__":
    save_best_model()
    print(json.dumps(evaluate_test(), indent=2))
