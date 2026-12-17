"""Validation croisée groupée des meilleures configurations.

Utilise TRAIN + VALIDATION uniquement (jamais le test). À chaque pli, le préprocesseur est
réajusté sur le train du pli, un petit sous-ensemble sert à l'arrêt anticipé, et le pli
restant sert uniquement à mesurer. Les ventes d'un même logement restent dans le même pli.

Exécution :  python -m src.cross_validation      (environ 25 à 40 min sur CPU)
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from tensorflow import keras

from .evaluate import compute_metrics
from .features import RACINE, TARGET, add_features, encode_target, transform
from .models import BASE, build_model, make_targets, predict_classes, to_class_probabilities
from .preprocessing import ID_33_CHAMBRES, build_preprocessor
from .train import ValF1, class_weights

RESULTS = RACINE / "results"
N_SPLITS, SEED, N_TOP = 5, 42, 6


def candidate_configs() -> dict:
    """La référence + les N_TOP meilleures configurations du classement multi-graines."""
    exp = pd.read_csv(RESULTS / "experiences.csv").set_index("modele")
    rank = pd.read_csv(RESULTS / "classement_final.csv", index_col=0)
    names = ["ANN_Model_01"] + [m for m in rank.index[:N_TOP] if m != "ANN_Model_01"]
    return {m: {**BASE, **json.loads(exp.loc[m, "changement"])} for m in names}


def run_fold(cfg: dict, train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int):
    houses = train_df.drop_duplicates("id")[["id", TARGET]]
    fit_ids, es_ids = train_test_split(houses, test_size=0.15, stratify=houses[TARGET],
                                       random_state=seed)
    fit = train_df[train_df["id"].isin(fit_ids["id"])].copy()
    es = train_df[train_df["id"].isin(es_ids["id"])].copy()
    erreur = (fit["id"] == ID_33_CHAMBRES) & (fit["bedrooms"] == 33)
    fit.loc[erreur, "bedrooms"] = 3

    pre = build_preprocessor().fit(add_features(fit))          # ajusté sur le train du pli
    X_fit, X_es, X_te = (transform(pre, d) for d in (fit, es, test_df))
    y_fit, y_es, y_te = (encode_target(d) for d in (fit, es, test_df))

    head = cfg["head"]
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(cfg, X_fit.shape[1])
    callbacks = [ValF1(X_es, y_es, head)]
    if cfg["early_stopping"]:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_f1_macro", mode="max", patience=cfg["patience"], restore_best_weights=True))
    if cfg["reduce_lr"]:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5))
    w = class_weights(y_fit, cfg["class_weight"])
    model.fit(X_fit, make_targets(y_fit, head),
              sample_weight=None if w is None else w[y_fit].astype("float32"),
              validation_data=(X_es, make_targets(y_es, head)),
              epochs=cfg["epochs"], batch_size=cfg["batch_size"], callbacks=callbacks, verbose=0)
    proba = to_class_probabilities(model.predict(X_te, verbose=0, batch_size=1024), head)
    return compute_metrics(y_te, predict_classes(proba, head), proba)


def run_all():
    train = pd.read_csv(RACINE / "data" / "processed" / "train.csv")
    val = pd.read_csv(RACINE / "data" / "processed" / "val.csv")
    # Le train a été corrigé (33 -> 3) en phase 2 : on remet l'état d'origine pour la refaire par pli
    raw = pd.read_csv(RACINE / "data" / "kc_house_data.csv")
    df = raw[raw["id"].isin(set(train["id"]) | set(val["id"]))].reset_index(drop=True)
    folds = list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED)
                 .split(df, df[TARGET], groups=df["id"]))
    out = RESULTS / "cv_resultats.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []     # reprise après interruption
    done = {(r["modele"], int(r["pli"])) for r in rows}
    for name, cfg in candidate_configs().items():
        for k, (tr, te) in enumerate(folds, start=1):
            if (name, k) in done:
                continue
            t0 = time.perf_counter()
            metrics = run_fold(cfg, df.iloc[tr], df.iloc[te], SEED + k)
            rows.append({"modele": name, "pli": k, "duree_s": round(time.perf_counter() - t0, 1),
                         **metrics})
            pd.DataFrame(rows).to_csv(RESULTS / "cv_resultats.csv", index=False)
            print(f"{name} pli {k}/{N_SPLITS} F1 macro={metrics['f1_macro']:.4f} "
                  f"({rows[-1]['duree_s']} s)", flush=True)
    table = pd.DataFrame(rows)
    keep = ["f1_macro", "accuracy", "mae_ordinal", "kappa_quadratique", "roc_auc_ovr"]
    resume = table.groupby("modele")[keep].agg(["mean", "std"])
    resume.columns = [f"{a}_{b}" for a, b in resume.columns]
    resume.sort_values("f1_macro_mean", ascending=False).to_csv(RESULTS / "cv_resume.csv")
    print(resume.sort_values("f1_macro_mean", ascending=False).round(4).to_string())


if __name__ == "__main__":
    run_all()
