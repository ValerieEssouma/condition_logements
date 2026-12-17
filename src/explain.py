"""Explicabilité du réseau : importance par permutation (validation) et effets locaux.

Exécution :  python -m src.explain
Aucune dépendance à scikit-learn.
"""
import numpy as np
import pandas as pd

from .features import RACINE, RAW_FEATURES
from .predict import PROBA_COLS, load_artifacts, predict

RESULTS = RACINE / "results"
GROUPES = {
    "Localisation": ["zipcode", "lat", "long"],
    "Surfaces": ["sqft_living", "sqft_lot", "sqft_above", "sqft_basement", "sqft_living15", "sqft_lot15"],
    "Âge et rénovation": ["yr_built", "yr_renovated"],
    "Pièces et étages": ["bedrooms", "bathrooms", "floors"],
    "Qualité et vue": ["grade", "view", "waterfront"],
}


def macro_f1(y_true, y_pred) -> float:
    scores = []
    for c in range(5):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def log_loss(y_true, proba) -> float:
    p = np.clip(proba[np.arange(len(y_true)), y_true], 1e-9, 1)
    return float(-np.log(p).mean())


def permutation_importance(n_repeats: int = 10, seed: int = 42):
    """Hausse de l'erreur quand on mélange une variable (ou un groupe) sur la VALIDATION."""
    model, pre, meta = load_artifacts()
    val = pd.read_csv(RACINE / "data" / "processed" / "val.csv")
    y = val["condition"].to_numpy() - 1
    rng = np.random.default_rng(seed)

    def score(df):
        out = predict(df, model, pre, meta)
        return macro_f1(y, out["condition_predite"].to_numpy() - 1), log_loss(y, out[PROBA_COLS].to_numpy())

    f1_0, ll_0 = score(val)

    def importance(cols):
        d_f1, d_ll = [], []
        for _ in range(n_repeats):
            shuffled = val.copy()
            idx = rng.permutation(len(val))
            shuffled[cols] = val[cols].to_numpy()[idx]          # on mélange les lignes du groupe ensemble
            f1, ll = score(shuffled)
            d_f1.append(f1_0 - f1)
            d_ll.append(ll - ll_0)
        return {"baisse_f1_macro": np.mean(d_f1), "ecart_type_f1": np.std(d_f1),
                "hausse_log_loss": np.mean(d_ll), "ecart_type_log_loss": np.std(d_ll)}

    variables = pd.DataFrame([{"variable": c, **importance([c])} for c in RAW_FEATURES])
    groupes = pd.DataFrame([{"groupe": g, "variables": ", ".join(c), **importance(c)}
                            for g, c in GROUPES.items()])
    variables = variables.sort_values("hausse_log_loss", ascending=False)
    groupes = groupes.sort_values("hausse_log_loss", ascending=False)
    variables.to_csv(RESULTS / "importance_variables.csv", index=False)
    groupes.to_csv(RESULTS / "importance_groupes.csv", index=False)
    return variables, groupes


def reference_row(meta: dict) -> dict:
    """Logement « typique » : médianes du train ; code postal le plus proche du centre."""
    ref = dict(meta["defaults"])
    zips = {int(z): v for z, v in meta["zipcodes"].items()}
    ref["zipcode"] = min(zips, key=lambda z: (zips[z][0] - ref["lat"]) ** 2 + (zips[z][1] - ref["long"]) ** 2)
    return ref


def local_effects(X: pd.DataFrame, model, preprocessor, meta) -> pd.DataFrame:
    """Pour 1 logement : effet de chaque variable sur la probabilité de la classe prédite.

    On remplace la variable par une valeur « typique » et on mesure la variation.
    Positif : la valeur réelle RENFORCE la classe prédite. C'est une mesure d'association
    du modèle, pas une relation de cause à effet.
    """
    base = predict(X, model, preprocessor, meta)
    k = int(base["condition_predite"].iloc[0]) - 1
    p0 = float(base[PROBA_COLS].iloc[0, k])
    ref = reference_row(meta)
    variants = pd.concat([X.iloc[[0]]] * len(RAW_FEATURES), ignore_index=True)
    variants[list(RAW_FEATURES)] = variants[list(RAW_FEATURES)].astype('float64')
    for i, col in enumerate(RAW_FEATURES):
        variants.loc[i, col] = ref[col]
    pk = predict(variants, model, preprocessor, meta)[PROBA_COLS].to_numpy()[:, k]
    out = pd.DataFrame({"variable": RAW_FEATURES, "valeur": [float(X.iloc[0][c]) for c in RAW_FEATURES],
                        "valeur_typique": [float(ref[c]) for c in RAW_FEATURES], "effet": p0 - pk})
    return out.sort_values("effet", key=np.abs, ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    v, g = permutation_importance()
    print(g.round(4).to_string(index=False))
    print(v.round(4).to_string(index=False))
