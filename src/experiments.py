"""Plan d'expériences et sélection du meilleur ANN (validation uniquement).

Exécution :  python -m src.experiments
"""
import json
import shutil

import numpy as np
import pandas as pd

from .models import BASE
from .preprocessing import RACINE
from .train import train_one

RESULTS = RACINE / "results"
SEEDS = [42, 43, 44]

# (nom, famille, ce qui change par rapport à la référence)
EXPERIMENTS = [
    ("ANN_Model_01", "reference", {}),
    ("ANN_Model_02", "architecture", {"units": [32]}),
    ("ANN_Model_03", "architecture", {"units": [128, 64, 32]}),
    ("ANN_Model_04", "architecture", {"units": [256, 128, 64, 32]}),
    ("ANN_Model_05", "activation", {"activation": "leaky_relu"}),
    ("ANN_Model_06", "activation", {"activation": "tanh"}),
    ("ANN_Model_07", "activation", {"activation": "sigmoid"}),
    ("ANN_Model_08", "optimiseur", {"optimizer": "rmsprop"}),
    ("ANN_Model_09", "optimiseur", {"optimizer": "sgd", "learning_rate": 1e-2}),
    ("ANN_Model_10", "optimiseur", {"optimizer": "sgd_momentum", "learning_rate": 1e-2}),
    ("ANN_Model_11", "learning_rate", {"learning_rate": 1e-2}),
    ("ANN_Model_12", "learning_rate", {"learning_rate": 3e-4}),
    ("ANN_Model_13", "learning_rate", {"learning_rate": 1e-4}),
    ("ANN_Model_14", "batch_size", {"batch_size": 32}),
    ("ANN_Model_15", "batch_size", {"batch_size": 256}),
    ("ANN_Model_16", "epochs", {"epochs": 20, "early_stopping": False}),
    ("ANN_Model_17", "epochs", {"epochs": 80, "early_stopping": False}),
    ("ANN_Model_18", "dropout", {"dropout": 0.2}),
    ("ANN_Model_19", "dropout", {"dropout": 0.4}),
    ("ANN_Model_20", "penalisation", {"l1": 1e-4}),
    ("ANN_Model_21", "penalisation", {"l2": 1e-3}),
    ("ANN_Model_22", "batch_norm", {"batch_norm": True}),
    ("ANN_Model_23", "initialisation", {"init": "he_normal"}),
    ("ANN_Model_24", "reduce_lr", {"reduce_lr": True}),
    ("ANN_Model_25", "desequilibre", {"class_weight": "balanced"}),
    ("ANN_Model_26", "desequilibre", {"class_weight": "sqrt"}),
    ("ANN_Model_27", "sortie", {"head": "ordinal"}),
]
# Familles dont le meilleur réglage peut être cumulé dans les modèles combinés
COMBINABLE = ["architecture", "activation", "optimiseur", "learning_rate", "batch_size",
              "dropout", "penalisation", "batch_norm", "initialisation", "reduce_lr",
              "desequilibre", "sortie"]


def combined_experiments(table: pd.DataFrame, configs: dict):
    """Cumule les changements qui battent la référence en validation (du plus fort au plus faible)."""
    ref = table.loc[table.modele == "ANN_Model_01", "val_f1_macro"].iloc[0]
    better = table[(table.famille.isin(COMBINABLE)) & (table.val_f1_macro > ref)]
    best = (better.sort_values("val_f1_macro", ascending=False)
                  .drop_duplicates("famille"))
    changes = [configs[m] for m in best.modele]
    combos, seen = [], []
    for k in (2, 3, len(changes)):
        merged = {}
        for change in reversed(changes[:k]):     # le plus fort est appliqué en dernier
            merged.update(change)
        if len(changes) >= 2 and merged not in seen:
            seen.append(merged)
            combos.append((f"ANN_Model_{28 + len(combos)}", "combinaison", merged))
    return combos


def run_all(verbose=True):
    RESULTS.mkdir(exist_ok=True)
    shutil.rmtree(RACINE / "logs", ignore_errors=True)
    rows, histories, configs = [], {}, {}

    def run(name, family, change):
        cfg = {**BASE, **change}
        _, history, summary = train_one(name, cfg)
        configs[name] = change
        histories[name] = history
        rows.append({"modele": name, "famille": family,
                     "changement": json.dumps(change), **cfg,
                     "units": "-".join(map(str, cfg["units"])),
                     "n_couches": len(cfg["units"]), "n_neurones": sum(cfg["units"]),
                     **{k: v for k, v in summary.items() if k != "modele"}})
        if verbose:
            print(f"{name} {json.dumps(change):70s} F1 val={summary['val_f1_macro']:.4f} "
                  f"({summary['epoques']} ép., {summary['duree_s']} s)", flush=True)

    for experiment in EXPERIMENTS:
        run(*experiment)
    for experiment in combined_experiments(pd.DataFrame(rows), configs):
        run(*experiment)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "experiences.csv", index=False)
    (RESULTS / "historiques.json").write_text(json.dumps(histories), encoding="utf-8")

    # Confirmation : les 6 meilleurs sont réentraînés avec 3 graines
    top = table.sort_values("val_f1_macro", ascending=False).head(6).modele
    confirmation = []
    for name in top:
        cfg = {**BASE, **configs[name]}
        for seed in SEEDS:
            if seed == 42:
                summary = table[table.modele == name].iloc[0].to_dict()
            else:
                _, _, summary = train_one(name, cfg, seed=seed)
            confirmation.append({"modele": name, "seed": seed,
                                 "val_f1_macro": summary["val_f1_macro"],
                                 "val_accuracy": summary["val_accuracy"],
                                 "val_mae_ordinal": summary["val_mae_ordinal"]})
    conf = pd.DataFrame(confirmation)
    conf.to_csv(RESULTS / "confirmation_graines.csv", index=False)
    mean = conf.groupby("modele")[["val_f1_macro", "val_accuracy", "val_mae_ordinal"]].mean()
    std = conf.groupby("modele").val_f1_macro.std()
    ranking = mean.assign(ecart_type_f1=std).sort_values("val_f1_macro", ascending=False)
    ranking.to_csv(RESULTS / "classement_final.csv")
    best = ranking.index[0]
    selection = {"modele": best, "changement": configs[best], "config": {**BASE, **configs[best]},
                 "val_f1_macro_moyen": float(ranking.val_f1_macro.iloc[0]),
                 "val_f1_macro_ecart_type": float(ranking.ecart_type_f1.iloc[0]),
                 "graines": SEEDS}
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    if verbose:
        print(ranking.round(4).to_string())
        print("Modèle retenu :", best, configs[best])
    return table, ranking, selection


if __name__ == "__main__":
    run_all()
