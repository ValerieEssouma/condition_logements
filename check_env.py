"""Diagnostic de l'environnement.   Lancer :  python check_env.py   (depuis le dossier projet)

Vérifie les versions, le chargement du modèle et que les prédictions sont identiques
à celles obtenues lors de l'entraînement.
"""
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
problemes = []


def version(nom):
    try:
        return importlib.import_module(nom).__version__
    except Exception:
        return None


print(f"Python {platform.python_version()} ({platform.architecture()[0]}) sur {platform.system()}")
print("\nBibliothèques")
for nom, obligatoire in [("tensorflow", True), ("keras", True), ("numpy", True), ("pandas", True),
                         ("streamlit", True), ("altair", True), ("sklearn", False), ("joblib", False)]:
    v = version(nom)
    etat = "OK " if v else ("ERREUR" if obligatoire else "absent (facultatif)")
    print(f"  {nom:<12} {v or '-':<10} {etat}")
    if obligatoire and not v:
        problemes.append(f"{nom} n'est pas installé")

print("\nProjet")
for f in ["app.py", "models/best_model.keras", "models/preprocessor.json", "models/model_metadata.json",
          "data/kc_house_data.csv", "data/processed/test.csv", "results/predictions_test.csv"]:
    ok = (ROOT / f).exists()
    print(f"  {f:<34} {'OK' if ok else 'MANQUANT'}")
    if not ok:
        problemes.append(f"fichier manquant : {f}")

if not problemes:
    try:
        import numpy as np
        import pandas as pd
        from src.predict import PROBA_COLS, load_artifacts, predict
        model, pre, meta = load_artifacts()
        print(f"\nModèle chargé depuis : {meta['_model_source']}")
        test = pd.read_csv(ROOT / "data/processed/test.csv")
        saved = pd.read_csv(ROOT / "results/predictions_test.csv")
        out = predict(test, model, pre, meta)
        ecart = float(np.abs(out[PROBA_COLS].to_numpy() - saved[PROBA_COLS].to_numpy()).max())
        identiques = float((out["condition_predite"].to_numpy() == saved["condition_predite"].to_numpy()).mean())
        print(f"Écart maximal des probabilités : {ecart:.5f}  (attendu : moins de 0,001)")
        print(f"Classes prédites identiques     : {identiques:.2%}")
        if ecart > 1e-3:
            problemes.append("les prédictions diffèrent de celles de l'entraînement")
    except Exception as exc:
        problemes.append(f"chargement ou prédiction impossible : {exc}")

print("\n" + ("TOUT EST OK : vous pouvez lancer  streamlit run app.py" if not problemes
              else "PROBLÈMES DÉTECTÉS :\n  - " + "\n  - ".join(problemes)))
sys.exit(1 if problemes else 0)
