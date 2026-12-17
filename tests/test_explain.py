import pandas as pd

from src.explain import local_effects
from src.features import RAW_FEATURES
from src.predict import load_artifacts


def test_effets_locaux():
    model, prep, meta = load_artifacts()
    X = pd.read_csv("data/exemple_lot.csv")[RAW_FEATURES].iloc[[0]]
    eff = local_effects(X, model, prep, meta)
    assert len(eff) == len(RAW_FEATURES) and eff["effet"].notna().all()
