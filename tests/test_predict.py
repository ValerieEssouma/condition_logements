import numpy as np
import pandas as pd
import pytest

from src.features import RAW_FEATURES
from src.predict import PROBA_COLS, load_artifacts, predict


@pytest.fixture(scope="module")
def art():
    return load_artifacts()


def test_probabilites_somment_a_un(art):
    model, prep, meta = art
    out = predict(pd.read_csv("data/exemple_lot.csv")[RAW_FEATURES], model, prep, meta)
    assert np.allclose(out[PROBA_COLS].sum(axis=1), 1, atol=1e-4)
    assert out["condition_predite"].between(1, 5).all()


def test_reproduit_les_predictions_du_test(art):
    model, prep, meta = art
    ref = pd.read_csv("results/predictions_test.csv")
    test = pd.read_csv("data/processed/test.csv")
    out = predict(test[RAW_FEATURES], model, prep, meta)
    assert np.abs(out[PROBA_COLS].to_numpy() - ref[PROBA_COLS].to_numpy()).max() < 1e-3


def test_determinisme(art):
    model, prep, meta = art
    X = pd.read_csv("data/exemple_lot.csv")[RAW_FEATURES]
    a, b = predict(X, model, prep, meta), predict(X, model, prep, meta)
    assert np.array_equal(a[PROBA_COLS].to_numpy(), b[PROBA_COLS].to_numpy())
