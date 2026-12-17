import numpy as np
import pandas as pd
import pytest

from src.features import RAW_FEATURES, NumpyPreprocessor, add_features
from src.predict import load_artifacts, validate


@pytest.fixture(scope="module")
def sample():
    df = pd.read_csv("data/exemple_lot.csv")
    return df


def test_exemple_valide(sample):
    assert validate(sample) == []


def test_colonne_manquante(sample):
    assert "Colonnes manquantes" in validate(sample.drop(columns=["grade"]))[0]


def test_valeur_negative(sample):
    bad = sample.copy()
    bad.loc[0, "sqft_living"] = -5
    assert any("négatives" in e for e in validate(bad))


def test_renovation_avant_construction(sample):
    bad = sample.copy()
    bad.loc[0, ["yr_built", "yr_renovated"]] = [2000, 1990]
    assert any("rénovation" in e for e in validate(bad))


def test_preprocesseur_json_dimensions(sample):
    prep = NumpyPreprocessor.load("models/preprocessor.json")
    Z = prep.transform(add_features(sample[RAW_FEATURES]))
    assert Z.shape == (len(sample), 87)
    assert np.isfinite(Z).all()
