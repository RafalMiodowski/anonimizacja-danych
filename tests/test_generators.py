import pandas as pd
import pytest

from synthanon.data import clean_data, detect_column_types
from synthanon.generators import ALGORITHMS, train_and_generate

# W testach tylko 1 epoka i CPU, żeby szło szybko. Sprawdzamy działanie, nie jakość.
FAST = {"Gaussian Copula": {}, "CTGAN": {"epochs": 1, "enable_gpu": False},
        "TVAE": {"epochs": 1, "enable_gpu": False}}


@pytest.fixture
def train(people) -> pd.DataFrame:
    """Dane testowe po usunięciu identyfikatorów, gotowe do uczenia."""
    clean, _ = clean_data(people, ["imie", "pesel"])
    return clean

@pytest.mark.parametrize("name", list(ALGORITHMS))
def test_generator_keeps_columns_and_size(name, train):
    types = detect_column_types(train)
    synth, seconds = train_and_generate(name, train, types, FAST[name])
    assert list(synth.columns) == list(train.columns)
    assert len(synth) == len(train)
    assert seconds >= 0


def test_same_seed_gives_same_data(train):
    types = detect_column_types(train)
    a, _ = train_and_generate("Gaussian Copula", train, types, seed=7)
    b, _ = train_and_generate("Gaussian Copula", train, types, seed=7)
    assert a.equals(b)


def test_different_seed_gives_different_data(train):
    types = detect_column_types(train)
    a, _ = train_and_generate("Gaussian Copula", train, types, seed=7)
    b, _ = train_and_generate("Gaussian Copula", train, types, seed=8)
    assert not a.equals(b)