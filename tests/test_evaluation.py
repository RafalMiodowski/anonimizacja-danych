import numpy as np
import pandas as pd

from conftest import make_people
from synthanon.data import clean_data, detect_column_types, split_data
from synthanon.privacy import dcr, encode, membership_attack
from synthanon.similarity import column_tests, correlation_difference, ks_test


def prepared(people):
    clean, _ = clean_data(people, ["imie", "pesel"])
    train, holdout = split_data(clean)
    return train, holdout, detect_column_types(clean)


def test_identical_data_passes_all_tests(people):
    train, _, types = prepared(people)
    tests = column_tests(train, train.copy(), types)
    assert tests["zgodna"].all()
    assert correlation_difference(train, train.copy(), types) == 0


def test_shuffled_column_changes_correlation(people):
    train, _, types = prepared(people)
    broken = train.copy()
    broken["dochod"] = np.random.default_rng(1).permutation(broken["dochod"].values)
    assert correlation_difference(train, broken, types) > 0.3


def test_dcr_of_copy_is_zero(people):
    train, holdout, types = prepared(people)
    result = dcr(train, train.copy(), holdout, types)
    assert result["DCR_syntetyczne"] == 0
    assert result["kopie_proc"] == 100


def test_attack_detects_copied_data(people):
    # Kontrola poprawności: "generator", który kopiuje dane uczące, musi zostać wykryty.
    train, holdout, types = prepared(people)
    result = membership_attack(train, train.copy(), holdout, types)
    assert result["MIA_AUC"] > 0.9


def test_attack_on_independent_data_is_random(people):
    # Dane "syntetyczne" z innej próby tej samej populacji: nie zawierają nikogo
    # ze zbioru uczącego, więc atak nie powinien działać lepiej niż zgadywanie.
    train, holdout, types = prepared(people)
    independent, _ = clean_data(make_people(seed=99), ["imie", "pesel"])
    result = membership_attack(train, independent, holdout, types)
    assert result["MIA_AUC"] < 0.7

def test_ks_empty_column_returns_nan():
    statistic, p_value = ks_test(pd.Series([1.0, 2.0]), pd.Series([None, None], dtype=float))
    assert np.isnan(statistic) and np.isnan(p_value)
    
def test_encode_without_categorical_columns():
    df = pd.DataFrame({"a": np.arange(40.0)})
    encoded, = encode([df], {"a": "liczbowa"}, df)
    assert encoded.shape == (40, 1)