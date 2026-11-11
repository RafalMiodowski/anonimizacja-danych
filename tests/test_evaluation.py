import numpy as np

from synthanon.data import clean_data, detect_column_types, split_data
from synthanon.similarity import column_tests, correlation_difference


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