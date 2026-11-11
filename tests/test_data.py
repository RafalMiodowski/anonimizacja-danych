import io

import pandas as pd

from synthanon.data import (CATEGORICAL, NUMERICAL, clean_data, detect_column_types,
                            detect_identifiers, load_csv, split_data)


def test_load_csv_with_semicolon():
    df = load_csv(io.StringIO("a;b\n1;x\n2;?\n"))
    assert list(df.columns) == ["a", "b"]
    assert df["b"].isna().sum() == 1  # "?" traktujemy jako brak danych


def test_column_types(people):
    types = detect_column_types(people)
    assert types["dochod"] == NUMERICAL
    assert types["plec"] == CATEGORICAL


def test_identifiers_detected(people):
    found = detect_identifiers(people)
    assert "imie" in found and "pesel" in found
    assert "wiek" not in found and "plec" not in found


def test_clean_removes_identifiers_and_duplicates(people):
    doubled = people.drop(columns=["imie", "pesel"])
    doubled = pd.concat([doubled, doubled.iloc[:5]])
    clean, report = clean_data(doubled, [])
    assert report["duplikaty"] == 5
    clean, _ = clean_data(people, ["imie", "pesel"])
    assert "imie" not in clean.columns and "pesel" not in clean.columns


def test_split_70_30(people):
    train, holdout = split_data(people)
    assert len(train) == 280 and len(holdout) == 120