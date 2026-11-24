import io

import pandas as pd
import pytest

from synthanon.data import (CATEGORICAL, NUMERICAL, clean_data, detect_column_types,
                            detect_identifiers, load_csv, split_data)


# ---------- wczytywanie ----------

def test_load_csv_with_semicolon():
    df = load_csv(io.BytesIO(b"a;b\n1;x\n2;?\n"))
    assert list(df.columns) == ["a", "b"]
    assert df["b"].isna().sum() == 1  # "?" traktujemy jako brak danych


def test_load_csv_polish_encoding_and_tabs():
    text = "miasto\twiek\nŁódź\t30\nGdańsk\t40\n".encode("cp1250")
    df = load_csv(io.BytesIO(text))
    assert list(df.columns) == ["miasto", "wiek"]
    assert df["miasto"][0] == "Łódź"


def test_decimal_comma_from_polish_excel():
    df = load_csv(io.BytesIO("saldo;wiek\n1234,56;30\n99,5;41\n".encode("cp1250")))
    assert df["saldo"].tolist() == [1234.56, 99.5]


# ---------- typy kolumn i identyfikatory ----------

def test_column_types(people):
    types = detect_column_types(people)
    assert types["dochod"] == NUMERICAL
    assert types["plec"] == CATEGORICAL


def test_identifiers_detected(people):
    found = detect_identifiers(people)
    assert "imie" in found and "pesel" in found
    assert "wiek" not in found and "plec" not in found


def test_english_column_names_are_recognised():
    df = pd.DataFrame({"CustomerId": [1, 2, 2], "Surname": ["A", "B", "B"],
                       "first_name": ["x", "y", "y"], "E-mail": ["a", "b", "b"],
                       "Age": [30, 40, 40], "CreditCard": [0, 1, 1]})
    found = detect_identifiers(df)
    assert {"CustomerId", "Surname", "first_name", "E-mail"} <= set(found)
    assert "Age" not in found and "CreditCard" not in found


def test_unique_codes_and_zip_are_suggested():
    n = 300
    df = pd.DataFrame({
        "ncodpers": range(1000, 1000 + n),  # numer klienta, każdy inny
        "fecha_alta": [f"2015-01-{i % 28 + 1:02d}-{i}" for i in range(n)],  # tekst, każdy inny
        "ZIP Code": [90000 + i % 50 for i in range(n)],  # kod pocztowy, rozpoznany po nazwie
        "wiek": [20 + i % 50 for i in range(n)],
    })
    found = detect_identifiers(df)
    assert {"ncodpers", "fecha_alta", "ZIP Code"} <= set(found)
    assert "wiek" not in found


# ---------- czyszczenie i podział ----------

def test_clean_removes_identifiers_and_duplicates(people):
    doubled = people.drop(columns=["imie", "pesel"])
    doubled = pd.concat([doubled, doubled.iloc[:5]])
    clean, report = clean_data(doubled, [])
    assert report["duplikaty"] == 5
    clean, _ = clean_data(people, ["imie", "pesel"])
    assert "imie" not in clean.columns and "pesel" not in clean.columns


def test_clean_drops_empty_columns_and_samples(people):
    people["pusta"] = None
    clean, report = clean_data(people, ["imie", "pesel"], max_rows=100)
    assert "pusta" not in clean.columns
    assert len(clean) == 100 and report["losowa_probka"] == 100


def test_split_70_30(people):
    train, holdout = split_data(people)
    assert len(train) == 280 and len(holdout) == 120


def test_too_few_rows_raises():
    with pytest.raises(ValueError):
        split_data(pd.DataFrame({"a": range(5)}))

def test_empty_file_gives_clear_message():
    with pytest.raises(ValueError, match="pusty"):
        load_csv(io.BytesIO(b""))


def test_removing_all_columns_gives_clear_message(people):
    with pytest.raises(ValueError, match="wszystkie kolumny"):
        clean_data(people, list(people.columns))