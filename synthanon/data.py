"""Wczytywanie i przygotowanie danych (etap 2 karty pracy)."""

import pandas as pd
from sklearn.model_selection import train_test_split

NUMERICAL = "liczbowa"
CATEGORICAL = "kategoryczna"

# Słowa w nazwie kolumny, które wskazują na identyfikator bezpośredni.
IDENTIFIER_WORDS = ["imie", "imię", "nazwisko", "pesel", "email", "e-mail",
                    "telefon", "adres", "name", "phone", "id"]


def load_csv(file) -> pd.DataFrame:
    """Wczytuje plik CSV. Separator (przecinek, średnik) jest wykrywany automatycznie."""
    df = pd.read_csv(file, sep=None, engine="python", na_values=["?", ""],
                     skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_column_types(df: pd.DataFrame) -> dict:
    """Kolumna liczbowa to liczby o więcej niż 10 różnych wartościach, reszta to kategorie."""
    types = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 10:
            types[col] = NUMERICAL
        else:
            types[col] = CATEGORICAL
    return types


def detect_identifiers(df: pd.DataFrame) -> list:
    """Zwraca kolumny podejrzane o bycie identyfikatorem bezpośrednim.

    Kolumna jest podejrzana, gdy jej nazwa zawiera słowo z listy IDENTIFIER_WORDS
    albo gdy jest tekstowa i prawie każda wartość jest inna (np. imię i nazwisko).
    """
    found = []
    for col in df.columns:
        words = str(col).lower().replace("-", "_").replace(" ", "_").split("_")
        name_match = any(w in words for w in IDENTIFIER_WORDS)
        is_text = not pd.api.types.is_numeric_dtype(df[col])
        almost_unique = df[col].nunique() >= 0.95 * len(df)
        if name_match or (is_text and almost_unique):
            found.append(col)
    return found


def clean_data(df: pd.DataFrame, drop_columns: list) -> tuple:
    """Usuwa wskazane kolumny, puste wiersze i duplikaty. Zwraca dane i krótki raport."""
    rows_before = len(df)
    df = df.drop(columns=drop_columns)
    df = df.dropna(how="all")
    rows_after_empty = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report = {
        "usuniete_kolumny": list(drop_columns),
        "puste_wiersze": rows_before - rows_after_empty,
        "duplikaty": rows_after_empty - len(df),
        "liczba_wierszy": len(df),
    }
    return df, report


def split_data(df: pd.DataFrame, train_size: float = 0.7, seed: int = 42) -> tuple:
    """Dzieli dane na zbiór uczący i kontrolny."""
    train, holdout = train_test_split(df, train_size=train_size, random_state=seed)
    return train.reset_index(drop=True), holdout.reset_index(drop=True)