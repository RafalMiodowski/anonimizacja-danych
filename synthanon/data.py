"""Wczytywanie i przygotowanie danych (etap 2 karty pracy)."""

import csv
import io
import re

import pandas as pd
from sklearn.model_selection import train_test_split

NUMERICAL = "liczbowa"
CATEGORICAL = "kategoryczna"

# Słowa w nazwie kolumny, które wskazują na identyfikator bezpośredni (PL i EN).
IDENTIFIER_WORDS = [
    # polskie
    "imie", "imię", "nazwisko", "pesel", "nip", "regon", "telefon", "tel", "adres",
    "ulica", "pocztowy", "dowod", "dowód", "paszport", "konto", "email", "mail",
    # angielskie
    "id", "uuid", "name", "firstname", "lastname", "surname", "fullname", "username",
    "login", "phone", "mobile", "address", "street", "zip", "zipcode", "postcode",
    "postal", "ssn", "passport", "iban", "ip",
]
MAX_TEXT_CATEGORIES = 100  # kolumna tekstowa z większą liczbą wartości to np. data lub opis
ENCODINGS = ["utf-8", "cp1250", "latin-1"]  # kolejno próbowane; latin-1 odczyta każdy plik
DECIMAL_COMMA = re.compile(r"^-?\d+(,\d+)?$")  # liczba zapisana z przecinkiem, np. 1234,56
MIN_ROWS = 20  # mniej rekordów nie wystarczy do podziału i oceny prywatności


def load_csv(file) -> pd.DataFrame:
    """Wczytuje plik CSV z dowolnym separatorem (, ; tab |) i kodowaniem znaków."""
    if hasattr(file, "getvalue"):  # plik z interfejsu (Streamlit)
        raw = file.getvalue()
    else:  # ścieżka do pliku na dysku
        with open(file, "rb") as f:
            raw = f.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not raw.strip():
        raise ValueError("Plik jest pusty.")
    for encoding in ENCODINGS:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    try:
        separator = csv.Sniffer().sniff(text[:10000], delimiters=",;\t|").delimiter
    except csv.Error:  # np. plik z jedną kolumną
        separator = ","
    df = pd.read_csv(io.StringIO(text), sep=separator, na_values=["?", ""],
                     skipinitialspace=True, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return fix_decimal_comma(df)

def fix_decimal_comma(df: pd.DataFrame) -> pd.DataFrame:
    """Zamienia na liczby kolumny tekstowe z przecinkiem dziesiętnym (np. CSV z polskiego Excela)."""
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna().astype(str).str.strip()
        if len(values) > 0 and values.str.match(DECIMAL_COMMA).all() and values.str.contains(",").any():
            df[col] = pd.to_numeric(df[col].astype(str).str.strip().str.replace(",", "."),
                                    errors="coerce")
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

def column_words(name) -> list:
    """Dzieli nazwę kolumny na słowa: "CustomerId", "first_name", "ZIP Code" itp."""
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(name))  # IPAddress -> IP_Address
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)  # CustomerId -> Customer_Id
    return [w for w in re.split(r"[^0-9a-ząćęłńóśźż]+", name.lower()) if w]

def detect_identifiers(df: pd.DataFrame) -> dict:
    """Zwraca kolumny proponowane do usunięcia wraz z powodem.

    1. nazwa kolumny zawiera słowo z listy IDENTIFIER_WORDS,
    2. kolumna ma prawie same różne wartości (tekst lub liczby całkowite, np. numer klienta),
    3. kolumna tekstowa ma bardzo wiele różnych wartości (np. data, opis) - takiej
       kolumny nie da się dobrze modelować, a może pomóc rozpoznać osobę.
    """
    found = {}
    for col in df.columns:
        values = df[col].dropna()
        words = column_words(col)
        is_text = not pd.api.types.is_numeric_dtype(values)
        is_integer = pd.api.types.is_integer_dtype(values)
        almost_unique = len(values) > 0 and values.nunique() >= 0.95 * len(values)
        if any(w in words for w in IDENTIFIER_WORDS):
            found[col] = "nazwa kolumny"
        elif almost_unique and (is_text or is_integer):
            found[col] = "prawie same unikalne wartości"
        elif is_text and values.nunique() > MAX_TEXT_CATEGORIES:
            found[col] = f"ponad {MAX_TEXT_CATEGORIES} różnych wartości tekstowych"
    return found


def clean_data(df: pd.DataFrame, drop_columns: list, max_rows: int = None,
               seed: int = 42) -> tuple:
    """Usuwa wskazane i puste kolumny, puste wiersze i duplikaty.

    Gdy danych jest więcej niż max_rows, losuje próbkę (trening na milionach
    rekordów trwałby zbyt długo). Zwraca dane i krótki raport.
    """
    rows_before = len(df)
    df = df.drop(columns=drop_columns)
    if df.shape[1] == 0:
        raise ValueError("Usunięto wszystkie kolumny. Zostaw co najmniej jedną kolumnę z danymi.")
    empty_columns = [c for c in df.columns if df[c].isna().all()]
    df = df.drop(columns=empty_columns).dropna(how="all")
    rows_after_empty = len(df)
    df = df.drop_duplicates()
    duplicates = rows_after_empty - len(df)
    sampled = max_rows is not None and len(df) > max_rows
    if sampled:
        df = df.sample(max_rows, random_state=seed)
    report = {
        "usuniete_kolumny": list(drop_columns),
        "puste_kolumny": empty_columns,
        "puste_wiersze": rows_before - rows_after_empty,
        "duplikaty": duplicates,
        "losowa_probka": max_rows if sampled else "nie",
        "liczba_wierszy": len(df),
    }
    return df.reset_index(drop=True), report


def split_data(df: pd.DataFrame, train_size: float = 0.7, seed: int = 42) -> tuple:
    """Dzieli dane na zbiór uczący i kontrolny."""
    if len(df) < MIN_ROWS:
        raise ValueError(f"Za mało rekordów po czyszczeniu ({len(df)}), potrzeba co najmniej {MIN_ROWS}.")
    train, holdout = train_test_split(df, train_size=train_size, random_state=seed)
    return train.reset_index(drop=True), holdout.reset_index(drop=True)