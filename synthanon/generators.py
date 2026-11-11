"""Trzy algorytmy generowania danych syntetycznych z biblioteki SDV (etap 3)."""

import random
import time

import numpy as np
import torch
from sdv.metadata import Metadata
from sdv.single_table import (CTGANSynthesizer, GaussianCopulaSynthesizer,
                              TVAESynthesizer)

from synthanon.data import NUMERICAL

TABLE = "dane"

ALGORITHMS = {
    "Gaussian Copula": GaussianCopulaSynthesizer,
    "CTGAN": CTGANSynthesizer,
    "TVAE": TVAESynthesizer,
}

# Parametry domyślne. Użytkownik może je zmienić w interfejsie.
DEFAULT_PARAMS = {
    "Gaussian Copula": {"default_distribution": "beta"},
    "CTGAN": {"epochs": 300, "batch_size": 500, "enable_gpu": True},
    "TVAE": {"epochs": 300, "batch_size": 500},
}


def set_seed(seed: int):
    """Ustawia ziarno losowości, żeby wynik dało się powtórzyć."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_metadata(df, types: dict) -> Metadata:
    """Opis tabeli dla SDV z typami kolumn ustawionymi przez nas, a nie zgadywanymi."""
    metadata = Metadata.detect_from_dataframes({TABLE: df})
    # SDV potrafi uznać kolumnę o unikalnych liczbach za klucz główny. Nie chcemy tego.
    if metadata.tables[TABLE].primary_key is not None:
        metadata.remove_primary_key(table_name=TABLE)
    for col, col_type in types.items():
        sdtype = "numerical" if col_type == NUMERICAL else "categorical"
        metadata.update_column(col, table_name=TABLE, sdtype=sdtype)
    return metadata


def train_and_generate(name: str, train, types: dict, params: dict = None,
                       seed: int = 42) -> tuple:
    """Uczy wybrany algorytm na zbiorze uczącym i generuje tyle samo rekordów.

    Zwraca dane syntetyczne i czas trenowania w sekundach.
    """
    all_params = dict(DEFAULT_PARAMS[name])
    all_params.update(params or {})
    set_seed(seed)
    model = ALGORITHMS[name](build_metadata(train, types), **all_params)

    start = time.time()
    model.fit({TABLE: train})
    fit_seconds = time.time() - start

    synthetic = model.sample(num_rows=len(train))
    if isinstance(synthetic, dict):  # SDV 2.x zwraca słownik tabel
        synthetic = synthetic[TABLE]
    return synthetic[list(train.columns)], fit_seconds