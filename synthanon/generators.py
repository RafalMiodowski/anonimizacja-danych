"""Trzy algorytmy generowania danych syntetycznych z biblioteki SDV (etap 3)."""

import random
import time

import numpy as np
import pandas as pd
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
    "CTGAN": {"epochs": 300, "batch_size": 500, "enable_gpu": False},
        "TVAE": {"epochs": 300, "batch_size": 500, "enable_gpu": False},
}


def set_seed(seed: int):
    """Ustawia ziarno losowości, żeby wynik dało się powtórzyć."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_metadata(df: pd.DataFrame, types: dict) -> Metadata:
    """Opis tabeli dla SDV z typami kolumn ustawionymi przez nas, a nie zgadywanymi."""
    columns = {}
    for col in df.columns:
        sdtype = "numerical" if types[col] == NUMERICAL else "categorical"
        columns[col] = {"sdtype": sdtype}
    return Metadata.load_from_dict({"tables": {TABLE: {"columns": columns}}})


def train_and_generate(name: str, train: pd.DataFrame, types: dict, params: dict | None = None, seed: int = 42) -> tuple:
    """Uczy wybrany algorytm na zbiorze uczącym i generuje tyle samo rekordów.

    Zwraca dane syntetyczne i czas trenowania w sekundach.
    """
    all_params = dict(DEFAULT_PARAMS[name])
    all_params.update(params or {})
    set_seed(seed)
    model = ALGORITHMS[name](build_metadata(train, types), **all_params)

    start = time.perf_counter()
    model.fit({TABLE: train})
    fit_seconds = time.perf_counter() - start
    # SDV generuje rekordy z własnym, stałym ziarnem. Podajemy mu nasze.
    model._set_random_state(seed)

    synthetic = model.sample(num_rows=len(train))
    if isinstance(synthetic, dict):  # SDV 2.x zwraca słownik tabel
        synthetic = synthetic[TABLE]
    return synthetic[list(train.columns)], fit_seconds