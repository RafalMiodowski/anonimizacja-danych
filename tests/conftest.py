"""Małe sztuczne dane do testów (bez sieci, bez prawdziwych zbiorów)."""

import numpy as np
import pandas as pd
import pytest


def make_people(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Tabela sztucznych osób: dwa identyfikatory (imie, pesel) i cztery zwykłe kolumny.

    Dochód zależy od wieku, żeby można było sprawdzić zachowanie korelacji.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    return pd.DataFrame({
        "imie": [f"Osoba{seed}_{i}" for i in range(n)],
        "pesel": [f"{90010100000 + seed * n + i}" for i in range(n)],
        "wiek": age,
        "dochod": age * 100 + rng.normal(0, 500, n),
        "plec": rng.choice(["K", "M"], n),
        "wyksztalcenie": rng.choice(["podstawowe", "srednie", "wyzsze"], n),
    })


@pytest.fixture
def people() -> pd.DataFrame:
    """400 sztucznych osób do testów."""
    return make_people()