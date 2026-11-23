"""Ocena podobieństwa statystycznego danych syntetycznych do rzeczywistych (etap 4)."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from synthanon.data import NUMERICAL

ALPHA = 0.05  # poziom istotności testów


def ks_test(real: pd.Series, synth: pd.Series) -> tuple[float, float]:
    """Test Kołmogorowa-Smirnowa dla kolumny liczbowej. Zwraca statystykę i p."""
    real, synth = real.dropna(), synth.dropna()
    if len(real) == 0:  # brak wartości rzeczywistych: nie ma z czym porównać
        return float("nan"), float("nan")
    if len(synth) == 0:  # generator nie wytworzył żadnej wartości: największa różnica
        return 1.0, 0.0
    result = ks_2samp(real, synth)
    return float(result.statistic), float(result.pvalue)


def chi2_test(real: pd.Series, synth: pd.Series) -> tuple[float, float]:
    """Test chi-kwadrat dla kolumny kategorycznej na tabeli liczebności kategorii."""
    real = real.astype(str)
    synth = synth.astype(str)
    counts = pd.DataFrame({
        "rzeczywiste": real.value_counts(),
        "syntetyczne": synth.value_counts(),
    }).fillna(0)
    if len(counts) < 2:  # jedna kategoria: rozkłady są identyczne
        return 0.0, 1.0
    statistic, p_value, _, _ = chi2_contingency(counts.T.values)
    return float(statistic), float(p_value)


def column_tests(real: pd.DataFrame, synth: pd.DataFrame, types: dict) -> pd.DataFrame:
    """Wynik testu dla każdej kolumny: KS dla liczbowych, chi-kwadrat dla kategorycznych."""
    rows = []
    for col, col_type in types.items():
        if col_type == NUMERICAL:
            statistic, p_value = ks_test(real[col], synth[col])
            test = "KS"
        else:
            statistic, p_value = chi2_test(real[col], synth[col])
            test = "chi-kwadrat"
        rows.append({"kolumna": col, "test": test, "statystyka": statistic,
                     "p": p_value, "zgodna": p_value > ALPHA})
    return pd.DataFrame(rows)


def correlation_difference(real: pd.DataFrame, synth: pd.DataFrame, types: dict) -> float:
    """Średnia bezwzględna różnica macierzy korelacji Pearsona kolumn liczbowych."""
    numeric = [c for c, t in types.items() if t == NUMERICAL]
    if len(numeric) < 2:
        return float("nan")
    # Stała kolumna nie ma korelacji (NaN). Liczymy ją jako 0, żeby taka kolumna
    # w danych syntetycznych zwiększała różnicę, a nie ją ukrywała.
    diff = (real[numeric].corr().fillna(0) - synth[numeric].corr().fillna(0)).abs()
    # bierzemy tylko pary nad przekątną, żeby każdą parę liczyć raz
    upper = diff.values[np.triu_indices(len(numeric), k=1)]
    return float(upper.mean())


def similarity_summary(real: pd.DataFrame, synth: pd.DataFrame, types: dict) -> dict:
    """Podsumowanie podobieństwa do tabeli porównawczej."""
    tests = column_tests(real, synth, types)
    ks = tests[tests["test"] == "KS"]
    chi = tests[tests["test"] == "chi-kwadrat"]
    return {
        "srednia_KS": float(ks["statystyka"].mean()) if len(ks) else float("nan"),
        "zgodne_kategorie_proc": float(chi["zgodna"].mean() * 100) if len(chi) else float("nan"),
        "roznica_korelacji": correlation_difference(real, synth, types),
        "testy": tests,
    }