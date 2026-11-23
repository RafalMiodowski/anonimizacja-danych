"""Pełny przebieg: przygotowanie danych, generowanie, ocena i zapis wyników."""

import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sdv
import sklearn
import torch

from synthanon.data import clean_data, detect_column_types, split_data
from synthanon.generators import train_and_generate
from synthanon.privacy import privacy_summary
from synthanon.similarity import similarity_summary


def prepare(df: pd.DataFrame, drop_columns: list, seed: int = 42, max_rows: int | None = None, train_size: float = 0.7) -> dict:
    """Czyszczenie (z ewentualną próbką), wykrycie typów i podział na zbiór uczący i kontrolny."""
    clean, report = clean_data(df, drop_columns, max_rows, seed)
    report["podzial_uczacy_proc"] = round(train_size * 100)
    types = detect_column_types(clean)
    train, holdout = split_data(clean, train_size=train_size, seed=seed)
    return {"train": train, "holdout": holdout, "types": types, "raport": report}


def evaluate_algorithm(name: str, prepared: dict, params: dict, seed: int = 42) -> dict:
    """Uczy jeden algorytm i ocenia jego dane syntetyczne."""
    train, holdout, types = prepared["train"], prepared["holdout"], prepared["types"]
    synth, seconds = train_and_generate(name, train, types, params, seed)
    return {
        "dane": synth,
        "czas_s": seconds,
        "podobienstwo": similarity_summary(train, synth, types),
        "prywatnosc": privacy_summary(train, synth, holdout, types, seed),
    }


def comparison_table(results: dict) -> pd.DataFrame:
    """Tabela porównawcza: wiersz = algorytm, kolumny = najważniejsze metryki."""
    rows = []
    for name, r in results.items():
        sim, priv = r["podobienstwo"], r["prywatnosc"]
        rows.append({
            "algorytm": name,
            "średnia KS": sim["srednia_KS"],
            "zgodne kategorie [%]": sim["zgodne_kategorie_proc"],
            "różnica korelacji": sim["roznica_korelacji"],
            "DCR syntetyczne": priv["DCR_syntetyczne"],
            "DCR kontrolne": priv["DCR_kontrolne"],
            "kopie [%]": priv["kopie_proc"],
            "AUC ataku MIA": priv["MIA_AUC"],
            "dokładność ataku MIA": priv["MIA_dokladnosc"],
            "czas uczenia [s]": r["czas_s"],
        })
    return pd.DataFrame(rows).set_index("algorytm")


def save_results(results: dict, table: pd.DataFrame, settings: dict,
                 name: str, folder: str = "wyniki") -> Path:
    """Zapisuje dane syntetyczne, metryki, tabelę porównawczą i ustawienia."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(folder) / f"{stamp}_{name}"
    out.mkdir(parents=True, exist_ok=True)

    metrics = {}
    for algo, r in results.items():
        file_name = algo.replace(" ", "_")
        r["dane"].to_csv(out / f"syntetyczne_{file_name}.csv", index=False, encoding="utf-8-sig")
        r["podobienstwo"]["testy"].to_csv(out / f"testy_{file_name}.csv", index=False, encoding="utf-8-sig")
        # brak wartości zapisujemy jako null, bo NaN nie jest poprawnym JSON-em
        metrics[algo] = {k: None if pd.isna(v) else float(v) for k, v in table.loc[algo].items()}
    table.to_csv(out / "tabela_porownawcza.csv", encoding="utf-8-sig")

    settings = dict(settings)
    settings["wersje"] = {"python": platform.python_version(), "sdv": sdv.__version__,
                          "torch": torch.__version__, "scikit-learn": sklearn.__version__,
                          "pandas": pd.__version__, "numpy": np.__version__,
                          "scipy": scipy.__version__}
    settings["sprzet"] = {
        "system": platform.platform(),
        "procesor": platform.processor(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "brak",
    }
    with open(out / "metryki.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out / "ustawienia.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    return out