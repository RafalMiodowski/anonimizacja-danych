import json
import pandas as pd

from synthanon.experiment import comparison_table, evaluate_algorithm, prepare, save_results


def test_full_run_saves_results(people, tmp_path):
    prepared = prepare(people, ["imie", "pesel"])
    results = {"Gaussian Copula": evaluate_algorithm("Gaussian Copula", prepared, {})}
    table = comparison_table(results)
    folder = save_results(results, table, {"ziarno": 42}, "test", folder=tmp_path)
    assert "imie" not in results["Gaussian Copula"]["dane"].columns
    assert (folder / "tabela_porownawcza.csv").exists()
    assert (folder / "syntetyczne_Gaussian_Copula.csv").exists()
    assert (folder / "ustawienia.json").exists()



def test_messy_csv_runs_end_to_end(people, tmp_path):
    # Dane "z życia": kolumna logiczna, pusta kolumna, braki danych, kategoria z setkami wartości.
    messy = people.copy()
    messy["aktywny"] = messy["wiek"] > 40
    messy["pusta"] = None
    messy.loc[::7, "dochod"] = None
    messy["miasto"] = [f"miasto_{i % 150}" for i in range(len(messy))]
    prepared = prepare(messy, ["imie", "pesel"], max_rows=300)
    result = evaluate_algorithm("Gaussian Copula", prepared, {})
    assert len(result["dane"]) == len(prepared["train"])
    assert 0 <= result["prywatnosc"]["MIA_AUC"] <= 1



def test_user_can_change_split(people):
    prepared = prepare(people, ["imie", "pesel"], train_size=0.8)
    assert len(prepared["train"]) == 320 and len(prepared["holdout"]) == 80

def test_metrics_json_has_no_nan(tmp_path):
    # jedna kolumna liczbowa, więc różnicy korelacji nie da się policzyć
    df = pd.DataFrame({"x": [i * 1.5 for i in range(100)], "k": ["a", "b"] * 50})
    prepared = prepare(df, [])
    results = {"Gaussian Copula": evaluate_algorithm("Gaussian Copula", prepared, {})}
    folder = save_results(results, comparison_table(results), {}, "test", folder=tmp_path)
    text = (folder / "metryki.json").read_text(encoding="utf-8")
    assert "NaN" not in text
    assert json.loads(text)["Gaussian Copula"]["różnica korelacji"] is None