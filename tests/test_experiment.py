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