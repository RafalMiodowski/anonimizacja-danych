from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import make_people
from synthanon.experiment import prepare

APP = str(Path(__file__).parent.parent / "app.py")  # app.py leży w głównym folderze


def prepared_app() -> AppTest:
    """Aplikacja z przygotowanymi danymi, bez wgrywania pliku."""
    app = AppTest.from_file(APP)
    app.session_state["prepared"] = prepare(make_people(), ["imie", "pesel"])
    app.session_state["seed"] = 42
    app.session_state["name"] = "test"
    app.run(timeout=60)
    app.sidebar.radio[0].set_value("2. Generowanie").run(timeout=60)
    return app


def test_app_starts_with_three_steps_in_sidebar():
    app = AppTest.from_file(APP).run(timeout=60)
    assert not app.exception
    assert app.sidebar.radio[0].options == ["1. Dane", "2. Generowanie", "3. Wyniki"]


def test_help_window_opens():
    app = AppTest.from_file(APP).run(timeout=60)
    app.button(key="pomoc").click().run(timeout=60)
    assert not app.exception
    assert any("Do czego służy aplikacja" in m.value for m in app.markdown)


def test_wrong_ctgan_batch_blocks_generation():
    app = prepared_app()
    batch = [n for n in app.number_input if n.label == "CTGAN – batch"][0]
    batch.set_value(15).run(timeout=60)
    assert app.error and "wielokrotnością" in app.error[0].value
    assert app.button(key="generuj").disabled


def test_generation_and_results_page(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # wyniki trafią do folderu tymczasowego
    app = prepared_app()
    app.multiselect[0].set_value(["Gaussian Copula"]).run(timeout=60)
    app.button(key="generuj").click().run(timeout=120)
    assert not app.exception and not app.error
    app.sidebar.radio[0].set_value("3. Wyniki").run(timeout=60)
    assert not app.exception
    assert len(app.metric) == 4