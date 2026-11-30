import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import make_people

APP = str(Path(__file__).parent.parent / "app.py")  # app.py leży w głównym folderze


def uploaded_app(name: str = "przyklad.csv", data: bytes | None = None) -> AppTest:
    """Aplikacja z wczytanym plikiem (pole wyboru pliku nie działa w testach)."""
    if data is None:
        data = make_people().to_csv(index=False).encode("utf-8")
    app = AppTest.from_file(APP)
    app.session_state["upload"] = {"name": name, "data": data}
    return app.run(timeout=60)


def prepared_app() -> AppTest:
    """Aplikacja z wczytanym plikiem i przygotowanymi danymi."""
    app = uploaded_app()
    return app.button(key="przygotuj").click().run(timeout=60)


def generated_app(tmp_path, monkeypatch) -> AppTest:
    """Aplikacja z wynikami Gaussian Copula zapisanymi w folderze tymczasowym."""
    monkeypatch.chdir(tmp_path)
    app = prepared_app()
    app.multiselect(key="algorithms").set_value(["Gaussian Copula"]).run(timeout=60)
    return app.button(key="generuj").click().run(timeout=120)


def headers(app: AppTest) -> list:
    """Tytuły widocznych sekcji bez ikon, np. „1. Dane”."""
    return [h.value.split(": ", 1)[-1] for h in app.subheader]


def test_app_starts_with_file_section_only():
    app = AppTest.from_file(APP).run(timeout=60)
    assert not app.exception
    assert headers(app) == ["1. Dane"]


def test_uploaded_file_shows_suggestions_without_errors():
    app = uploaded_app()
    assert not app.exception and not app.error
    drop = next(m for m in app.multiselect if m.label == "Kolumny do usunięcia")
    assert drop.value == ["imie", "pesel"]


def test_prepared_data_shows_generation_section():
    app = prepared_app()
    assert not app.exception and not app.error
    assert "prepared" in app.session_state
    assert headers(app) == ["1. Dane", "2. Generowanie"]


def test_small_holdout_gives_warning():
    # 40 różnych osób powtórzonych po 5 razy: po usunięciu duplikatów zostaje 40 rekordów
    rows = "plec,region\n" + "".join(f"{p},{r}\n" for p in "KM" for r in range(20)) * 5
    app = uploaded_app("duplikaty.csv", rows.encode("utf-8"))
    app.button(key="przygotuj").click().run(timeout=60)
    assert any("mniej niż" in w.value for w in app.warning)


def test_wrong_ctgan_batch_blocks_generation():
    app = prepared_app()
    app.number_input(key="CTGAN_batch").set_value(15).run(timeout=60)
    assert app.error and "wielokrotnością" in app.error[0].value
    assert app.button(key="generuj").disabled


def test_generation_saves_results_on_cpu(tmp_path, monkeypatch):
    app = generated_app(tmp_path, monkeypatch)
    assert not app.exception and not app.error
    assert headers(app) == ["1. Dane", "2. Generowanie", "3. Wyniki"]
    settings = json.loads(next(tmp_path.glob("wyniki/*/ustawienia.json")).read_text("utf-8"))
    # CTGAN i TVAE zawsze liczą na procesorze
    assert not settings["parametry"]["CTGAN"]["enable_gpu"]
    assert not settings["parametry"]["TVAE"]["enable_gpu"]
    assert len(app.metric) == 8  # 4 przy danych i 4 przy prywatności


def test_results_chart_for_every_column(tmp_path, monkeypatch):
    app = generated_app(tmp_path, monkeypatch)
    for column in app.session_state["prepared"]["types"]:
        app.selectbox(key="wynik_kolumna").set_value(column).run(timeout=60)
        assert not app.exception


def test_preparing_again_and_reset_clear_results(tmp_path, monkeypatch):
    app = generated_app(tmp_path, monkeypatch)
    assert "results" in app.session_state
    app.button(key="przygotuj").click().run(timeout=60)
    assert "results" not in app.session_state
    assert headers(app) == ["1. Dane", "2. Generowanie"]
    app.button(key="reset").click().run(timeout=60)
    assert not app.exception
    assert "upload" not in app.session_state and "prepared" not in app.session_state
    assert headers(app) == ["1. Dane"]