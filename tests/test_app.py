import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from conftest import make_people
from synthanon.experiment import prepare

APP = str(Path(__file__).parent.parent / "app.py")  # app.py leży w głównym folderze


def go_to(app: AppTest, step: str) -> AppTest:
    """Przechodzi do kroku przyciskiem w panelu bocznym."""
    return app.button(key=f"nav_{step}").click().run(timeout=60)


def prepared_app() -> AppTest:
    """Aplikacja z przygotowanymi danymi, bez wgrywania pliku."""
    app = AppTest.from_file(APP)
    app.session_state["prepared"] = prepare(make_people(), ["imie", "pesel"])
    app.session_state["prepared_seed"] = 42
    app.session_state["name"] = "test"
    app.run(timeout=60)
    return go_to(app, "generowanie")


def uploaded_app(name: str = "przyklad.csv", data: bytes | None = None) -> AppTest:
    """Aplikacja z wczytanym plikiem (pole wyboru pliku nie działa w testach)."""
    if data is None:
        data = make_people().to_csv(index=False).encode("utf-8")
    app = AppTest.from_file(APP)
    app.session_state["upload"] = {"name": name, "data": data}
    return app.run(timeout=60)


def test_app_starts_with_three_steps_in_sidebar():
    app = AppTest.from_file(APP).run(timeout=60)
    assert not app.exception
    labels = [b.label for b in app.sidebar.button if b.key.startswith("nav_")]
    assert labels == ["1. Dane", "2. Generowanie", "3. Wyniki"]


def test_help_window_opens():
    app = AppTest.from_file(APP).run(timeout=60)
    app.button(key="pomoc").click().run(timeout=60)
    assert not app.exception
    assert any("Do czego służy aplikacja" in m.value for m in app.markdown)


def test_uploaded_file_shows_suggestions_without_errors():
    app = uploaded_app()
    assert not app.exception and not app.error
    assert app.multiselect(key="drop").value == ["imie", "pesel"]


def test_settings_are_kept_after_changing_step():
    app = uploaded_app()
    app.slider(key="train_pct").set_value(80)
    app.number_input(key="seed").set_value(7).run(timeout=60)
    app.button(key="przygotuj").click().run(timeout=60)
    go_to(app, "generowanie")
    app.number_input(key="TVAE_epochs").set_value(5).run(timeout=60)
    go_to(app, "wyniki")
    go_to(app, "dane")
    assert app.slider(key="train_pct").value == 80
    assert app.number_input(key="seed").value == 7
    assert "prepared" in app.session_state
    go_to(app, "generowanie")
    assert app.number_input(key="TVAE_epochs").value == 5
    assert not app.exception


def test_many_duplicates_give_warning():
    # 40 różnych osób powtórzonych po 5 razy: 160 z 200 rekordów to duplikaty
    rows = "plec,region\n" + "".join(f"{p},{r}\n" for p in "KM" for r in range(20)) * 5
    app = uploaded_app("duplikaty.csv", rows.encode("utf-8"))
    app.button(key="przygotuj").click().run(timeout=60)
    assert any("powtarzających się" in w.value for w in app.warning)


def test_wrong_ctgan_batch_blocks_generation():
    app = prepared_app()
    app.number_input(key="CTGAN_batch").set_value(15).run(timeout=60)
    assert app.error and "wielokrotnością" in app.error[0].value
    assert app.button(key="generuj").disabled


def test_generation_and_results_page(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # wyniki trafią do folderu tymczasowego
    app = prepared_app()
    app.multiselect(key="algorithms").set_value(["Gaussian Copula"]).run(timeout=60)
    app.button(key="generuj").click().run(timeout=120)
    assert not app.exception and not app.error
    settings = json.loads(next(tmp_path.glob("wyniki/*/ustawienia.json")).read_text("utf-8"))
    # wybór CPU/GPU trafia do zapisanych ustawień (wynik zależy od komputera)
    assert settings["parametry"]["CTGAN"]["enable_gpu"] == (settings["obliczenia"] == "GPU")
    go_to(app, "wyniki")
    assert not app.exception
    assert len(app.metric) == 4


def test_reset_clears_everything():
    app = prepared_app()
    app.number_input(key="TVAE_epochs").set_value(5).run(timeout=60)
    app.button(key="reset").click().run(timeout=60)
    app.button(key="reset_confirm").click().run(timeout=60)
    assert not app.exception
    assert "prepared" not in app.session_state
    assert app.session_state["page"] == "dane"
    assert app.session_state["TVAE_epochs"] == 300