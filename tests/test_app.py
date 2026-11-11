from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")  # app.py leży w głównym folderze


def test_app_starts_with_three_steps_in_sidebar():
    app = AppTest.from_file(APP).run(timeout=60)
    assert not app.exception
    assert app.sidebar.radio[0].options == ["1. Dane", "2. Generowanie", "3. Wyniki"]