from streamlit.testing.v1 import AppTest


def test_app_starts_with_three_tabs():
    app = AppTest.from_file("app.py").run(timeout=60)
    assert not app.exception
    assert [t.label for t in app.tabs] == ["1. Dane", "2. Generowanie", "3. Wyniki"]