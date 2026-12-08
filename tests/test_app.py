"""Run the Streamlit app headlessly with a model trained on synthetic data."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(saved_model, monkeypatch, tmp_path):
    monkeypatch.setenv("DIALECT_MODEL", str(saved_model))
    monkeypatch.setenv("DIALECT_DATA", str(tmp_path / "missing.csv"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def markdown_html(at):
    return "\n".join(m.value for m in at.markdown)


def test_identify_tab(app):
    assert not app.exception
    app.text_area[0].set_value("وش تبي تسوي بكرة؟")
    app.button(key="identify").click().run()
    assert not app.exception
    assert "Najdi" in app.success[0].value
    html = markdown_html(app)
    assert "<mark>" in html
    assert "ماذا تريد أن تفعل غداً؟" in html


def test_identify_tab_escapes_html(app):
    app.text_area[0].set_value("<b>bold</b> وش تبي")
    app.button(key="identify").click().run()
    html = markdown_html(app)
    assert "<b>bold</b>" not in html and "&lt;b&gt;bold&lt;/b&gt;" in html


def test_empty_input_warns(app):
    app.button(key="identify").click().run()
    assert "Please enter some Arabic text." in app.warning[0].value


def test_mixed_text_tab(app):
    app.text_area(key="mixed").set_value("وش تبي الحين؟\nعايز ايه دلوقتي؟")
    app.button(key="analyze").click().run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["0%", "0%", "50%", "50%"]


def test_missing_model_and_data_shows_instructions(monkeypatch, tmp_path):
    monkeypatch.setenv("DIALECT_MODEL", str(tmp_path / "none.joblib"))
    monkeypatch.setenv("DIALECT_DATA", str(tmp_path / "none.csv"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert "Build the dataset" in at.error[0].value
