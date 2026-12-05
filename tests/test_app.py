"""Headless smoke tests of the Streamlit app (uses the bundled synthetic sample)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.chdir(ROOT)   # the app uses paths relative to the project root
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


def test_app_runs_on_sample_data(app, monkeypatch):
    monkeypatch.chdir(ROOT)
    at = app.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert any("Model used" in s.value for s in at.success)


def test_same_date_and_sales_column_shows_error(app):
    at = app.run()
    at.sidebar.selectbox[1].select(at.sidebar.selectbox[0].value)   # sales column := date column
    at = at.run()
    assert not at.exception
    assert any("must be different" in e.value for e in at.error)


def test_weekly_mode_runs(app):
    at = app.run()
    at.sidebar.radio[0].set_value("W")
    at = at.run()
    assert not at.exception
