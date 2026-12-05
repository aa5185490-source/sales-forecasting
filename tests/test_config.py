import pytest
from src.config import ConfigError, DEFAULT_CONFIG, load_config


def test_defaults_when_no_path():
    assert load_config() == DEFAULT_CONFIG


def test_partial_file_is_merged_with_defaults(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("forecast:\n  horizon: 6\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg["forecast"]["horizon"] == 6
    assert cfg["forecast"]["frequency"] == "M"          # default kept
    assert cfg["data"]["encoding"] == "latin-1"


def test_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_invalid_horizon_raises(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("forecast:\n  horizon: -3\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(f)


def test_invalid_yaml_raises(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("forecast: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(f)


def test_invalid_frequency_raises(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("forecast:\n  frequency: Y\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(f)


def test_example_config_is_valid():
    cfg = load_config("config.example.yaml")
    assert cfg["forecast"]["frequency"] == "M"
    assert cfg["forecast"]["horizon"] is None
