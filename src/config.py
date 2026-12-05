"""Configuration loading.

Reads a YAML file and merges it over DEFAULT_CONFIG, so a partial
config file (or none at all) still produces a complete configuration.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "raw_path": "data/raw/Sample - Superstore.csv",
        "processed_dir": "data/processed",
        "encoding": "latin-1",
        "date_column": "Order Date",
        "target_column": "Sales",
        "date_format": "%m/%d/%Y",
        "required_columns": ["Order Date", "Sales"],
        "drop_columns": ["Row ID", "Customer ID", "Customer Name", "Postal Code"],
    },
    # frequency: "M" monthly (recommended for this dataset) or "W" weekly.
    # horizon / test_periods: None = use the defaults of the chosen frequency (see src/pipeline.py).
    "forecast": {"frequency": "M", "horizon": None, "test_periods": None},
    "model": {"n_estimators": 200, "random_state": 42, "model_dir": "models"},
    "logging": {"level": "INFO", "file": "logs/app.log"},
}


class ConfigError(Exception):
    """Raised when the configuration file is missing, unreadable or invalid."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict where `override` values replace/extend `base` recursively."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def validate_config(cfg: dict) -> None:
    """Check the values that would break the pipeline if wrong."""
    from src.pipeline import FREQ_DEFAULTS  # local import: avoids loading ML libraries just to read a config

    forecast = cfg["forecast"]
    freq = forecast["frequency"]
    if freq not in FREQ_DEFAULTS:
        raise ConfigError("forecast.frequency must be 'W' (weekly) or 'M' (monthly)")
    horizon = forecast["horizon"]
    if horizon is not None:
        low, high = FREQ_DEFAULTS[freq]["horizon_range"]
        if not isinstance(horizon, int) or not low <= horizon <= high:
            raise ConfigError(f"forecast.horizon must be an integer between {low} and {high} for frequency "
                              f"{freq!r}, or null for the default; got {horizon!r}")
    test_periods = forecast["test_periods"]
    if test_periods is not None and (not isinstance(test_periods, int) or test_periods < 1):
        raise ConfigError(f"forecast.test_periods must be a positive integer or null, got {test_periods!r}")
    n_estimators = cfg["model"]["n_estimators"]
    if not isinstance(n_estimators, int) or n_estimators < 1:
        raise ConfigError(f"model.n_estimators must be a positive integer, got {n_estimators!r}")
    if not cfg["data"]["required_columns"]:
        raise ConfigError("data.required_columns must not be empty")


def load_config(path: str | Path | None = None) -> dict:
    """Load configuration from `path`, falling back to defaults when path is None.

    Raises:
        ConfigError: if the file does not exist, is not valid YAML, or has bad values.
    """
    if path is None:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
    else:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        try:
            with path.open(encoding="utf-8") as f:
                user_cfg = yaml.safe_load(f) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(user_cfg, dict):
            raise ConfigError(f"Config root must be a mapping, got {type(user_cfg).__name__}")
        cfg = _deep_merge(DEFAULT_CONFIG, user_cfg)
    validate_config(cfg)
    return cfg
