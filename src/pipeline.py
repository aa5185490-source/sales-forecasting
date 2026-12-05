"""End-to-end workflow used by the Streamlit app and by scripts.

Load (done by the caller) -> Validate -> Clean -> Transform -> Train/compare ->
Rolling backtest -> Forecast. Keeping it here (not inside app.py) makes it
testable without a browser.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.cleaning import clean_data, cleaning_summary
from src.data_loader import ValidationReport, raise_if_invalid, validate_data
from src.eda import sales_over_time
from src.evaluate import compare_models, rolling_backtest
from src.features import required_history, time_split
from src.logger import setup_logger
from src.models import (BaseForecaster, ModelError, MovingAverageForecaster, NaiveForecaster,
                        RandomForestForecaster, SeasonalNaiveForecaster)

logger = setup_logger(__name__)

# Settings per aggregation level (periods are weeks for "W", months for "M").
# Monthly is the main mode: weekly store sales are very noisy (see report).
FREQ_DEFAULTS = {
    "M": {"label": "Monthly", "unit": "months", "test_periods": 6, "season_length": 12,
          "lags": (1, 2, 3, 6), "windows": (3, 6), "horizon": 3, "horizon_range": (1, 6),
          "backtest_horizon": 3, "backtest_folds": 4},
    "W": {"label": "Weekly", "unit": "weeks", "test_periods": 12, "season_length": 52,
          "lags": (1, 2, 3, 4, 8), "windows": (4, 8), "horizon": 8, "horizon_range": (4, 12),
          "backtest_horizon": 12, "backtest_folds": 4},
}


class PipelineError(Exception):
    """The workflow cannot run with this data/settings (message is user-friendly)."""


@dataclass
class PipelineResult:
    clean: pd.DataFrame
    validation: ValidationReport
    summary: dict
    freq: str
    series: pd.Series
    train: pd.Series
    test: pd.Series
    comparison: pd.DataFrame
    predictions: dict[str, pd.Series]
    best_model_name: str
    selection_basis: str
    forecast: pd.Series
    error_band: float
    model: BaseForecaster
    backtest: pd.DataFrame | None = None
    backtest_by_fold: pd.DataFrame | None = None
    feature_importance: pd.Series | None = None
    notes: list[str] = field(default_factory=list)


def make_models(freq: str, n_estimators: int = 200, random_state: int = 42) -> list[BaseForecaster]:
    s = FREQ_DEFAULTS[freq]
    return [NaiveForecaster(),
            MovingAverageForecaster(min(s["windows"])),
            SeasonalNaiveForecaster(s["season_length"]),
            RandomForestForecaster(s["lags"], s["windows"], n_estimators, random_state)]


def run_pipeline(raw: pd.DataFrame, *, date_column: str, target_column: str,
                 date_format: str | None = None, freq: str = "M", horizon: int | None = None,
                 test_periods: int | None = None, drop_columns: list[str] | None = None,
                 n_estimators: int = 200, random_state: int = 42) -> PipelineResult:
    """Validate, clean, aggregate, compare models, backtest and forecast the future.

    The model used for the forecast is the one with the lowest mean MAE in the rolling
    backtest (or in the single test window if the series is too short for a backtest).

    Raises DataValidationError (bad data) or PipelineError (not enough history,
    bad settings); both carry readable messages for the user.
    """
    if freq not in FREQ_DEFAULTS:
        raise PipelineError(f"Unsupported frequency {freq!r}; use 'W' or 'M'.")
    s = FREQ_DEFAULTS[freq]
    horizon = horizon or s["horizon"]
    test_periods = test_periods or s["test_periods"]
    low, high = s["horizon_range"]
    if not low <= horizon <= high:
        raise PipelineError(f"For {s['label'].lower()} forecasts the horizon must be between {low} and {high}.")

    report = validate_data(raw, [date_column, target_column], date_column, target_column, date_format)
    raise_if_invalid(report)
    clean = clean_data(raw, date_column, target_column, date_format, drop_columns)
    if clean.empty:
        raise PipelineError("No usable rows remain after cleaning.")
    summary = cleaning_summary(raw, clean, date_column, target_column)

    series = sales_over_time(clean, date_column, target_column, freq)
    min_train = required_history(s["lags"], s["windows"]) + 10
    needed = test_periods + min_train + 1
    if len(series) < needed:
        raise PipelineError(
            f"Only {len(series)} {s['unit']} of data, but at least {needed} are needed "
            f"(test period + feature history + training). Use more data or a different frequency.")

    def factory():
        return make_models(freq, n_estimators, random_state)

    train, test = time_split(series, test_periods)
    comparison, predictions = compare_models(factory(), train, test)
    ok = comparison[comparison["MAE"].notna()] if "MAE" in comparison else comparison.iloc[0:0]
    if ok.empty:
        raise PipelineError("No model could be trained on this data.")
    best_name, best_rmse, basis = str(ok.iloc[0]["Model"]), float(ok.iloc[0]["RMSE"]), "single test window"

    backtest = by_fold = None
    n_folds = min(s["backtest_folds"], (len(series) - min_train) // s["backtest_horizon"])
    if n_folds >= 2:
        backtest, by_fold = rolling_backtest(factory, series, n_folds, s["backtest_horizon"])
        # only models that completed every fold are comparable
        complete = backtest[backtest["Folds"] == backtest["Folds"].max()] if not backtest.empty else backtest
        if not complete.empty:
            best_name, best_rmse = str(complete.iloc[0]["Model"]), float(complete.iloc[0]["RMSE"])
            basis = f"mean MAE over {n_folds} rolling backtest folds of {s['backtest_horizon']} {s['unit']}"

    final = next(m for m in factory() if m.name == best_name)
    try:
        forecast = final.fit(series).predict(horizon)
    except ModelError as exc:
        raise PipelineError(f"Forecasting failed: {exc}") from exc
    importance = final.feature_importance() if isinstance(final, RandomForestForecaster) else None

    notes = []
    if not isinstance(final, RandomForestForecaster):
        notes.append("A simple baseline beat the Random Forest, so the baseline is used for the forecast.")
    logger.info("Best model: %s (selected by %s)", best_name, basis)
    return PipelineResult(
        clean=clean, validation=report, summary=summary, freq=freq, series=series, train=train, test=test,
        comparison=comparison, predictions=predictions, best_model_name=best_name, selection_basis=basis,
        forecast=forecast, error_band=best_rmse, model=final, backtest=backtest, backtest_by_fold=by_fold,
        feature_importance=importance, notes=notes)
