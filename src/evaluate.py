"""Forecast metrics and model comparison (evaluation evidence for the report).

MAPE is unstable when actual values are near zero (weeks without orders), so
WAPE is reported too: total absolute error divided by total actual sales.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import BaseForecaster, ModelError


def _arrays(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape or a.size == 0:
        raise ValueError("actual and predicted must be non-empty and have the same length.")
    return a, p


def mae(actual, predicted) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted) -> float:
    a, p = _arrays(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, predicted) -> float:
    """Mean absolute percentage error in %, ignoring periods where actual is 0."""
    a, p = _arrays(actual, predicted)
    mask = a != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def wape(actual, predicted) -> float:
    """Weighted absolute percentage error in %."""
    a, p = _arrays(actual, predicted)
    total = np.abs(a).sum()
    return float("nan") if total == 0 else float(np.abs(a - p).sum() / total * 100)


def evaluate_forecast(actual, predicted) -> dict:
    return {"MAE": mae(actual, predicted), "RMSE": rmse(actual, predicted),
            "MAPE %": mape(actual, predicted), "WAPE %": wape(actual, predicted)}


def compare_models(models: list[BaseForecaster], train: pd.Series,
                   test: pd.Series) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Fit every model on `train`, forecast len(test) periods and score against `test`.

    Returns (results table sorted by MAE, {model name: predictions}). A model that
    fails is skipped with its error reported in the 'Error' column.
    """
    rows, predictions = [], {}
    for model in models:
        try:
            forecast = model.fit(train).predict(len(test))
            forecast.index = test.index   # align on the test dates
            predictions[model.name] = forecast
            rows.append({"Model": model.name, **evaluate_forecast(test, forecast)})
        except ModelError as exc:
            rows.append({"Model": model.name, "Error": str(exc)})
    table = pd.DataFrame(rows)
    if "MAE" in table:
        table = table.sort_values("MAE", na_position="last")
    return table.reset_index(drop=True).round(2), predictions


def rolling_backtest(make_models, series: pd.Series, folds: int,
                     horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin evaluation: several consecutive train/test windows.

    The last `folds * horizon` periods are split into `folds` test windows of
    `horizon` periods. For each window the models are retrained on everything
    before it, so every score comes from data the model has never seen, and the
    result does not depend on one lucky or unlucky window (e.g. only the
    holiday peak).

    `make_models` is a function returning a fresh list of models.
    Returns (summary, per_fold): summary has the mean metrics per model and the
    number of folds it completed; per_fold has one row per model and fold.
    """
    if folds < 1 or horizon < 1:
        raise ValueError("folds and horizon must be at least 1.")
    if folds * horizon >= len(series):
        raise ValueError("The series is too short for this many backtest folds.")
    parts = []
    for fold in range(1, folds + 1):
        cut = len(series) - (folds - fold + 1) * horizon
        table, _ = compare_models(make_models(), series.iloc[:cut], series.iloc[cut:cut + horizon])
        table.insert(0, "Fold", fold)
        parts.append(table)
    per_fold = pd.concat(parts, ignore_index=True)
    if "MAE" not in per_fold:
        return pd.DataFrame(columns=["Model", "Folds", "MAE", "RMSE", "MAPE %", "WAPE %"]), per_fold
    done = per_fold.dropna(subset=["MAE"])
    summary = (done.groupby("Model")
               .agg(Folds=("Fold", "nunique"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean"),
                    **{"MAPE %": ("MAPE %", "mean"), "WAPE %": ("WAPE %", "mean")})
               .reset_index().sort_values("MAE").reset_index(drop=True))
    return summary.round(2), per_fold


# ------------------------------------------------------------------ plots
import matplotlib.pyplot as plt  # noqa: E402  (kept next to the plot functions)
from matplotlib.figure import Figure  # noqa: E402


def plot_actual_vs_predicted(train: pd.Series, test: pd.Series,
                             predictions: dict[str, pd.Series],
                             history_periods: int = 26) -> Figure:
    """Last part of the training data, the real test values and each model's forecast."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tail = train.iloc[-history_periods:]
    ax.plot(tail.index, tail.values, color="grey", label="Train (history)")
    ax.plot(test.index, test.values, color="black", linewidth=2.5, label="Actual (test)")
    for name, pred in predictions.items():
        ax.plot(pred.index, pred.values, linestyle="--", marker="o", markersize=3, label=name)
    ax.set_title("Actual vs predicted sales on the test period")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_future_forecast(series: pd.Series, forecast: pd.Series,
                         band: float | None = None, history_periods: int = 52) -> Figure:
    """History plus the future forecast; `band` draws a +/- typical-error range."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tail = series.iloc[-history_periods:]
    ax.plot(tail.index, tail.values, color="grey", label="History")
    ax.plot(forecast.index, forecast.values, color="tab:blue", marker="o", linewidth=2, label="Forecast")
    if band is not None:
        ax.fill_between(forecast.index, (forecast - band).clip(lower=0), forecast + band,
                        color="tab:blue", alpha=0.2, label=f"Typical error (+/- {band:,.0f})")
    ax.set_title("Sales forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_metric_comparison(table: pd.DataFrame, metric: str = "MAE") -> Figure:
    """Bar chart of one metric per model (lower is better)."""
    ok = table.dropna(subset=[metric])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(ok["Model"][::-1], ok[metric][::-1])
    ax.set_title(f"{metric} by model (lower is better)")
    ax.set_xlabel(metric)
    fig.tight_layout()
    return fig
