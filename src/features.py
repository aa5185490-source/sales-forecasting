"""Transform a sales time series into model-ready features (pipeline step 6).

All features for period t use only information available BEFORE t (lags and
rolling means of shifted values), so there is no leakage of the target.
"""
from __future__ import annotations

import pandas as pd

from src.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 4, 8)
DEFAULT_WINDOWS: tuple[int, ...] = (4, 8)


class FeatureError(Exception):
    """The series cannot be turned into features."""


def required_history(lags=DEFAULT_LAGS, windows=DEFAULT_WINDOWS) -> int:
    """Number of past periods needed before the first row has all features."""
    return max(max(lags), max(windows))


def build_features(series: pd.Series,
                   lags=DEFAULT_LAGS,
                   windows=DEFAULT_WINDOWS) -> pd.DataFrame:
    """Feature table with one row per period of `series` (early rows contain NaN).

    Columns: lag_k, roll_mean_w (mean of the w previous periods), and calendar
    features month, quarter, week_of_year. The last row may belong to a future
    period whose value is NaN: its features are still valid.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise FeatureError("The series must be indexed by dates.")
    feats = pd.DataFrame(index=series.index)
    for lag in lags:
        feats[f"lag_{lag}"] = series.shift(lag)
    past = series.shift(1)
    for window in windows:
        feats[f"roll_mean_{window}"] = past.rolling(window).mean()
    feats["month"] = series.index.month
    feats["quarter"] = series.index.quarter
    feats["week_of_year"] = series.index.isocalendar().week.astype(int).to_numpy()
    return feats


def relative_features(feats: pd.DataFrame, base_window: int) -> tuple[pd.DataFrame, pd.Series]:
    """Express lags and rolling means relative to the recent level.

    Tree models cannot predict values outside the range seen in training, so on
    a series with a trend they flatten out. Subtracting the recent average
    (`roll_mean_<base_window>`) turns the problem into "how far above or below
    the current level will next period be?", which stays in range.

    Returns (relative features, base level). The base rolling mean column is dropped
    because it becomes zero after the subtraction.
    """
    base_col = f"roll_mean_{base_window}"
    if base_col not in feats.columns:
        raise FeatureError(f"Column {base_col} not found; base_window must be one of the rolling windows.")
    base = feats[base_col]
    rel = feats.copy()
    for col in feats.columns:
        if col.startswith(("lag_", "roll_mean_")):
            rel[col] = feats[col] - base
    return rel.drop(columns=[base_col]), base


def make_supervised(series: pd.Series,
                    lags=DEFAULT_LAGS,
                    windows=DEFAULT_WINDOWS) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with all rows that have complete features and a known target."""
    needed = required_history(lags, windows)
    if len(series) <= needed:
        raise FeatureError(f"Need more than {needed} periods to build features, got {len(series)}.")
    feats = build_features(series, lags, windows)
    mask = feats.notna().all(axis=1) & series.notna()
    X, y = feats[mask], series[mask]
    logger.info("Supervised table: %d rows, %d features", len(X), X.shape[1])
    return X, y


def time_split(series: pd.Series, test_periods: int) -> tuple[pd.Series, pd.Series]:
    """Chronological split: the last `test_periods` periods become the test set."""
    if test_periods < 1:
        raise FeatureError("test_periods must be at least 1.")
    if test_periods >= len(series):
        raise FeatureError(f"test_periods ({test_periods}) must be smaller than the series length ({len(series)}).")
    return series.iloc[:-test_periods], series.iloc[-test_periods:]
