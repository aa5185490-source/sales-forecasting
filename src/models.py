"""Forecasting models (pipeline step: AI).

Every model has the same interface:
    model.fit(train_series) -> model
    model.predict(horizon)  -> pd.Series of `horizon` future periods
so baselines and the machine-learning model can be compared fairly.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.features import DEFAULT_LAGS, DEFAULT_WINDOWS, build_features, relative_features, required_history
from src.logger import setup_logger

logger = setup_logger(__name__)


class ModelError(Exception):
    """Training or prediction cannot be done with the given input."""


class BaseForecaster:
    name = "base"

    def __init__(self) -> None:
        self.history_: pd.Series | None = None

    def fit(self, series: pd.Series) -> "BaseForecaster":
        if series.empty:
            raise ModelError("Cannot fit on an empty series.")
        if series.isna().any():
            raise ModelError("The training series contains missing values.")
        self.history_ = series.copy()
        self._fit(series)
        return self

    def _fit(self, series: pd.Series) -> None:  # overridden when training is needed
        pass

    def predict(self, horizon: int) -> pd.Series:
        if self.history_ is None:
            raise ModelError("Call fit() before predict().")
        if horizon < 1:
            raise ModelError("horizon must be at least 1.")
        index = self._future_index(horizon)
        return pd.Series(self._predict(horizon, index), index=index, name="forecast")

    def _predict(self, horizon: int, index: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError

    def _future_index(self, horizon: int) -> pd.DatetimeIndex:
        idx = self.history_.index
        freq = idx.freq or pd.infer_freq(idx)
        if freq is None:
            raise ModelError("Could not determine the date frequency of the series.")
        return pd.date_range(start=idx[-1] + pd.tseries.frequencies.to_offset(freq), periods=horizon, freq=freq)


class NaiveForecaster(BaseForecaster):
    """Baseline 1: every future period equals the last observed value."""
    name = "Naive (last value)"

    def _predict(self, horizon, index):
        return np.repeat(self.history_.iloc[-1], horizon)


class MovingAverageForecaster(BaseForecaster):
    """Baseline 2: every future period equals the mean of the last `window` periods."""

    def __init__(self, window: int = 4) -> None:
        super().__init__()
        self.window = window
        self.name = f"Moving average ({window})"

    def _predict(self, horizon, index):
        return np.repeat(self.history_.iloc[-self.window:].mean(), horizon)


class SeasonalNaiveForecaster(BaseForecaster):
    """Baseline 3: repeat the values observed one season ago (52 weeks / 12 months)."""

    def __init__(self, season_length: int = 52) -> None:
        super().__init__()
        self.season_length = season_length
        self.name = f"Seasonal naive ({season_length})"

    def _predict(self, horizon, index):
        values = self.history_.to_numpy()
        if len(values) < self.season_length:
            logger.warning("History shorter than one season: falling back to the last value.")
            return np.repeat(values[-1], horizon)
        start = len(values) - self.season_length
        return np.array([values[start + (h % self.season_length)] for h in range(horizon)])


class RandomForestForecaster(BaseForecaster):
    """Random Forest on lag, rolling-mean and calendar features.

    The model predicts the difference between next period's sales and the recent
    average level (see features.relative_features), then adds the level back, so
    it can follow a rising or falling trend. Multi-step forecasts are recursive:
    each prediction is appended to the history and used to build the next features.
    """

    def __init__(self, lags=DEFAULT_LAGS, windows=DEFAULT_WINDOWS,
                 n_estimators: int = 200, random_state: int = 42) -> None:
        super().__init__()
        self.lags, self.windows = tuple(lags), tuple(windows)
        self.base_window = min(self.windows)
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
        self.feature_names_: list[str] = []
        self.name = "Random Forest"

    def _fit(self, series: pd.Series) -> None:
        min_rows = required_history(self.lags, self.windows) + 10
        if len(series) < min_rows:
            raise ModelError(f"Need at least {min_rows} periods to train, got {len(series)}.")
        X, base = relative_features(build_features(series, self.lags, self.windows), self.base_window)
        mask = X.notna().all(axis=1) & base.notna()
        X, y = X[mask], (series - base)[mask]
        self.feature_names_ = list(X.columns)
        self.model.fit(X, y)
        logger.info("Random Forest trained on %d rows", len(X))

    def _predict(self, horizon, index):
        history = self.history_.copy()
        predictions = []
        for date in index:
            extended = pd.concat([history, pd.Series([np.nan], index=[date])])
            X, base = relative_features(build_features(extended, self.lags, self.windows), self.base_window)
            delta = float(self.model.predict(X.iloc[[-1]][self.feature_names_])[0])
            value = max(float(base.iloc[-1]) + delta, 0.0)        # sales cannot be negative
            predictions.append(value)
            history = pd.concat([history, pd.Series([value], index=[date])])
        return np.array(predictions)

    def feature_importance(self) -> pd.Series:
        """Importance of each feature (useful to explain the model in the report/app)."""
        if not self.feature_names_:
            raise ModelError("Call fit() first.")
        return pd.Series(self.model.feature_importances_, index=self.feature_names_).sort_values(ascending=False)


def save_model(model: BaseForecaster, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)
    return path


def load_model(path: str | Path) -> BaseForecaster:
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"Model file not found: {path}")
    return joblib.load(path)
