import numpy as np
import pandas as pd
import pytest

from src.models import (ModelError, MovingAverageForecaster, NaiveForecaster,
                        RandomForestForecaster, SeasonalNaiveForecaster,
                        load_model, save_model)


@pytest.fixture
def seasonal_series():
    """4 years of weekly sales with trend + yearly seasonality + small noise."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2014-01-05", periods=208, freq="W-SUN")
    t = np.arange(208)
    values = 1000 + 3 * t + 400 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 40, 208)
    return pd.Series(values, index=idx, name="Sales")


def test_naive_repeats_last_value(seasonal_series):
    f = NaiveForecaster().fit(seasonal_series).predict(4)
    assert (f == seasonal_series.iloc[-1]).all()


def test_forecast_index_continues_the_series(seasonal_series):
    f = NaiveForecaster().fit(seasonal_series).predict(3)
    assert f.index[0] == seasonal_series.index[-1] + pd.Timedelta(weeks=1)
    assert len(f) == 3 and f.index.is_monotonic_increasing


def test_moving_average(seasonal_series):
    f = MovingAverageForecaster(4).fit(seasonal_series).predict(2)
    assert f.iloc[0] == seasonal_series.iloc[-4:].mean()


def test_seasonal_naive_uses_last_season(seasonal_series):
    f = SeasonalNaiveForecaster(52).fit(seasonal_series).predict(3)
    assert f.tolist() == seasonal_series.iloc[-52:-49].tolist()


def test_seasonal_naive_short_history_falls_back(seasonal_series):
    f = SeasonalNaiveForecaster(52).fit(seasonal_series.iloc[:20]).predict(2)
    assert (f == seasonal_series.iloc[19]).all()


def test_random_forest_forecasts_and_is_non_negative(seasonal_series):
    rf = RandomForestForecaster(n_estimators=50).fit(seasonal_series)
    f = rf.predict(8)
    assert len(f) == 8 and (f >= 0).all() and not f.isna().any()


def test_random_forest_beats_naive_on_seasonal_data(seasonal_series):
    train, test = seasonal_series.iloc[:-12], seasonal_series.iloc[-12:]
    rf = RandomForestForecaster(n_estimators=100).fit(train).predict(12)
    naive = NaiveForecaster().fit(train).predict(12)
    assert np.abs(rf.to_numpy() - test.to_numpy()).mean() < np.abs(naive.to_numpy() - test.to_numpy()).mean()


def test_random_forest_is_deterministic(seasonal_series):
    a = RandomForestForecaster(n_estimators=30, random_state=1).fit(seasonal_series).predict(4)
    b = RandomForestForecaster(n_estimators=30, random_state=1).fit(seasonal_series).predict(4)
    pd.testing.assert_series_equal(a, b)


def test_random_forest_too_little_data_raises(seasonal_series):
    with pytest.raises(ModelError):
        RandomForestForecaster().fit(seasonal_series.iloc[:15])


def test_predict_before_fit_raises():
    with pytest.raises(ModelError):
        NaiveForecaster().predict(3)


def test_invalid_horizon_and_bad_input(seasonal_series):
    with pytest.raises(ModelError):
        NaiveForecaster().fit(seasonal_series).predict(0)
    with pytest.raises(ModelError):
        NaiveForecaster().fit(pd.Series(dtype=float))
    bad = seasonal_series.copy(); bad.iloc[3] = np.nan
    with pytest.raises(ModelError):
        NaiveForecaster().fit(bad)


def test_feature_importance(seasonal_series):
    imp = RandomForestForecaster(n_estimators=30).fit(seasonal_series).feature_importance()
    assert abs(imp.sum() - 1.0) < 1e-6 and imp.index[0] in imp.index


def test_save_and_load_roundtrip(seasonal_series, tmp_path):
    rf = RandomForestForecaster(n_estimators=20).fit(seasonal_series)
    path = save_model(rf, tmp_path / "m" / "rf.joblib")
    pd.testing.assert_series_equal(rf.predict(3), load_model(path).predict(3))


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(ModelError):
        load_model(tmp_path / "missing.joblib")
