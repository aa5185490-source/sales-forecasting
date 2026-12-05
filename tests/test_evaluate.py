import numpy as np
import pandas as pd
import pytest

from src.evaluate import compare_models, evaluate_forecast, mae, mape, rmse, rolling_backtest, wape
from src.models import MovingAverageForecaster, NaiveForecaster, RandomForestForecaster


def test_metrics_known_values():
    actual, pred = [100, 200, 300], [110, 190, 330]
    assert mae(actual, pred) == pytest.approx(50 / 3)
    assert rmse(actual, pred) == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert mape(actual, pred) == pytest.approx((10 / 100 + 10 / 200 + 30 / 300) / 3 * 100)
    assert wape(actual, pred) == pytest.approx(50 / 600 * 100)


def test_perfect_forecast_is_zero():
    r = evaluate_forecast([1, 2, 3], [1, 2, 3])
    assert all(v == 0 for v in r.values())


def test_mape_ignores_zero_actuals():
    assert mape([0, 100], [50, 110]) == pytest.approx(10.0)
    assert np.isnan(mape([0, 0], [1, 1]))


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        mae([1, 2], [1])
    with pytest.raises(ValueError):
        rmse([], [])


def test_compare_models_sorted_and_aligned():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2014-01-05", periods=120, freq="W-SUN")
    s = pd.Series(1000 + 300 * np.sin(2 * np.pi * np.arange(120) / 52) + rng.normal(0, 30, 120), index=idx)
    train, test = s.iloc[:-12], s.iloc[-12:]
    table, preds = compare_models([NaiveForecaster(), MovingAverageForecaster(4),
                                   RandomForestForecaster(n_estimators=30)], train, test)
    assert list(table["MAE"]) == sorted(table["MAE"])
    assert set(preds) == set(table["Model"])
    assert all((p.index == test.index).all() for p in preds.values())


def test_compare_models_reports_failed_model():
    idx = pd.date_range("2014-01-05", periods=20, freq="W-SUN")   # train = 15 periods: too short for the RF
    s = pd.Series(np.arange(20.0), index=idx)
    table, _ = compare_models([NaiveForecaster(), RandomForestForecaster()], s.iloc[:-5], s.iloc[-5:])
    failed = table[table["Model"] == "Random Forest"].iloc[0]
    assert "Need at least" in failed["Error"]


def _seasonal(n=60):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2013-01-01", periods=n, freq="MS")
    return pd.Series(1000 + 300 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 30, n), index=idx)


def test_rolling_backtest_structure():
    s = _seasonal()
    summary, per_fold = rolling_backtest(lambda: [NaiveForecaster(), MovingAverageForecaster(3)], s, folds=4, horizon=3)
    assert set(summary["Model"]) == {"Naive (last value)", "Moving average (3)"}
    assert (summary["Folds"] == 4).all()
    assert list(summary["MAE"]) == sorted(summary["MAE"])
    assert sorted(per_fold["Fold"].unique()) == [1, 2, 3, 4]


def test_rolling_backtest_never_trains_on_the_future():
    s = _seasonal()
    seen = []

    class Spy(NaiveForecaster):
        name = "Spy"
        def fit(self, series):
            seen.append(series.index.max())
            return super().fit(series)

    rolling_backtest(lambda: [Spy()], s, folds=3, horizon=2)
    # each fold trains on strictly less data than the end of the series, in increasing order
    assert seen == sorted(seen) and seen[-1] == s.index[-3]


def test_rolling_backtest_invalid_arguments():
    s = _seasonal(10)
    with pytest.raises(ValueError):
        rolling_backtest(lambda: [NaiveForecaster()], s, folds=4, horizon=3)
    with pytest.raises(ValueError):
        rolling_backtest(lambda: [NaiveForecaster()], s, folds=0, horizon=1)
