import numpy as np
import pandas as pd
import pytest

from src.features import (FeatureError, build_features, make_supervised,
                          relative_features, required_history, time_split)


@pytest.fixture
def series():
    idx = pd.date_range("2016-01-03", periods=40, freq="W-SUN")
    return pd.Series(np.arange(1.0, 41.0), index=idx, name="Sales")


def test_required_history():
    assert required_history((1, 2, 3), (4,)) == 4
    assert required_history((1, 12), (4,)) == 12


def test_lag_and_rolling_values(series):
    f = build_features(series, lags=(1, 2), windows=(3,))
    assert f["lag_1"].iloc[5] == series.iloc[4]
    assert f["lag_2"].iloc[5] == series.iloc[3]
    # rolling mean uses only PAST values: mean of periods 2,3,4 for period 5
    assert f["roll_mean_3"].iloc[5] == series.iloc[2:5].mean()


def test_no_target_leakage(series):
    f = build_features(series, lags=(1,), windows=(3,))
    changed = series.copy()
    changed.iloc[10] = 999.0
    f2 = build_features(changed, lags=(1,), windows=(3,))
    # features of period 10 must not depend on its own value
    assert f.iloc[10].equals(f2.iloc[10])


def test_calendar_features(series):
    f = build_features(series)
    assert {"month", "quarter", "week_of_year"} <= set(f.columns)
    assert f["month"].iloc[0] == 1


def test_requires_datetime_index():
    with pytest.raises(FeatureError):
        build_features(pd.Series([1.0, 2.0, 3.0]))


def test_make_supervised_drops_incomplete_rows(series):
    X, y = make_supervised(series, lags=(1, 2), windows=(4,))
    assert len(X) == len(y) == 40 - 4
    assert not X.isna().any().any()
    assert (X.index == y.index).all()


def test_make_supervised_too_short_raises(series):
    with pytest.raises(FeatureError):
        make_supervised(series.iloc[:5], lags=(1, 2), windows=(8,))


def test_time_split_is_chronological(series):
    train, test = time_split(series, 12)
    assert len(train) == 28 and len(test) == 12
    assert train.index.max() < test.index.min()


@pytest.mark.parametrize("n", [0, 40, 100])
def test_time_split_invalid(series, n):
    with pytest.raises(FeatureError):
        time_split(series, n)


def test_relative_features_subtract_recent_level(series):
    f = build_features(series, lags=(1, 2), windows=(4, 8))
    rel, base = relative_features(f, 4)
    assert "roll_mean_4" not in rel.columns
    assert rel["lag_1"].iloc[10] == f["lag_1"].iloc[10] - f["roll_mean_4"].iloc[10]
    assert rel["month"].iloc[10] == f["month"].iloc[10]        # calendar features untouched
    assert base.equals(f["roll_mean_4"])


def test_relative_features_unknown_window_raises(series):
    f = build_features(series, lags=(1,), windows=(4,))
    with pytest.raises(FeatureError):
        relative_features(f, 8)
