import numpy as np
import pandas as pd
import pytest

from make_sample_data import make_sample
from src.data_loader import DataValidationError
from src.pipeline import PipelineError, run_pipeline


@pytest.fixture(scope="module")
def raw():
    return make_sample()


def run(raw, **kw):
    params = dict(date_column="Order Date", target_column="Sales", date_format="%m/%d/%Y")
    params.update(kw)
    return run_pipeline(raw, **params, n_estimators=30)


def test_default_is_monthly(raw):
    r = run(raw)
    assert len(r.forecast) == 3 and len(r.test) == 6
    assert r.forecast.index.min() > r.series.index.max()


def test_weekly_pipeline_end_to_end(raw):
    r = run(raw, freq="W", horizon=8)
    assert len(r.forecast) == 8 and (r.forecast >= 0).all()
    assert r.best_model_name in set(r.comparison["Model"])
    assert len(r.test) == 12 and r.train.index.max() < r.test.index.min()
    assert r.summary["rows_after"] <= r.summary["rows_before"]
    assert r.forecast.index.min() > r.series.index.max()


def test_best_model_has_lowest_backtest_mae(raw):
    r = run(raw)
    complete = r.backtest[r.backtest["Folds"] == r.backtest["Folds"].max()]
    assert r.best_model_name == complete.sort_values("MAE").iloc[0]["Model"]
    assert r.backtest["Folds"].max() == 4
    assert r.model is not None and r.model.name == r.best_model_name


def test_test_periods_can_be_overridden(raw):
    assert len(run(raw, test_periods=4).test) == 4


def test_monthly_pipeline(raw):
    r = run(raw, freq="M", horizon=3)
    assert len(r.forecast) == 3 and len(r.test) == 6


def test_identity_columns_are_dropped(raw):
    df = raw.assign(**{"Customer Name": "x"})
    r = run(df, drop_columns=["Customer Name"])
    assert "Customer Name" not in r.clean.columns


def test_missing_column_raises(raw):
    with pytest.raises(DataValidationError):
        run(raw.drop(columns=["Sales"]))


def test_non_numeric_sales_raises(raw):
    bad = raw.copy(); bad["Sales"] = "abc"
    with pytest.raises(DataValidationError):
        run(bad)


def test_too_little_history_raises(raw):
    short = raw[raw["Order Date"].str.endswith("2014")].head(200)
    with pytest.raises(PipelineError, match="at least"):
        run(short)


@pytest.mark.parametrize("kw", [{"horizon": 30}, {"freq": "Y"}])
def test_bad_settings_raise(raw, kw):
    with pytest.raises(PipelineError):
        run(raw, **kw)


def test_input_not_modified(raw):
    before = raw.copy()
    run(raw)
    pd.testing.assert_frame_equal(raw, before)
