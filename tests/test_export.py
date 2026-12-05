import pytest

from make_sample_data import make_sample
from src.export import export_results, summary_text
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def result():
    return run_pipeline(make_sample(), date_column="Order Date", target_column="Sales",
                        date_format="%m/%d/%Y", freq="M", n_estimators=20)


def test_export_creates_all_files(result, tmp_path):
    paths = export_results(result, tmp_path / "out", "M")
    assert set(paths) == {"clean_sales.csv", "series_m.csv", "comparison_single_split.csv",
                          "backtest_summary.csv", "backtest_by_fold.csv", "forecast.csv", "summary.txt"}
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths.values())


def test_exported_forecast_has_requested_rows(result, tmp_path):
    import pandas as pd
    paths = export_results(result, tmp_path, "M")
    assert len(pd.read_csv(paths["forecast.csv"])) == len(result.forecast)


def test_summary_mentions_model_and_period(result):
    text = summary_text(result, "M")
    assert result.best_model_name in text and "Rows loaded" in text and "Forecast for the next" in text
