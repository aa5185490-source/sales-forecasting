import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.eda import (EDAError, monthly_seasonality, plot_discount_vs_profit,
                     plot_monthly_seasonality, plot_sales_by_group,
                     plot_sales_distribution, plot_sales_over_time,
                     sales_by_group, sales_over_time, save_figure,
                     summary_statistics)


@pytest.fixture
def df():
    dates = pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-12", "2016-02-02", "2016-02-03"])
    return pd.DataFrame({
        "Order Date": dates,
        "Sales": [10.0, 20.0, 30.0, 40.0, 50.0],
        "Category": ["A", "A", "B", "B", "B"],
        "Discount": [0.0, 0.1, 0.2, 0.0, 0.3],
        "Profit": [1.0, 2.0, -3.0, 4.0, -5.0],
    })


def test_summary_statistics_has_target_first(df):
    stats = summary_statistics(df)
    assert stats.index[0] == "Sales"
    assert stats.loc["Sales", "count"] == 5


def test_sales_over_time_weekly_fills_gaps(df):
    s = sales_over_time(df, freq="W")
    assert s.sum() == 150.0
    assert s.index.is_monotonic_increasing
    assert (s.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all()   # no missing weeks
    assert (s == 0).any()                                                         # gap weeks are zero


def test_sales_over_time_monthly(df):
    s = sales_over_time(df, freq="M")
    assert s.tolist() == [60.0, 90.0]


def test_invalid_frequency_raises(df):
    with pytest.raises(EDAError):
        sales_over_time(df, freq="Y")


def test_sales_by_group_sorted_desc(df):
    g = sales_by_group(df, "Category")
    assert g.to_dict() == {"B": 120.0, "A": 30.0}
    assert g.index[0] == "B"


def test_missing_column_raises(df):
    with pytest.raises(EDAError):
        sales_by_group(df, "Region")
    with pytest.raises(EDAError):
        plot_discount_vs_profit(df.drop(columns=["Profit"]))


def test_empty_dataframe_raises(df):
    with pytest.raises(EDAError):
        plot_sales_distribution(df.iloc[0:0])


def test_monthly_seasonality_values(df):
    s = sales_over_time(df, freq="M")
    seasonal = monthly_seasonality(s)
    assert seasonal.to_dict() == {1: 60.0, 2: 90.0}


@pytest.mark.parametrize("make", [
    lambda d: plot_sales_over_time(sales_over_time(d)),
    lambda d: plot_monthly_seasonality(sales_over_time(d, freq="M")),
    lambda d: plot_sales_by_group(d, "Category"),
    lambda d: plot_sales_distribution(d),
    lambda d: plot_discount_vs_profit(d),
])
def test_plots_return_figures(df, make):
    fig = make(df)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_empty_series_raises():
    with pytest.raises(EDAError):
        plot_sales_over_time(pd.Series(dtype=float))


def test_save_figure_creates_folders(df, tmp_path):
    out = save_figure(plot_sales_by_group(df, "Category"), tmp_path / "a" / "b" / "fig.png")
    assert out.is_file() and out.stat().st_size > 0


def test_input_not_modified(df):
    before = df.copy()
    sales_over_time(df); sales_by_group(df, "Category"); summary_statistics(df)
    pd.testing.assert_frame_equal(df, before)
