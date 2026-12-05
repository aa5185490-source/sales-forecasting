"""Explore and visualize the cleaned data (pipeline steps 4 and 5).

Every plot function returns a matplotlib Figure, so the same code serves
scripts (save_figure) and Streamlit (st.pyplot). Nothing is shown or saved
implicitly, and the input DataFrame is never modified.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src.logger import setup_logger

logger = setup_logger(__name__)

FREQ_LABELS = {"W": "Weekly", "M": "Monthly", "D": "Daily"}


class EDAError(Exception):
    """A column needed for an exploration step is missing or unusable."""


def _require(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise EDAError(f"Missing required columns: {missing}")
    if df.empty:
        raise EDAError("The dataset has no rows.")


# ---------------------------------------------------------------- explore
def summary_statistics(df: pd.DataFrame, target_column: str = "Sales") -> pd.DataFrame:
    """Descriptive statistics of the numeric columns (target first)."""
    _require(df, [target_column])
    numeric = df.select_dtypes("number")
    cols = [target_column] + [c for c in numeric.columns if c != target_column]
    return numeric[cols].describe().T.round(2)


def sales_over_time(df: pd.DataFrame,
                    date_column: str = "Order Date",
                    target_column: str = "Sales",
                    freq: str = "W") -> pd.Series:
    """Total sales per period. freq: 'D' daily, 'W' weekly, 'M' monthly.

    Periods with no orders are filled with 0 so the series has no gaps.
    """
    _require(df, [date_column, target_column])
    if freq not in FREQ_LABELS:
        raise EDAError(f"freq must be one of {list(FREQ_LABELS)}, got {freq!r}")
    rule = {"D": "D", "W": "W-SUN", "M": "MS"}[freq]
    series = df.set_index(date_column)[target_column].resample(rule).sum()
    series.name = target_column
    return series


def sales_by_group(df: pd.DataFrame, group_column: str,
                   target_column: str = "Sales") -> pd.Series:
    """Total sales per category of `group_column`, largest first."""
    _require(df, [group_column, target_column])
    return df.groupby(group_column)[target_column].sum().sort_values(ascending=False)


def monthly_seasonality(series: pd.Series) -> pd.Series:
    """Average sales per calendar month (1-12) from a time series."""
    if series.empty:
        raise EDAError("The time series is empty.")
    return series.groupby(series.index.month).mean()


# -------------------------------------------------------------- visualize
def plot_sales_over_time(series: pd.Series, freq: str = "W") -> Figure:
    """Line chart of sales over time with a 4-period rolling mean."""
    if series.empty:
        raise EDAError("The time series is empty.")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series.index, series.values, label=f"{FREQ_LABELS.get(freq, freq)} sales", alpha=0.6)
    ax.plot(series.index, series.rolling(4, min_periods=1).mean(), label="4-period average", linewidth=2)
    ax.set_title(f"{FREQ_LABELS.get(freq, freq)} sales over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_monthly_seasonality(series: pd.Series) -> Figure:
    """Bar chart of average sales per calendar month."""
    seasonal = monthly_seasonality(series)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(seasonal.index, seasonal.values)
    ax.set_xticks(range(1, 13))
    ax.set_title("Average sales by calendar month (seasonality)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average sales per period")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_sales_by_group(df: pd.DataFrame, group_column: str,
                        target_column: str = "Sales") -> Figure:
    """Horizontal bar chart of total sales per group (Category, Region, ...)."""
    totals = sales_by_group(df, group_column, target_column)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(totals))))
    ax.barh(totals.index.astype(str)[::-1], totals.values[::-1])
    ax.set_title(f"Total sales by {group_column}")
    ax.set_xlabel("Total sales")
    fig.tight_layout()
    return fig


def plot_sales_distribution(df: pd.DataFrame, target_column: str = "Sales") -> Figure:
    """Histogram of order-line sales on a log x-axis (sales are heavily right-skewed)."""
    _require(df, [target_column])
    values = df[target_column]
    values = values[values > 0]
    if values.empty:
        raise EDAError("No positive sales values to plot.")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(values, bins=40)
    ax.set_xscale("log")
    ax.set_title("Distribution of sales per order line (log scale)")
    ax.set_xlabel("Sales")
    ax.set_ylabel("Number of rows")
    fig.tight_layout()
    return fig


def plot_discount_vs_profit(df: pd.DataFrame) -> Figure:
    """Scatter of Discount vs Profit (needs both columns in the data)."""
    _require(df, ["Discount", "Profit"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(df["Discount"], df["Profit"], s=8, alpha=0.4)
    ax.axhline(0, color="grey", linewidth=1)
    ax.set_title("Discount vs Profit")
    ax.set_xlabel("Discount")
    ax.set_ylabel("Profit")
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> Path:
    """Save a figure (creating folders) and close it to free memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path
