"""Streamlit app: upload sales data -> validate/clean -> explore -> compare models -> forecast.

Run from the project root:  streamlit run app.py
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ConfigError, load_config
from src.data_loader import DataLoadError, DataValidationError, load_data
from src.eda import (EDAError, plot_discount_vs_profit, plot_monthly_seasonality, plot_sales_by_group,
                     plot_sales_distribution, plot_sales_over_time, summary_statistics)
from src.evaluate import plot_actual_vs_predicted, plot_future_forecast, plot_metric_comparison
from src.pipeline import FREQ_DEFAULTS, PipelineError, run_pipeline

SAMPLE_PATH = Path("data/sample/sample_sales.csv")
DATE_FORMATS = {"Auto-detect": None, "MM/DD/YYYY": "%m/%d/%Y", "DD/MM/YYYY": "%d/%m/%Y", "YYYY-MM-DD": "%Y-%m-%d"}
USER_ERRORS = (DataLoadError, DataValidationError, PipelineError, EDAError, ConfigError)

st.set_page_config(page_title="Sales Forecasting", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read uploaded bytes, trying UTF-8 first and then latin-1 (Superstore's encoding)."""
    try:
        return load_data(io.BytesIO(content), "utf-8")
    except DataLoadError:
        return load_data(io.BytesIO(content), "latin-1")


@st.cache_data(show_spinner=False)
def read_csv_path(path: str, encoding: str) -> pd.DataFrame:
    return load_data(path, encoding)


@st.cache_data(show_spinner="Running the workflow...")
def cached_pipeline(raw: pd.DataFrame, **kwargs):
    return run_pipeline(raw, **kwargs)


def get_config() -> dict:
    return load_config("config.yaml" if Path("config.yaml").is_file() else None)


def pick_data(cfg: dict) -> tuple[pd.DataFrame, str]:
    """Uploaded file first, then the configured dataset, then the bundled synthetic sample."""
    upload = st.sidebar.file_uploader("Upload a sales CSV", type=["csv"])
    if upload is not None:
        return read_csv_bytes(upload.getvalue()), f"uploaded file: {upload.name}"
    raw_path = Path(cfg["data"]["raw_path"])
    if raw_path.is_file():
        return read_csv_path(str(raw_path), cfg["data"]["encoding"]), f"dataset: {raw_path.name}"
    if SAMPLE_PATH.is_file():
        return read_csv_path(str(SAMPLE_PATH), "utf-8"), "bundled SYNTHETIC sample (not real data)"
    raise DataLoadError("No data found. Upload a CSV or place the dataset at the path in config.yaml.")


def main() -> None:
    st.title("📈 Sales Forecasting")
    st.caption("Upload your sales history, check the data, and get a forecast with an honest comparison "
               "against simple baselines.")
    try:
        cfg = get_config()
        raw, source = pick_data(cfg)
    except USER_ERRORS as exc:
        st.error(f"Could not load the data: {exc}")
        st.stop()
    st.sidebar.success(f"Using {source}")

    # ---- settings
    columns = list(raw.columns)
    default_date = cfg["data"]["date_column"] if cfg["data"]["date_column"] in columns else columns[0]
    default_target = cfg["data"]["target_column"] if cfg["data"]["target_column"] in columns else columns[-1]
    date_column = st.sidebar.selectbox("Date column", columns, index=columns.index(default_date))
    target_column = st.sidebar.selectbox("Sales column", columns, index=columns.index(default_target))
    date_format_label = st.sidebar.selectbox("Date format", list(DATE_FORMATS), index=0)
    freq = st.sidebar.radio("Aggregate sales by", list(FREQ_DEFAULTS),
                            index=list(FREQ_DEFAULTS).index(cfg["forecast"]["frequency"]),
                            format_func=lambda k: FREQ_DEFAULTS[k]["label"])
    low, high = FREQ_DEFAULTS[freq]["horizon_range"]
    start = cfg["forecast"]["horizon"] if cfg["forecast"]["horizon"] and low <= cfg["forecast"]["horizon"] <= high \
        else FREQ_DEFAULTS[freq]["horizon"]
    horizon = st.sidebar.slider(f"Forecast horizon ({'weeks' if freq == 'W' else 'months'})", low, high, start)

    if date_column == target_column:
        st.error("The date column and the sales column must be different.")
        st.stop()

    try:
        result = cached_pipeline(
            raw, date_column=date_column, target_column=target_column,
            date_format=DATE_FORMATS[date_format_label], freq=freq, horizon=horizon,
            test_periods=cfg["forecast"]["test_periods"],
            drop_columns=[c for c in cfg["data"]["drop_columns"] if c in columns],
            n_estimators=cfg["model"]["n_estimators"], random_state=cfg["model"]["random_state"])
    except USER_ERRORS as exc:
        st.error(f"The workflow could not run: {exc}")
        st.info("Check the column choices and date format in the sidebar, or upload a file with a date "
                "column and a numeric sales column.")
        st.stop()

    tab_data, tab_explore, tab_forecast, tab_about = st.tabs(["1. Data", "2. Explore", "3. Forecast", "About & limits"])

    with tab_data:
        s = result.summary
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows loaded", f"{s['rows_before']:,}")
        c2.metric("Rows after cleaning", f"{s['rows_after']:,}")
        c3.metric("Rows removed", f"{s['rows_removed']:,}")
        c4.metric("Total sales", f"{s['total_sales']:,.0f}")
        st.caption(f"Date range: {s['start_date']:%Y-%m-%d} to {s['end_date']:%Y-%m-%d}")
        for warning in result.validation.warnings:
            st.warning(warning)
        st.subheader("Preview of the cleaned data")
        preview = result.clean.head(100).copy()
        preview[date_column] = preview[date_column].dt.date      # hide the 00:00:00 time part
        st.dataframe(preview)
        st.download_button("Download cleaned data (CSV)", result.clean.to_csv(index=False).encode("utf-8"),
                           file_name="clean_data.csv", mime="text/csv")
        st.subheader("Summary statistics")
        st.dataframe(summary_statistics(result.clean, target_column))

    with tab_explore:
        left, right = st.columns(2)
        left.pyplot(plot_sales_over_time(result.series, freq))
        right.pyplot(plot_monthly_seasonality(result.series))
        group_options = [c for c in ("Category", "Region", "Segment") if c in result.clean.columns]
        if group_options:
            group = st.selectbox("Total sales by", group_options)
            st.pyplot(plot_sales_by_group(result.clean, group, target_column))
        left2, right2 = st.columns(2)
        left2.pyplot(plot_sales_distribution(result.clean, target_column))
        if {"Discount", "Profit"} <= set(result.clean.columns):
            right2.pyplot(plot_discount_vs_profit(result.clean))

    with tab_forecast:
        if result.backtest is not None:
            folds = int(result.backtest["Folds"].max())
            st.subheader("Which model forecasts best? (rolling backtest)")
            st.caption(f"The data is cut at {folds} points in time. Each model is trained on what came before and "
                       "tested on the periods after, then the errors are averaged. Lower error is better. "
                       "The best model here is used for the forecast.")
            st.dataframe(result.backtest)
            st.pyplot(plot_metric_comparison(result.backtest, "MAE"))
        else:
            st.info("Not enough history for a rolling backtest, so the model was chosen from a single test window.")
        st.subheader(f"Look at the last {len(result.test)} periods")
        st.dataframe(result.comparison)
        st.pyplot(plot_actual_vs_predicted(result.train, result.test, result.predictions))

        st.subheader(f"Forecast for the next {horizon} {'weeks' if freq == 'W' else 'months'}")
        st.success(f"Model used: **{result.best_model_name}** (selected by {result.selection_basis})")
        for note in result.notes:
            st.info(note)
        st.pyplot(plot_future_forecast(result.series, result.forecast, result.error_band))
        table = result.forecast.rename("Forecast sales").round(2).to_frame()
        table.index = table.index.strftime("%Y-%m-%d")      # dates without the 00:00:00 time part
        table.index.name = "Period start"
        st.dataframe(table)
        st.download_button("Download forecast as CSV", table.to_csv().encode("utf-8"),
                           file_name="forecast.csv", mime="text/csv")
        if result.feature_importance is not None:
            st.subheader("What drives the Random Forest")
            st.bar_chart(result.feature_importance)

    with tab_about:
        st.markdown(
            """
**What this app does:** loads your data, removes bad rows and personal columns, aggregates sales by
week or month, compares simple baselines with a Random Forest on a held-out period, and forecasts ahead.

**Limitations**
- The error band is only a rough guide (the typical error on the test period), not a statistical interval.
- With only a few years of history the model sees each season a few times, so peaks (e.g. holidays) are hard to learn.
- Holidays, promotions, prices and weather are not used.
- Model choice uses a few recent test windows; with only about 4 years of data these scores are themselves noisy.
- If a simple baseline wins, the app says so and uses it: that is a result, not a bug.
- The Kaggle Superstore dataset is a sample retail dataset, so results may not transfer to a real store.
            """)


main()
