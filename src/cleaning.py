"""Clean the validated data (pipeline step 3)."""
from __future__ import annotations

import pandas as pd

from src.logger import setup_logger

logger = setup_logger(__name__)


def clean_data(df: pd.DataFrame,
               date_column: str = "Order Date",
               target_column: str = "Sales",
               date_format: str | None = None,
               drop_columns: list[str] | None = None) -> pd.DataFrame:
    """Return a cleaned copy of `df`.

    Steps: drop identity columns (privacy), parse dates, coerce the target to
    numeric, remove duplicates, rows with missing date/target and rows with a
    negative target, then sort by date. The input is never modified.
    """
    out = df.copy()
    rows_before = len(out)

    to_drop = [c for c in (drop_columns or []) if c in out.columns]
    out = out.drop(columns=to_drop)

    out[date_column] = pd.to_datetime(out[date_column], format=date_format, errors="coerce")
    out[target_column] = pd.to_numeric(out[target_column], errors="coerce")

    out = out.drop_duplicates()
    out = out.dropna(subset=[date_column, target_column])
    out = out[out[target_column] >= 0]
    out = out.sort_values(date_column).reset_index(drop=True)

    logger.info("Cleaning: %d -> %d rows (removed %d); dropped columns: %s",
                rows_before, len(out), rows_before - len(out), to_drop)
    return out


def cleaning_summary(before: pd.DataFrame, after: pd.DataFrame,
                     date_column: str = "Order Date",
                     target_column: str = "Sales") -> dict:
    """Small dict used for the pipeline Summary step and the Streamlit app."""
    return {
        "rows_before": len(before),
        "rows_after": len(after),
        "rows_removed": len(before) - len(after),
        "start_date": after[date_column].min(),
        "end_date": after[date_column].max(),
        "total_sales": float(after[target_column].sum()),
    }
