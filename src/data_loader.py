"""Load and validate the raw sales data (pipeline steps 1 and 2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.logger import setup_logger

logger = setup_logger(__name__)


class DataLoadError(Exception):
    """The file could not be read as a table."""


class DataValidationError(Exception):
    """The data was read but does not meet the minimum requirements."""


@dataclass
class ValidationReport:
    """Result of validate_data: errors stop the pipeline, warnings do not."""
    n_rows: int
    n_columns: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors


def load_data(source: str | Path | BinaryIO, encoding: str = "latin-1") -> pd.DataFrame:
    """Read a CSV from a path or an uploaded file object (e.g. Streamlit uploader).

    Raises:
        DataLoadError: missing file, empty file, or unparseable content.
    """
    if isinstance(source, (str, Path)):
        if not Path(source).is_file():
            raise DataLoadError(f"File not found: {source}")
    try:
        df = pd.read_csv(source, encoding=encoding)
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"Could not parse the file as CSV: {exc}") from exc
    logger.info("Loaded %d rows and %d columns", *df.shape)
    return df


def validate_data(df: pd.DataFrame,
                  required_columns: list[str],
                  date_column: str = "Order Date",
                  target_column: str = "Sales",
                  date_format: str | None = None) -> ValidationReport:
    """Check required columns, parseable dates, numeric target and basic quality.

    Does not modify `df`. Use report.is_valid or raise_if_invalid().
    """
    report = ValidationReport(n_rows=len(df), n_columns=df.shape[1])

    if df.empty:
        report.errors.append("The dataset has no rows.")
        return report

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        report.errors.append(f"Missing required columns: {missing}")
        return report

    parsed = pd.to_datetime(df[date_column], format=date_format, errors="coerce")
    bad_dates = int(parsed.isna().sum())
    if bad_dates == len(df):
        report.errors.append(f"Column '{date_column}' contains no valid dates (expected format {date_format}).")
    elif bad_dates:
        report.warnings.append(f"{bad_dates} rows have invalid dates and will be dropped.")

    numeric = pd.to_numeric(df[target_column], errors="coerce")
    if numeric.isna().all():
        report.errors.append(f"Column '{target_column}' is not numeric.")
    else:
        if int(numeric.isna().sum()):
            report.warnings.append(f"{int(numeric.isna().sum())} rows have missing/non-numeric {target_column}.")
        if int((numeric < 0).sum()):
            report.warnings.append(f"{int((numeric < 0).sum())} rows have negative {target_column}.")

    duplicates = int(df.duplicated().sum())
    if duplicates:
        report.warnings.append(f"{duplicates} duplicate rows found.")

    for msg in report.warnings:
        logger.warning(msg)
    for msg in report.errors:
        logger.error(msg)
    return report


def raise_if_invalid(report: ValidationReport) -> None:
    """Raise DataValidationError with all error messages if the report has errors."""
    if not report.is_valid:
        raise DataValidationError(" | ".join(report.errors))
