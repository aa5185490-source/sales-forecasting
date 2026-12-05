"""Export processed data and results (pipeline steps 7 and 8: Export, Summary)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.logger import setup_logger
from src.pipeline import FREQ_DEFAULTS, PipelineResult

logger = setup_logger(__name__)


def summary_text(result: PipelineResult, freq: str) -> str:
    """Human-readable run summary (the Summary step); also saved as summary.txt."""
    s, f = result.summary, FREQ_DEFAULTS[freq]
    lines = [
        "=== Run summary ===",
        f"Rows loaded: {s['rows_before']:,} | after cleaning: {s['rows_after']:,} | removed: {s['rows_removed']:,}",
        f"Period: {s['start_date']:%Y-%m-%d} to {s['end_date']:%Y-%m-%d} | Total sales: {s['total_sales']:,.2f}",
        f"Series: {len(result.series)} {f['label'].lower()} periods",
        f"Best model: {result.best_model_name} (selected by {result.selection_basis})",
        f"Forecast for the next {len(result.forecast)} {f['unit']}:",
    ]
    lines += [f"  {d:%Y-%m-%d}: {v:,.0f}" for d, v in result.forecast.items()]
    return "\n".join(lines)


def export_results(result: PipelineResult, out_dir: str | Path, freq: str) -> dict[str, Path]:
    """Save cleaned data, the aggregated series, forecast, comparison tables and summary.

    Returns {file name: path}. Folders are created as needed.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "clean_sales.csv": (result.clean, False),
        f"series_{freq.lower()}.csv": (result.series.rename("sales"), True),
        "comparison_single_split.csv": (result.comparison, False),
        "forecast.csv": (result.forecast, True),
    }
    if result.backtest is not None:
        tables["backtest_summary.csv"] = (result.backtest, False)
        tables["backtest_by_fold.csv"] = (result.backtest_by_fold, False)

    paths: dict[str, Path] = {}
    for name, (table, keep_index) in tables.items():
        paths[name] = out / name
        table.to_csv(paths[name], index=keep_index)
    paths["summary.txt"] = out / "summary.txt"
    paths["summary.txt"].write_text(summary_text(result, freq), encoding="utf-8")
    logger.info("Exported %d files to %s", len(paths), out)
    return paths
