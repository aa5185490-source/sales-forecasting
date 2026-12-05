"""Run Load -> Validate -> Clean -> Explore -> Visualize and save figures.

Usage (from the project root):
    python run_eda.py                      # uses defaults / config.yaml if present
    python run_eda.py --config config.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.cleaning import clean_data, cleaning_summary
from src.config import load_config
from src.data_loader import load_data, raise_if_invalid, validate_data
from src.eda import (plot_discount_vs_profit, plot_monthly_seasonality,
                     plot_sales_by_group, plot_sales_distribution,
                     plot_sales_over_time, sales_over_time, save_figure,
                     summary_statistics)
from src.logger import setup_logger


def main(config_path: str | None, output_dir: str) -> None:
    cfg = load_config(config_path)
    log = setup_logger("run_eda", cfg["logging"]["level"], cfg["logging"]["file"])
    d, freq = cfg["data"], cfg["forecast"]["frequency"]

    raw = load_data(d["raw_path"], d["encoding"])
    report = validate_data(raw, d["required_columns"], d["date_column"],
                           d["target_column"], d["date_format"])
    raise_if_invalid(report)
    clean = clean_data(raw, d["date_column"], d["target_column"],
                       d["date_format"], d["drop_columns"])

    log.info("Summary: %s", cleaning_summary(raw, clean, d["date_column"], d["target_column"]))
    print(summary_statistics(clean, d["target_column"]))

    series = sales_over_time(clean, d["date_column"], d["target_column"], freq)
    out = Path(output_dir)
    save_figure(plot_sales_over_time(series, freq), out / "sales_over_time.png")
    save_figure(plot_monthly_seasonality(series), out / "monthly_seasonality.png")
    save_figure(plot_sales_distribution(clean, d["target_column"]), out / "sales_distribution.png")
    for column in ("Category", "Region", "Segment"):
        if column in clean.columns:
            save_figure(plot_sales_by_group(clean, column, d["target_column"]),
                        out / f"sales_by_{column.lower()}.png")
    if {"Discount", "Profit"} <= set(clean.columns):
        save_figure(plot_discount_vs_profit(clean), out / "discount_vs_profit.png")
    log.info("Figures saved to %s", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to config.yaml (optional)")
    parser.add_argument("--output", default="reports/figures", help="Folder for figures")
    args = parser.parse_args()
    main(args.config, args.output)
