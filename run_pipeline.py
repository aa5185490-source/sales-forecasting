"""Run the full workflow from the command line:
Load -> Validate -> Clean -> Transform -> Train/compare -> Backtest -> Forecast -> Export -> Summary.

Usage (from the project root):
    python run_pipeline.py [--config config.yaml] [--freq M|W]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.data_loader import load_data
from src.export import export_results, summary_text
from src.logger import setup_logger
from src.models import save_model
from src.pipeline import run_pipeline


def main(config_path: str | None, freq: str | None) -> None:
    cfg = load_config(config_path)
    log = setup_logger("run_pipeline", cfg["logging"]["level"], cfg["logging"]["file"])
    d, f, m = cfg["data"], cfg["forecast"], cfg["model"]
    freq = freq or f["frequency"]

    raw = load_data(d["raw_path"], d["encoding"])
    result = run_pipeline(
        raw, date_column=d["date_column"], target_column=d["target_column"], date_format=d["date_format"],
        freq=freq, horizon=f["horizon"], test_periods=f["test_periods"],
        drop_columns=d["drop_columns"], n_estimators=m["n_estimators"], random_state=m["random_state"])

    print("\nSingle test window (lower is better):\n" + result.comparison.to_string(index=False))
    if result.backtest is not None:
        print("\nRolling backtest (mean over folds, lower is better):\n" + result.backtest.to_string(index=False))

    paths = export_results(result, d["processed_dir"], freq)
    save_model(result.model, Path(m["model_dir"]) / f"best_model_{freq.lower()}.joblib")
    log.info("Exported: %s", ", ".join(paths))
    print("\n" + summary_text(result, freq))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--freq", choices=["M", "W"], default=None, help="override forecast.frequency")
    args = parser.parse_args()
    main(args.config, args.freq)
