"""Generate a small SYNTHETIC sales file (not real data, not from Superstore).

It has the same column names as Superstore so the app and tests can run without
the Kaggle file. Output: data/sample/sample_sales.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2014-01-01", "2017-12-30")
    rows = []
    for day in days:
        t = (day - days[0]).days
        rate = 2.0 * (1 + 0.25 * t / 1460) * (1 + 0.6 * (day.month >= 11) + 0.2 * (day.month in (3, 9)))
        for _ in range(rng.poisson(rate)):
            rows.append((day.strftime("%m/%d/%Y"), round(float(rng.lognormal(4.5, 1.0)), 2)))
    df = pd.DataFrame(rows, columns=["Order Date", "Sales"])
    n = len(df)
    df["Category"] = rng.choice(["Furniture", "Technology", "Office Supplies"], n)
    df["Region"] = rng.choice(["West", "East", "Central", "South"], n)
    df["Segment"] = rng.choice(["Consumer", "Corporate", "Home Office"], n)
    df["Discount"] = rng.choice([0.0, 0.1, 0.2, 0.4], n)
    df["Profit"] = (df["Sales"] * rng.normal(0.12, 0.25, n) - 80 * df["Discount"]).round(2)
    return df


if __name__ == "__main__":
    out = Path("data/sample/sample_sales.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sample().to_csv(out, index=False)
    print(f"Wrote {out}")
