import pandas as pd
from src.cleaning import clean_data, cleaning_summary


def raw():
    return pd.DataFrame({
        "Row ID": [1, 2, 3, 4, 5],
        "Customer Name": list("abcde"),
        "Order Date": ["1/7/2016", "1/5/2016", "1/5/2016", "bad", "1/8/2016"],
        "Sales": ["30", "10", "10", "99", "-4"],
    })


def clean(df=None):
    return clean_data(df if df is not None else raw(), date_format="%m/%d/%Y",
                      drop_columns=["Row ID", "Customer Name", "Not There"])


def test_identity_columns_dropped_and_missing_ignored():
    out = clean()
    assert "Row ID" not in out and "Customer Name" not in out


def test_removes_bad_date_and_negative_sales():
    out = clean()
    # two identical (date, sales) rows collapse into one once identity columns are dropped
    assert out["Sales"].tolist() == [10.0, 30.0]
    assert out["Order Date"].is_monotonic_increasing


def test_exact_duplicates_removed():
    df = pd.DataFrame({"Order Date": ["1/5/2016"] * 2, "Sales": [10, 10]})
    assert len(clean_data(df, date_format="%m/%d/%Y")) == 1


def test_input_not_modified():
    df = raw()
    clean(df)
    assert "Row ID" in df.columns and len(df) == 5


def test_summary():
    before = raw()
    after = clean(before)
    s = cleaning_summary(before, after)
    assert s["rows_before"] == 5 and s["rows_after"] == 2
    assert s["total_sales"] == 40.0
