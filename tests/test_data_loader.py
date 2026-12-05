import io
import pandas as pd
import pytest
from src.data_loader import (DataLoadError, DataValidationError, load_data,
                             raise_if_invalid, validate_data)

REQUIRED = ["Order Date", "Sales"]


def make_df():
    return pd.DataFrame({"Order Date": ["1/5/2016", "1/6/2016", "1/7/2016"],
                         "Sales": [10.0, 20.0, 30.0]})


def test_load_from_path(tmp_path):
    p = tmp_path / "d.csv"
    make_df().to_csv(p, index=False)
    assert load_data(p).shape == (3, 2)


def test_load_from_file_object():
    buf = io.BytesIO(make_df().to_csv(index=False).encode("latin-1"))
    assert len(load_data(buf)) == 3


def test_load_missing_file_raises():
    with pytest.raises(DataLoadError):
        load_data("does_not_exist.csv")


def test_load_empty_file_raises(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("")
    with pytest.raises(DataLoadError):
        load_data(p)


def test_valid_data_passes():
    report = validate_data(make_df(), REQUIRED, date_format="%m/%d/%Y")
    assert report.is_valid and not report.warnings


def test_missing_column_is_error():
    report = validate_data(make_df().drop(columns=["Sales"]), REQUIRED)
    assert not report.is_valid
    with pytest.raises(DataValidationError):
        raise_if_invalid(report)


def test_bad_dates_all_invalid_is_error():
    df = make_df()
    df["Order Date"] = ["x", "y", "z"]
    assert not validate_data(df, REQUIRED, date_format="%m/%d/%Y").is_valid


def test_some_bad_values_are_warnings_not_errors():
    df = make_df()
    df.loc[0, "Sales"] = -5
    df = pd.concat([df, df.iloc[[1]]])          # one duplicate row
    report = validate_data(df, REQUIRED, date_format="%m/%d/%Y")
    assert report.is_valid
    assert len(report.warnings) == 2            # negative + duplicate


def test_empty_dataframe_is_error():
    assert not validate_data(pd.DataFrame(), REQUIRED).is_valid
