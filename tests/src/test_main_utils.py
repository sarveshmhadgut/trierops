from pathlib import Path

import pandas as pd
import pytest

from src.exception import MyException
from src.utils.main_utils import (
    get_current_timestamp,
    read_csv_file,
    read_yaml_file,
    save_df_as_csv,
)


def test_get_current_timestamp_format() -> None:
    ts = get_current_timestamp()
    assert isinstance(ts, str)
    assert "_" in ts


def test_save_and_read_csv_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "nested" / "sample.csv"
    df = pd.DataFrame({"review": ["good", "bad"], "label": [1, 0]})

    save_df_as_csv(df, str(csv_path), index=False)
    loaded = read_csv_file(str(csv_path))

    assert list(loaded.columns) == ["review", "label"]
    assert len(loaded) == 2


def test_read_csv_missing_file_raises_my_exception(tmp_path: Path) -> None:
    with pytest.raises(MyException):
        read_csv_file(str(tmp_path / "missing.csv"))


def test_read_yaml_file_reads_params() -> None:
    params = read_yaml_file("config/params.yml")
    assert isinstance(params, dict)
    assert "data_ingestion" in params
