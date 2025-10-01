import pandas as pd
from pathlib import Path
from src.etl import clean_df, write_parquet

def test_clean_df_basic():
    df = pd.DataFrame({
        "event_date": ["2025-01-01", "2025-01-02", "2025/01/03", None],
        "user_id": ["1001", "2002", "1001", "3003"],
        "trip_duration": ["7", "9", "3", "12"],
        "city": [" Milan ", "Madrid", " Amsterdam", "Milan"]
    })
    out = clean_df(df)
    # Row with None date should be dropped
    assert len(out) == 3
    # Strings trimmed and columns normalized
    assert "event_date" in out.columns
    assert out["city"].iloc[0] == "Milan"
    # Types coerced
    assert str(out["user_id"].dtype) in ("Int64", "Int64Dtype()")

def test_write_parquet(tmp_path):
    df = pd.DataFrame({"event_date": pd.to_datetime(["2025-01-01"]).date,
                       "user_id": pd.Series([1001], dtype="Int64"),
                       "trip_duration": pd.Series([7], dtype="Int64")})
    out = tmp_path / "out.parquet"
    write_parquet(df, out)
    assert out.exists()

