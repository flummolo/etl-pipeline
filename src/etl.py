import argparse
import logging
from pathlib import Path
import pandas as pd

# --------------------
# Logging setup
# --------------------
LOGGER = logging.getLogger("etl")

def setup_logging(level: str = "INFO", logfile: Path | None = None):
    LOGGER.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    LOGGER.addHandler(ch)
    if logfile:
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)

# --------------------
# Core ETL functions
# --------------------
def load_csv(path: Path) -> pd.DataFrame:
    """Extract: read CSV into a DataFrame."""
    LOGGER.info(f"Reading CSV: {path}")
    df = pd.read_csv(path)
    LOGGER.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df

def to_snake_case(s: str) -> str:
    return (
        s.strip()
         .replace("-", "_")
         .replace(" ", "_")
         .replace("/", "_")
         .lower()
    )

def clean_df(
    df: pd.DataFrame,
    date_col: str = "event_date",
    required_cols: tuple[str, ...] = ("event_date", "user_id", "trip_duration"),
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Transform: light cleaning suitable for analytics."""
    before = len(df)

    # 1) Normalize column names
    df = df.rename(columns={c: to_snake_case(c) for c in df.columns})

    # 2) Strip whitespace from string columns
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype("string").str.strip()

    # 3) Parse date column to date (not datetime)
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", format="mixed").dt.date

    # 4) Ensure required columns exist and non-null
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=list(required_cols))

    # 5) Types: make user_id/trip_duration numeric if present
    if "user_id" in df.columns:
        df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("Int64")
    if "trip_duration" in df.columns:
        df["trip_duration"] = pd.to_numeric(df["trip_duration"], errors="coerce").astype("Int64")

    # 6) Drop duplicates if requested
    if drop_duplicates:
        df = df.drop_duplicates()

    after = len(df)
    LOGGER.info(f"Cleaned rows: {before} -> {after} (dropped {before - after})")
    return df

def write_parquet(df: pd.DataFrame, out_path: Path):
    """Load: write cleaned data as Parquet (columnar, compressed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info(f"Writing Parquet: {out_path}")
    df.to_parquet(out_path, engine="pyarrow", index=False)

# --------------------
# CLI
# --------------------
def parse_args():
    p = argparse.ArgumentParser(description="Tiny ETL: CSV -> cleaned Parquet")
    p.add_argument("--input", required=True, help="Path to input CSV")
    p.add_argument("--output", required=True, help="Path to output Parquet")
    p.add_argument("--date-col", default="event_date", help="Name of date column")
    p.add_argument(
        "--required-cols",
        default="event_date,user_id,trip_duration",
        help="Comma-separated required columns",
    )
    p.add_argument("--no-dedupe", action="store_true", help="Disable drop_duplicates")
    p.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    p.add_argument("--log-file", default="logs/etl.log", help="Log file path")
    return p.parse_args()

def main():
    args = parse_args()
    setup_logging(args.log_level, Path(args.log_file))

    input_path = Path(args.input)
    output_path = Path(args.output)
    required_cols = tuple([c.strip() for c in args.required_cols.split(",") if c.strip()])

    df = load_csv(input_path)
    df = clean_df(
        df,
        date_col=args.date_col,
        required_cols=required_cols,
        drop_duplicates=not args.no_dedupe,
    )
    write_parquet(df, output_path)
    LOGGER.info("ETL completed successfully.")

if __name__ == "__main__":
    main()
