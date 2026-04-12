import logging
import os
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Stock", "timestamp", "open", "high", "low", "close", "volume"]


def load_stock_data(filepath: str) -> pd.DataFrame:

    # Check file exists
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")

    logger.info(f"Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    # Column validation
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Convert timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Convert numeric columns
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop missing critical values
    before = len(df)
    df.dropna(subset=["close", "volume", "timestamp"], inplace=True)
    dropped = before - len(df)

    if dropped > 0:
        logger.warning(
            f"Dropped {dropped} rows due to missing values"
        )

    # Remove duplicates
    df.drop_duplicates(subset=["Stock", "timestamp"], inplace=True)

    # Sort
    df.sort_values(by=["Stock", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(
        f"Data loaded: {len(df):,} rows | "
        f"{df['Stock'].nunique()} stocks | "
        f"Date range: {df['timestamp'].min().date()} → {df['timestamp'].max().date()}"
    )

    return df


def get_stock_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby("Stock").agg(
        rows=("close", "count"),
        first_date=("timestamp", "min"),
        last_date=("timestamp", "max"),
        latest_close=("close", "last"),
        avg_volume=("volume", "mean")
    ).reset_index()

    return summary


def split_by_stock(df: pd.DataFrame) -> dict:
    return {ticker: group.copy() for ticker, group in df.groupby("Stock")}


if __name__ == "__main__":
    df = load_stock_data("combined_stocks.csv")

    print(df.head())

    print("\nPer-stock summary:")
    print(get_stock_summary(df).to_string(index=False))