"""Data ingestion: raw CSV -> PostgreSQL."""

from pathlib import Path
from sqlalchemy import text


# def run_query(sql_path: str, params: dict) -> pd.DataFrame:
#     """Run a .sql file with bound parameters and return a DataFrame."""
#     query = Path(sql_path).read_text()
#     return pd.read_sql(text(query), get_engine(), params=params)

import pandas as pd

from src.db import get_engine

RAW_PATH = "data/raw/online_retail_II.csv"  

COLUMN_MAP = {
    "Invoice": "invoice",
    "InvoiceNo": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "UnitPrice": "price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Country": "country",
}


def load_raw_csv(path: str = RAW_PATH) -> pd.DataFrame:
    """Read the raw file and standardise column names. Never edits the file."""
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df = df.rename(columns={c: COLUMN_MAP[c] for c in df.columns if c in COLUMN_MAP})
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    return df


def load_to_postgres(df: pd.DataFrame, table: str = "transactions") -> None:
    """Append rows into the table created by sql/schema.sql."""
    df.to_sql(table, get_engine(), if_exists="append", index=False, chunksize=5000)

def run_query(sql_path: str, params: dict) -> pd.DataFrame:
    """Run a .sql file with bound parameters and return a DataFrame."""
    query = Path(sql_path).read_text()
    return pd.read_sql(text(query), get_engine(), params=params)


if __name__ == "__main__":
    data = load_raw_csv()
    print(f"Read {len(data):,} rows")
    load_to_postgres(data)
    print("Loaded into PostgreSQL")