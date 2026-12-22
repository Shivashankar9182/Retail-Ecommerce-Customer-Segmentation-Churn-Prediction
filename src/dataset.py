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


#day6
def clean_transactions(df: pd.DataFrame, outlier_quantile: float = 0.999):
    """Returns (clean_df, returns_df, report).

    Dropped: exact duplicates and rows with non-positive price/quantity
    that are not cancellations. Cancellations are moved to returns_df, not lost.
    Rows without customer_id are kept and flagged. Outliers are capped.
    """
    n0 = len(df)
    report = {"rows_start": n0}
    df = df.copy()

    # 1. Exact duplicate rows (dropped)
    before = len(df)
    df = df.drop_duplicates()
    report["dropped_duplicates"] = before - len(df)

    # 2. Split cancellations out (moved, not dropped)
    is_cancel = df["invoice"].astype(str).str.startswith("C")
    returns = df[is_cancel].copy()
    df = df[~is_cancel]
    report["moved_to_returns"] = len(returns)

    # 3. Invalid non-cancellation rows (dropped)
    before = len(df)
    df = df[(df["quantity"] > 0) & (df["price"] > 0)]
    report["dropped_invalid"] = before - len(df)

    # 4. Flag guests instead of dropping
    df["is_guest"] = df["customer_id"].isna()
    report["guest_rows_kept_flagged"] = int(df["is_guest"].sum())

    # 5. Cap outliers (winsorise)
    for col in ["quantity", "price"]:
        cap = df[col].quantile(outlier_quantile)
        report[f"capped_{col}"] = int((df[col] > cap).sum())
        df[col] = df[col].clip(upper=cap)

    df["revenue"] = df["quantity"] * df["price"]
    dropped = report["dropped_duplicates"] + report["dropped_invalid"]
    report["rows_end"] = len(df)
    report["pct_dropped"] = round(100 * dropped / n0, 2)
    return df, returns, report

def build_interim() -> None:
    raw = pd.read_sql("SELECT * FROM transactions", get_engine())
    clean, returns, report = clean_transactions(raw)
    print(report)
    clean.to_csv("data/interim/transactions_clean.csv", index=False)
    returns.to_csv("data/interim/returns.csv", index=False)


if __name__ == "__main__":
    data = load_raw_csv()
    print(f"Read {len(data):,} rows")
    load_to_postgres(data)
    print("Loaded into PostgreSQL")