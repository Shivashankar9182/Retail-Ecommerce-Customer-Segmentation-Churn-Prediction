"""Feature engineering: RFM metrics (Week 2)."""
import numpy
import pandas as pd
import numpy as np


def compute_rfm(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Recency (days), Frequency (orders), Monetary (total spend) per customer.

    Uses only transactions BEFORE `cutoff`, so nothing from the future leaks in.
    Guest rows (no customer_id) are excluded because they can't be tied to a person.
    """
    cutoff = pd.Timestamp(cutoff)
    hist = df[df["customer_id"].notna() & (df["invoice_date"] < cutoff)]

    rfm = hist.groupby("customer_id").agg(
        last_purchase=("invoice_date", "max"),
        frequency=("invoice", "nunique"),
        monetary=("revenue", "sum"),
    )
    rfm["recency"] = (cutoff - rfm["last_purchase"]).dt.days
    rfm.index = rfm.index.astype(int)
    return rfm[["recency", "frequency", "monetary"]]

#Handle right-skewed distributions by applying log transformation to RFM metrics
def log_transform_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Reduce right-skew before clustering. log1p handles zeros safely."""
    out = rfm.copy()
    for col in ["recency", "frequency", "monetary"]:
        out[col] = np.log1p(out[col].clip(lower=0))
    return out

#DAY-11

def build_churn_label(df: pd.DataFrame, customers, cutoff, horizon_days: int = 30) -> pd.Series:
    """Churn target: 1 = no purchase in the `horizon_days` AFTER the cutoff.

    `customers` is the set of customers we have features for (the RFM index),
    i.e. customers who bought at least once BEFORE the cutoff. Only they can
    "churn", because a customer we never saw can't be retained or lost.
    """
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)

    # Purchases inside the outcome window only (cutoff <= date < end).
    window = df[
        df["customer_id"].notna()
        & (df["invoice_date"] >= cutoff)
        & (df["invoice_date"] < end)
    ]
    active = set(window["customer_id"].astype(int).unique())

    # Active in the window -> 0 (retained); absent -> 1 (churned).
    labels = [0 if c in active else 1 for c in customers]
    return pd.Series(labels, index=customers, name="churn")