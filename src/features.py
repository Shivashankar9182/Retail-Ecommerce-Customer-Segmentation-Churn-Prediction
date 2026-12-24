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