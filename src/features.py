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

#day-12
def add_behaviour_features(df: pd.DataFrame, rfm: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Extra predictors, computed strictly from transactions BEFORE the cutoff."""
    cutoff = pd.Timestamp(cutoff)
    hist = df[df["customer_id"].notna() & (df["invoice_date"] < cutoff)].copy()
    hist["customer_id"] = hist["customer_id"].astype(int)
    g = hist.groupby("customer_id")

    extra = pd.DataFrame({
        # Average spend per order: big-basket customers behave differently
        "avg_order_value": rfm["monetary"] / rfm["frequency"],
        # Days since first purchase: newer customers churn more
        "tenure_days": (cutoff - g["invoice_date"].min()).dt.days,
        # Product variety: a broader basket suggests a more engaged customer
        "n_unique_products": g["stock_code"].nunique(),
    })

    # Average gap between orders. One row per invoice first, so a basket with
    # many lines isn't counted as many orders.
    orders = (hist.groupby(["customer_id", "invoice"])["invoice_date"].min()
              .reset_index().sort_values(["customer_id", "invoice_date"]))
    gaps = orders.groupby("customer_id")["invoice_date"].apply(
        lambda s: s.diff().dt.days.mean())
    extra["avg_days_between_orders"] = gaps

    # Single-order customers have no gap (NaN). Fill with tenure_days: the only
    # waiting time we can observe for them is the time since that one order.
    extra["avg_days_between_orders"] = extra["avg_days_between_orders"].fillna(
        extra["tenure_days"])
    return rfm.join(extra)


def add_return_features(feats: pd.DataFrame, returns: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Number of return invoices before the cutoff (uses the file from Day 6)."""
    cutoff = pd.Timestamp(cutoff)
    r = returns[returns["customer_id"].notna() & (returns["invoice_date"] < cutoff)]
    counts = r.groupby(r["customer_id"].astype(int))["invoice"].nunique()
    out = feats.copy()
    # Customers with no returns are absent from `counts`, so reindex and fill 0
    out["n_returns"] = counts.reindex(out.index).fillna(0).astype(int)
    return out


def build_model_table(df, returns, cutoff, horizon_days: int = 30):
    """Return (X, y): leakage-safe features and the forward-looking churn label."""
    rfm = compute_rfm(df, cutoff)
    X = add_behaviour_features(df, rfm, cutoff)
    X = add_return_features(X, returns, cutoff)
    y = build_churn_label(df, X.index, cutoff, horizon_days)
    return X, y