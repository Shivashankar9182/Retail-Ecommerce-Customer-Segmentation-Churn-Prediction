import pandas as pd
import numpy as np

from src.features import log_transform_rfm

from src.features import compute_rfm


def _df():
    return pd.DataFrame({
        "customer_id": [1, 1, 2, 3, None],
        "invoice": ["A", "B", "C", "D", "E"],
        "invoice_date": pd.to_datetime(
            ["2020-01-01", "2020-01-20", "2020-01-10", "2020-02-05", "2020-01-05"]),
        "revenue": [10.0, 20.0, 5.0, 7.0, 99.0],
    })


def test_uses_only_pre_cutoff_data():
    rfm = compute_rfm(_df(), "2020-02-01")
    assert 3 not in rfm.index  # first purchase is after the cutoff


def test_values_are_correct():
    rfm = compute_rfm(_df(), "2020-02-01")
    assert rfm.loc[1, "frequency"] == 2
    assert rfm.loc[1, "monetary"] == 30.0
    assert rfm.loc[1, "recency"] == 12


def test_guest_rows_excluded():
    rfm = compute_rfm(_df(), "2020-02-01")
    assert len(rfm) == 2



def test_log_transform_reduces_skew():
    rfm = pd.DataFrame({
        "recency": [1, 5, 10, 400],
        "frequency": [1, 1, 2, 90],
        "monetary": [10.0, 20.0, 30.0, 50000.0],
    })
    out = log_transform_rfm(rfm)
    assert out["monetary"].skew() < rfm["monetary"].skew()
    assert np.isfinite(out.values).all()

#DAY-11

from src.features import build_churn_label


def test_churn_label_looks_forward_only():
    df = _df()  # the fixture from Day 7
    rfm = compute_rfm(df, "2020-02-01")           # customers 1 and 2
    # Customer 3 buys on 2020-02-05 (inside the 30-day window); 1 and 2 do not.
    y = build_churn_label(df, rfm.index, "2020-02-01", horizon_days=30)
    assert y.loc[1] == 1 and y.loc[2] == 1
    assert 3 not in y.index  # first bought after cutoff, so has no features


def test_churn_label_marks_returning_customer_as_retained():
    df = _df()
    # Move the cutoff so customer 1 (bought 01-01 and 01-20) buys again afterwards.
    rfm = compute_rfm(df, "2020-01-15")
    y = build_churn_label(df, rfm.index, "2020-01-15", horizon_days=30)
    assert y.loc[1] == 0  # bought on 2020-01-20, inside the window