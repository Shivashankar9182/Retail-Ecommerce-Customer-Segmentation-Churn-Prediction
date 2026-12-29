#day9
import numpy as np
import pandas as pd

from src.modeling.segmentation import evaluate_k


def test_evaluate_k_returns_one_row_per_k():
    rng = np.random.default_rng(0)
    rfm = pd.DataFrame({
        "recency": rng.integers(1, 300, 200),
        "frequency": rng.integers(1, 30, 200),
        "monetary": rng.uniform(10, 5000, 200),
    })
    out = evaluate_k(rfm, k_range=range(2, 5))
    assert list(out["k"]) == [2, 3, 4]
    assert out["inertia"].is_monotonic_decreasing

#Day-10 


from src.modeling.segmentation import fit_segments, name_segments


def test_segments_are_named_and_complete():
    rng = np.random.default_rng(0)
    rfm = pd.DataFrame({
        "recency": rng.integers(1, 300, 300),
        "frequency": rng.integers(1, 30, 300),
        "monetary": rng.uniform(10, 5000, 300),
    })
    seg, _, _ = fit_segments(rfm, k=4)
    named = name_segments(seg)
    assert named["segment"].notna().all()          # every customer got a name
    assert named["segment"].nunique() == 4         # brief: at least 4 segments
    # "Champions" must buy more recently than "Lost" on average
    means = named.groupby("segment")["recency"].mean()
    assert means["Champions"] < means["Lost"]