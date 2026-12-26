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