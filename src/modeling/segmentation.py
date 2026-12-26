"""K-Means customer segmentation (Week 2). day-9"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import log_transform_rfm


def scale_rfm(rfm: pd.DataFrame):
    """Log-transform, then standardise. Returns (scaled array, fitted scaler)."""
    scaler = StandardScaler()
    X = scaler.fit_transform(log_transform_rfm(rfm))
    return X, scaler


def evaluate_k(rfm: pd.DataFrame, k_range=range(2, 9), random_state=42) -> pd.DataFrame:
    """Inertia (for the elbow plot) and silhouette score for each k."""
    X, _ = scale_rfm(rfm)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(
                X, km.labels_, sample_size=10000, random_state=random_state),
        })
    return pd.DataFrame(rows)