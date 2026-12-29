"""K-Means customer segmentation (Week 2)."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import log_transform_rfm

# Marketing action per segment (the brief requires one for each segment)
SEGMENT_ACTIONS = {
    "Champions": "Reward them: early access, loyalty perks, referral program.",
    "Loyal": "Upsell and cross-sell; invite into a higher loyalty tier.",
    "At-Risk": "Win-back campaign: personalised discount, reminder emails.",
    "Lost": "Low-cost reactivation offer; stop spending if they don't respond.",
}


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


def fit_segments(rfm: pd.DataFrame, k: int = 4, random_state: int = 42):
    """Fit the final K-Means model and return (segmented_df, scaler, model)."""
    X, scaler = scale_rfm(rfm)  # same log + standardise steps used on Day 9
    # random_state makes the clusters reproducible; n_init=10 retries 10 starting
    # points and keeps the best, which avoids a bad random initialisation.
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    out = rfm.copy()
    out["cluster"] = km.labels_
    return out, scaler, km


def name_segments(segmented: pd.DataFrame) -> pd.DataFrame:
    """Turn arbitrary cluster ids (0, 1, 2, 3) into business names.

    K-Means numbers its clusters randomly, so cluster 0 is NOT "best". We rank
    clusters by their average RAW RFM values instead: low recency (bought
    recently), high frequency and high monetary all make a cluster better.
    """
    profile = segmented.groupby("cluster")[["recency", "frequency", "monetary"]].mean()
    score = (
        profile["recency"].rank(ascending=False)  # lower recency -> higher rank
        + profile["frequency"].rank()
        + profile["monetary"].rank()
    )
    ordered = score.sort_values(ascending=False).index.tolist()  # best cluster first

    names = ["Champions", "Loyal", "At-Risk", "Lost"]
    if len(ordered) != len(names):
        # For k != 4, fall back to generic names; rename by hand after
        # reading the profile table.
        names = [f"Segment {i + 1}" for i in range(len(ordered))]
    mapping = dict(zip(ordered, names))

    out = segmented.copy()
    out["segment"] = out["cluster"].map(mapping)
    out["recommended_action"] = out["segment"].map(SEGMENT_ACTIONS)
    return out


def save_model(scaler, km, path: str = "models/kmeans_segmentation.joblib") -> None:
    """Save the scaler and model together so new customers can be scored later."""
    joblib.dump({"scaler": scaler, "kmeans": km}, path)