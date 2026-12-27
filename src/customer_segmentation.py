"""Unsupervised segmentation of FLO customers with K-Means."""

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from common import DATA_DIR, OUTPUT_DIR, SEED

FINAL_K = 5  # the most stable solution across samples, see the printed scores


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    today = df["last_order_date"].max() + pd.Timedelta(days=2)
    return pd.DataFrame(
        {
            "orders_online": df["order_num_total_ever_online"],
            "orders_offline": df["order_num_total_ever_offline"],
            "spend_online": df["customer_value_total_ever_online"],
            "spend_offline": df["customer_value_total_ever_offline"],
            "recency": (today - df["last_order_date"]).dt.days,
            "tenure": (df["last_order_date"] - df["first_order_date"]).dt.days,
        }
    )


def scale(features: pd.DataFrame) -> np.ndarray:
    """Log first: spend and order counts have long right tails that dominate K-Means."""
    return StandardScaler().fit_transform(np.log1p(features))


def main() -> None:
    dates = ["first_order_date", "last_order_date"]
    df = pd.read_csv(DATA_DIR / "flo_data_20k.csv", parse_dates=dates)
    features = build_features(df)
    X = scale(features)
    sample = np.random.default_rng(SEED).choice(len(X), 4000, replace=False)

    fits, rows = {}, []
    for k in range(2, 9):
        fits[k] = KMeans(k, n_init=10, random_state=SEED).fit(X)
        other = KMeans(k, n_init=10, random_state=SEED + 1).fit(X[sample])
        hierarchical = AgglomerativeClustering(k).fit_predict(X[sample])
        labels = fits[k].labels_[sample]
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(X[sample], labels),
                "stability_ari": adjusted_rand_score(labels, other.labels_),
                "hierarchical_ari": adjusted_rand_score(labels, hierarchical),
            }
        )
    scores = pd.DataFrame(rows).set_index("k")
    print(scores.round(3).to_string())

    best = int(scores["silhouette"].idxmax())
    for k in sorted({best, FINAL_K}):
        profile = features.groupby(fits[k].labels_).mean()
        profile.insert(0, "share", pd.Series(fits[k].labels_).value_counts(normalize=True))
        print(f"\nk = {k}\n{profile.round(2).to_string()}")
    OUTPUT_DIR.mkdir(exist_ok=True)
    df[["master_id"]].assign(cluster=fits[FINAL_K].labels_).to_csv(OUTPUT_DIR / "clusters.csv", index=False)


if __name__ == "__main__":
    main()
