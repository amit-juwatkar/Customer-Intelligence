"""Step 3 - RFM measures and K-means customer segmentation (Objectives 4, 5 and 6)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from retail.utils import load_clean, save_csv, save_json, line_chart, COLOURS, save_chart, _style

GROUP_NAMES = {
    "active_frequent": ["Champions", "Loyal Customers"],
    "active_occasional": ["New / Promising", "Potential Loyalists"],
    "lapsed_frequent": ["Cannot Lose Them", "At Risk"],
    "lapsed_occasional": ["Hibernating", "Lost"],
}


def rfm_table(df, snapshot=None):
    """Recency (days), frequency (orders) and monetary value (£) per customer."""
    if snapshot is None:
        snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"), first_purchase=("InvoiceDate", "min"),
        frequency=("Invoice", "nunique"), monetary=("Revenue", "sum"))
    rfm["recency"] = (snapshot - rfm["last_purchase"].dt.normalize()).dt.days
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm.reset_index(), snapshot


def rfm_scores(rfm):
    """1-5 quintile scores (5 = best), as in Hughes (1994)."""
    def score(s, reverse=False):
        ranks = s.rank(method="first")
        q = pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
        return 6 - q if reverse else q
    rfm["R_score"] = score(rfm["recency"], reverse=True)
    rfm["F_score"] = score(rfm["frequency"])
    rfm["M_score"] = score(rfm["monetary"])
    rfm["RFM_score"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)
    return rfm


def name_clusters(centres_z, value_of):
    """Name each cluster by comparing its centre with the average customer (z = 0)."""
    groups = {}
    for c, (r, f, m) in enumerate(centres_z):
        active = r < 0                     # below-average recency = bought recently
        frequent = (f + m) / 2 > 0         # above-average frequency and spend
        key = ("active_" if active else "lapsed_") + ("frequent" if frequent else "occasional")
        groups.setdefault(key, []).append(c)
    names = {}
    for key, clusters in groups.items():
        clusters.sort(key=lambda c: -value_of[c])
        options = GROUP_NAMES[key]
        for i, c in enumerate(clusters):
            names[c] = options[i] if i < len(options) else f"{options[-1]} {i + 1}"
    return names


def run():
    df = load_clean()
    rfm, snapshot = rfm_table(df)
    rfm = rfm_scores(rfm)

    # log-transform then standardise: RFM values are highly skewed
    X = np.log1p(rfm[["recency", "frequency", "monetary"]].astype(float))
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)

    rows = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=config.KMEANS_RESTARTS,
                    random_state=config.RANDOM_SEED).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=min(config.SILHOUETTE_SAMPLE, len(Z)),
                               random_state=config.RANDOM_SEED)
        rows.append({"k": k, "sse": round(km.inertia_, 2), "silhouette": round(float(sil), 4)})
        print(f"     k={k}: SSE={km.inertia_:,.0f}  silhouette={sil:.3f}")
    elbow = pd.DataFrame(rows)
    save_csv(elbow, "03_elbow_silhouette.csv")
    line_chart(elbow["k"], elbow["sse"], "Elbow method: within-cluster error (SSE) by number of segments",
               "SSE", "03_elbow", xlabel="Number of segments (k)")
    line_chart(elbow["k"], elbow["silhouette"], "Silhouette score by number of segments",
               "Silhouette score", "03_silhouette", xlabel="Number of segments (k)")

    km = KMeans(n_clusters=config.K_FINAL, init="k-means++", n_init=config.KMEANS_RESTARTS,
                random_state=config.RANDOM_SEED).fit(Z)
    rfm["cluster"] = km.labels_
    value_of = rfm.groupby("cluster")["monetary"].mean().to_dict()
    names = name_clusters(km.cluster_centers_, value_of)
    rfm["segment"] = rfm["cluster"].map(names)
    save_csv(rfm[["CustomerID", "recency", "frequency", "monetary", "R_score", "F_score", "M_score",
                  "RFM_score", "cluster", "segment", "first_purchase", "last_purchase"]],
             "03_customer_segments.csv")

    total_c, total_r = len(rfm), rfm["monetary"].sum()
    prof = (rfm.groupby("segment")
              .agg(customers=("CustomerID", "count"), revenue=("monetary", "sum"),
                   avg_recency_days=("recency", "mean"), avg_orders=("frequency", "mean"),
                   avg_spend=("monetary", "mean"))
              .reset_index())
    prof["pct_customers"] = (prof["customers"] / total_c * 100).round(2)
    prof["pct_revenue"] = (prof["revenue"] / total_r * 100).round(2)
    prof = prof.sort_values("revenue", ascending=False).round(2)
    prof = prof[["segment", "customers", "pct_customers", "revenue", "pct_revenue",
                 "avg_recency_days", "avg_orders", "avg_spend"]]
    save_csv(prof, "03_segment_profile.csv")
    final_sil = float(elbow.loc[elbow["k"] == config.K_FINAL, "silhouette"].iloc[0])
    save_json({"k": config.K_FINAL, "silhouette": final_sil, "snapshot_date": snapshot.date().isoformat(),
               "segments": prof["segment"].tolist()}, "03_segmentation_summary.json")

    # chart: share of customers vs share of revenue
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(prof))
    ax.bar(x - 0.2, prof["pct_customers"], 0.4, label="% of customers", color=COLOURS[1])
    ax.bar(x + 0.2, prof["pct_revenue"], 0.4, label="% of revenue", color=COLOURS[0])
    ax.set_xticks(x, prof["segment"])
    ax.legend(frameon=False)
    _style(ax, "Customer share vs revenue share by segment", "", "%")
    save_chart(fig, "03_segment_shares")
    print("   segments: " + ", ".join(f"{s} ({n})" for s, n in zip(prof["segment"], prof["customers"])))
