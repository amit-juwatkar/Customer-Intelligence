"""
Step 3 - Customer segmentation with RFM and K-means (Objectives 4, 5 and 6).

RFM for each customer:
  Recency   = days since the last purchase (counted from the day after the data ends)
  Frequency = number of separate invoices
  Monetary  = total spend (GBP)

The three measures are log-transformed (they are highly skewed) and
standardised, then grouped with K-means. The elbow method (SSE) and the
silhouette score are reported for k = K_MIN..K_MAX. Each final cluster is
named from its average recency, frequency and spend.
"""
import math
from collections import defaultdict
from datetime import timedelta

import config
from retail import charts, utils
from retail.kmeans import kmeans, silhouette
from retail.stats import mean, quantile, zscore_params

# Names used when several clusters fall into the same behaviour group,
# listed from the highest-value cluster to the lowest.
GROUP_NAMES = {
    "active_frequent": ["Champions", "Loyal Customers", "Potential Loyalists"],
    "active_occasional": ["New / Promising", "Recent Low-Spend"],
    "lapsed_frequent": ["Cannot Lose Them", "At Risk"],
    "lapsed_occasional": ["Hibernating", "Lost"],
}


def rfm_table(tx):
    snapshot = max(t.date for t in tx).date() + timedelta(days=1)
    last = {}
    first = {}
    invoices = defaultdict(set)
    spend = defaultdict(float)
    for t in tx:
        c = t.customer_id
        d = t.date.date()
        if c not in last or d > last[c]:
            last[c] = d
        if c not in first or d < first[c]:
            first[c] = d
        invoices[c].add(t.invoice)
        spend[c] += t.revenue
    rows = []
    for c in sorted(spend):
        rows.append({"customer_id": c, "recency": (snapshot - last[c]).days,
                     "frequency": len(invoices[c]), "monetary": round(spend[c], 2),
                     "first_purchase": first[c].isoformat(), "last_purchase": last[c].isoformat()})
    return rows, snapshot


def score_quintiles(rows, key, reverse=False):
    """Score 1-5 by quintile; reverse=True gives 5 to the smallest values (recency)."""
    values = [r[key] for r in rows]
    cuts = [quantile(values, q) for q in (0.2, 0.4, 0.6, 0.8)]
    for r in rows:
        s = 1 + sum(r[key] > c for c in cuts)
        r[key[0] + "_score"] = 6 - s if reverse else s


def name_clusters(centres_z, value_of):
    """centres_z: list of [R, F, M] centres on the standardised scale."""
    groups = defaultdict(list)
    for c, (r, f, m) in enumerate(centres_z):
        active = r < 0                     # below-average recency = bought recently
        frequent = (f + m) / 2 > 0         # above-average frequency and spend
        key = ("active_" if active else "lapsed_") + ("frequent" if frequent else "occasional")
        groups[key].append(c)
    names = {}
    for key, clusters in groups.items():
        clusters.sort(key=lambda c: -value_of[c])
        options = GROUP_NAMES[key]
        for i, c in enumerate(clusters):
            names[c] = options[i] if i < len(options) else f"{options[-1]} {i + 1}"
    return names


def run():
    utils.ensure_dirs()
    tx = utils.load_clean()
    rows, snapshot = rfm_table(tx)
    print(f"   {len(rows):,} customers; snapshot date {snapshot}")

    score_quintiles(rows, "recency", reverse=True)
    score_quintiles(rows, "frequency")
    score_quintiles(rows, "monetary")

    # log-transform and standardise
    raw = [[math.log1p(r["recency"]), math.log1p(r["frequency"]), math.log1p(r["monetary"])]
           for r in rows]
    params = [zscore_params([p[d] for p in raw]) for d in range(3)]
    points = [[(p[d] - params[d][0]) / params[d][1] for d in range(3)] for p in raw]

    # ------------------------------------------------ elbow and silhouette
    elbow = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        labels, _, sse = kmeans(points, k, restarts=max(3, config.KMEANS_RESTARTS // 2),
                                max_iter=config.KMEANS_MAX_ITER, seed=config.RANDOM_SEED)
        sil = silhouette(points, labels, config.SILHOUETTE_SAMPLE, config.RANDOM_SEED)
        elbow.append([k, round(sse, 1), round(sil, 4)])
        print(f"   k={k}: SSE={sse:,.0f}  silhouette={sil:.3f}")
    utils.write_csv(utils.out_path("03_elbow_silhouette.csv"), ["k", "sse", "silhouette"], elbow)

    # ---------------------------------------------------------- final model
    k = config.K_FINAL
    labels, centres, sse = kmeans(points, k, restarts=config.KMEANS_RESTARTS,
                                  max_iter=config.KMEANS_MAX_ITER, seed=config.RANDOM_SEED)
    value_of = {c: mean([rows[i]["monetary"] for i in range(len(rows)) if labels[i] == c]) for c in range(k)}
    names = name_clusters(centres, value_of)
    for r, lab in zip(rows, labels):
        r["cluster"] = lab
        r["segment"] = names[lab]

    utils.write_csv(
        utils.out_path("03_customer_segments.csv"),
        ["customer_id", "recency_days", "frequency", "monetary", "first_purchase", "last_purchase",
         "r_score", "f_score", "m_score", "rfm_score", "cluster", "segment"],
        [[r["customer_id"], r["recency"], r["frequency"], r["monetary"], r["first_purchase"],
          r["last_purchase"], r["r_score"], r["f_score"], r["m_score"],
          f'{r["r_score"]}{r["f_score"]}{r["m_score"]}', r["cluster"], r["segment"]] for r in rows])

    # -------------------------------------------------------------- profile
    total_c = len(rows)
    total_rev = sum(r["monetary"] for r in rows)
    profile = []
    for c in sorted(range(k), key=lambda c: -value_of[c]):
        members = [r for r in rows if r["cluster"] == c]
        rev = sum(r["monetary"] for r in members)
        profile.append({
            "segment": names[c], "customers": len(members),
            "customer_share": len(members) / total_c, "revenue": rev, "revenue_share": rev / total_rev,
            "avg_recency": mean([r["recency"] for r in members]),
            "avg_frequency": mean([r["frequency"] for r in members]),
            "avg_monetary": mean([r["monetary"] for r in members]),
            "median_monetary": quantile([r["monetary"] for r in members], 0.5),
        })
    utils.write_csv(
        utils.out_path("03_segment_profile.csv"),
        ["segment", "customers", "customer_share", "revenue", "revenue_share", "avg_recency_days",
         "avg_frequency", "avg_monetary", "median_monetary"],
        [[p["segment"], p["customers"], f'{p["customer_share"]:.2%}', round(p["revenue"], 2),
          f'{p["revenue_share"]:.2%}', round(p["avg_recency"], 1), round(p["avg_frequency"], 2),
          round(p["avg_monetary"], 2), round(p["median_monetary"], 2)] for p in profile])

    final_sil = silhouette(points, labels, config.SILHOUETTE_SAMPLE, config.RANDOM_SEED)
    utils.write_json(utils.out_path("03_segmentation_summary.json"),
                     {"k": k, "sse": round(sse, 1), "silhouette": round(final_sil, 4),
                      "snapshot_date": snapshot.isoformat(), "customers": total_c})

    # -------------------------------------------------------------- charts
    charts.save(charts.line_chart([str(e[0]) for e in elbow], [e[1] for e in elbow],
                                  "Elbow method: within-cluster error (SSE) by number of segments k"),
                "03_elbow.svg")
    charts.save(charts.line_chart([str(e[0]) for e in elbow], [e[2] for e in elbow],
                                  "Silhouette score by number of segments k (higher is better)",
                                  fmt=lambda v: f"{v:.2f}", colour=charts.COLOURS[1]),
                "03_silhouette.svg")
    charts.save(charts.grouped_columns(
        [p["segment"] for p in profile],
        [("Share of customers (%)", [round(100 * p["customer_share"], 1) for p in profile]),
         ("Share of revenue (%)", [round(100 * p["revenue_share"], 1) for p in profile])],
        "Customer share vs revenue share by segment", fmt=lambda v: f"{v:.0f}"),
        "03_segment_shares.svg")

    for p in profile:
        print(f'   {p["segment"]:<22}{p["customers"]:>6,} customers  '
              f'{p["revenue_share"]:>6.1%} of revenue  avg spend {utils.money(p["avg_monetary"])}')
    print(f"   final silhouette (k={k}): {final_sil:.3f}")


if __name__ == "__main__":
    with utils.Timer("Step 3: customer segmentation"):
        run()
