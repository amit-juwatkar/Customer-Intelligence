"""Step 8 - Interactive online dashboard (Objective 12).

Writes docs/index.html: one self-contained page with the results embedded as JSON and
charts drawn by Plotly.js in the browser. GitHub Pages serves it from the docs folder.
"""
import json
import os

import pandas as pd

import config
from retail.utils import load_clean, load_json

TEMPLATE = os.path.join(os.path.dirname(__file__), "dashboard_template.html")


def records(df):
    return json.loads(df.to_json(orient="records"))


def run():
    df = load_clean()
    o = config.OUTPUT_DIR
    seg = pd.read_csv(f"{o}/03_customer_segments.csv")
    value = pd.read_csv(f"{o}/05_customer_value.csv")
    recs = pd.read_csv(f"{o}/07_customer_recommendations.csv")

    country = df.groupby("CustomerID")["Country"].agg(lambda s: s.value_counts().index[0])
    seg_of = seg.set_index("CustomerID")["segment"]
    df["segment"] = df["CustomerID"].map(seg_of)
    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    cube = (df.groupby(["Month", "Country", "segment"])
              .agg(revenue=("Revenue", "sum"), orders=("Invoice", "nunique"), customers=("CustomerID", "nunique"))
              .reset_index().round(2))
    top_by_country = (df.groupby(["Country", "Description"])["Revenue"].sum().round(2).reset_index()
                        .sort_values("Revenue", ascending=False).groupby("Country").head(10))
    top_all = (df.groupby("Description")["Revenue"].sum().round(2).sort_values(ascending=False).head(10)
                 .reset_index().assign(Country="All"))

    cust = (seg[["CustomerID", "segment", "recency", "frequency", "monetary"]]
            .merge(value[["CustomerID", "historical_clv", "predicted_6m_spend", "value_tier"]], on="CustomerID")
            .merge(recs[["CustomerID", "priority"] + [c for c in recs.columns if c.startswith("offer_")
                                                      and not c.endswith("_code")]], on="CustomerID"))
    cust["country"] = cust["CustomerID"].map(country)

    data = {
        "meta": {"title": config.PROJECT_TITLE, "author": config.AUTHOR, "institute": config.INSTITUTE,
                 "github": config.GITHUB_URL, "dataset": config.DATA_URL},
        "kpis": load_json("kpis.json"),
        "cube": records(cube),
        "top_products": records(pd.concat([top_all, top_by_country])),
        "customers": records(cust.round(2)),
        "segment_profile": records(pd.read_csv(f"{o}/03_segment_profile.csv")),
        "segmentation": load_json("03_segmentation_summary.json"),
        "elbow": records(pd.read_csv(f"{o}/03_elbow_silhouette.csv")),
        "rules": records(pd.read_csv(f"{o}/04_association_rules.csv").head(50)),
        "bundles": records(pd.read_csv(f"{o}/04_frequent_bundles.csv").head(15)),
        "basket": load_json("04_basket_summary.json"),
        "models": records(pd.read_csv(f"{o}/05_model_metrics.csv")),
        "importance": records(pd.read_csv(f"{o}/05_feature_importance.csv")),
        "deciles": records(pd.read_csv(f"{o}/05_model_deciles.csv")),
        "clv": load_json("05_clv_summary.json"),
        "hypotheses": records(pd.read_csv(f"{o}/06_hypothesis_tests.csv")),
        "recommender_eval": records(pd.read_csv(f"{o}/07_recommender_eval.csv")),
        "recommender": load_json("07_summary.json"),
        "strategy": records(pd.read_csv(f"{o}/07_segment_strategy.csv")),
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    with open(TEMPLATE, encoding="utf-8") as f:
        html = f.read().replace("/*__DATA__*/null", payload)
    os.makedirs(config.DOCS_DIR, exist_ok=True)
    with open(os.path.join(config.DOCS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    open(os.path.join(config.DOCS_DIR, ".nojekyll"), "w").close()
    print(f"   dashboard written to docs/index.html ({len(html) / 1e6:.1f} MB)")
