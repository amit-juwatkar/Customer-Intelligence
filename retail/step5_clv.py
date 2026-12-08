"""Step 5 - Historical CLV and machine-learning prediction of 6-month spend (Objectives 9 and 10).

Time-based design: behaviour up to a cut-off date (six months before the end of the
data) is used to predict each customer's actual spend in the following six months.
Three scikit-learn models are compared with a naive baseline on held-out customers.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from retail.utils import COLOURS, _style, bar_chart, load_clean, save_chart, save_csv, save_json

FEATURES = ["recency", "frequency", "total_spend", "avg_order_value", "tenure", "distinct_products",
            "orders_90d", "spend_90d", "orders_180d", "spend_180d", "avg_spend_per_6m"]
FEATURE_LABELS = {
    "recency": "Recency (days)", "frequency": "Frequency (orders)", "total_spend": "Total spend",
    "avg_order_value": "Average order value", "tenure": "Tenure (days)", "distinct_products": "Distinct products",
    "orders_90d": "Orders in last 90 days", "spend_90d": "Spend in last 90 days",
    "orders_180d": "Orders in last 180 days", "spend_180d": "Spend in last 180 days",
    "avg_spend_per_6m": "Average spend per 6 months"}


def cutoff_date(df):
    end = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    return end - pd.DateOffset(months=config.PREDICTION_MONTHS), end


def features_at(df, date):
    """The 11 behavioural features of every customer, using purchases before `date` only."""
    h = df[df["InvoiceDate"] < date]
    inv = h.groupby(["CustomerID", "Invoice"]).agg(d=("InvoiceDate", "max"), v=("Revenue", "sum")).reset_index()
    g = inv.groupby("CustomerID")
    f = pd.DataFrame({
        "recency": (date - g["d"].max()).dt.days,
        "frequency": g["Invoice"].nunique(),
        "total_spend": g["v"].sum(),
        "tenure": (date - g["d"].min()).dt.days,
    })
    f["avg_order_value"] = f["total_spend"] / f["frequency"]
    f["distinct_products"] = h.groupby("CustomerID")["StockCode"].nunique()
    for days in (90, 180):
        recent = inv[inv["d"] >= date - pd.Timedelta(days=days)].groupby("CustomerID")
        f[f"orders_{days}d"] = recent["Invoice"].nunique()
        f[f"spend_{days}d"] = recent["v"].sum()
    f = f.fillna(0)
    f["avg_spend_per_6m"] = f["total_spend"] / np.maximum(f["tenure"], config.MIN_OBSERVATION_DAYS) * 182.5
    last6 = inv[inv["d"] >= date - pd.DateOffset(months=config.PREDICTION_MONTHS)]
    f["baseline_last_6m"] = last6.groupby("CustomerID")["v"].sum()
    return f.fillna(0)


def metrics(y, p):
    return {"r2": r2_score(y, p), "mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p)))}


def make_models():
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(random_state=config.RANDOM_SEED, **config.RF_PARAMS),
        "Gradient boosting": GradientBoostingRegressor(random_state=config.RANDOM_SEED, **config.GB_PARAMS),
    }


def run():
    df = load_clean()
    cut, end = cutoff_date(df)
    print(f"   training window: up to {cut.date()}; target: spend {cut.date()} to {end.date()}")

    X_all = features_at(df, cut)
    future = df[(df["InvoiceDate"] >= cut) & (df["InvoiceDate"] < end)].groupby("CustomerID")["Revenue"].sum()
    X_all["future_spend"] = future.reindex(X_all.index).fillna(0)
    X_all.reset_index().to_csv(f"{config.OUTPUT_DIR}/05_training_features.csv", index=False)

    tr, te = train_test_split(X_all, test_size=config.TEST_SHARE, random_state=config.RANDOM_SEED)
    y_tr, y_te = tr["future_spend"], te["future_spend"]

    results, preds, fitted = [], {}, {}
    for name, model in make_models().items():
        model.fit(tr[FEATURES], y_tr)
        p = np.clip(model.predict(te[FEATURES]), 0, None)
        preds[name], fitted[name] = p, model
        results.append({"model": name, **metrics(y_te, p)})
        print(f"     {name:<18} R2={results[-1]['r2']:.3f}  MAE=£{results[-1]['mae']:,.0f}")
    base = te["baseline_last_6m"].values
    results.append({"model": "Baseline (last 6 months)", **metrics(y_te, base)})
    res = pd.DataFrame(results)
    best = res[res["model"] != "Baseline (last 6 months)"].sort_values("r2", ascending=False).iloc[0]["model"]
    res["selected"] = res["model"] == best
    save_csv(res.round(4), "05_model_metrics.csv")
    print(f"   selected model: {best}")

    # interpretation: linear coefficients (standardised) and tree feature importance
    lin = fitted["Linear regression"].named_steps["linearregression"]
    coef = pd.DataFrame({"feature": ["Intercept"] + [FEATURE_LABELS[f] for f in FEATURES],
                         "coefficient": [lin.intercept_] + list(lin.coef_)})
    save_csv(coef.round(4), "05_model_coefficients.csv")
    tree = fitted[best] if best != "Linear regression" else fitted["Gradient boosting"]
    imp = pd.DataFrame({"feature": [FEATURE_LABELS[f] for f in FEATURES], "importance": tree.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    save_csv(imp.round(4), "05_feature_importance.csv")

    # decile chart on test customers (selected model)
    t = pd.DataFrame({"pred": preds[best], "actual": y_te.values})
    t["decile"] = pd.qcut(t["pred"].rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
    dec = t.groupby("decile", observed=True)[["pred", "actual"]].mean().reset_index()
    save_csv(dec.round(2), "05_model_deciles.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(dec))
    ax.bar(x - 0.2, dec["pred"], 0.4, label="Predicted", color=COLOURS[1])
    ax.bar(x + 0.2, dec["actual"], 0.4, label="Actual", color=COLOURS[0])
    ax.set_xticks(x, dec["decile"])
    ax.legend(frameon=False)
    _style(ax, f"Predicted vs actual six-month spend by decile ({best}, test customers)", "", "£ per customer")
    save_chart(fig, "05_model_deciles")
    bar_chart(res["model"], res["r2"], "Model comparison: R² on held-out customers", "R²", "05_model_comparison")

    # final model: refit on all customers, then score everyone on their full history
    final = make_models()[best].fit(X_all[FEATURES], X_all["future_spend"])
    now = features_at(df, end)
    now["predicted_6m_spend"] = np.clip(final.predict(now[FEATURES]), 0, None).round(2)

    # historical CLV = AOV x purchases per year x lifespan x margin  (Berger and Nasr, 1998)
    years = np.maximum(now["tenure"], config.MIN_OBSERVATION_DAYS) / 365.25
    now["purchases_per_year"] = now["frequency"] / years
    now["historical_clv"] = (now["avg_order_value"] * now["purchases_per_year"] *
                             config.CUSTOMER_LIFESPAN_YEARS * config.PROFIT_MARGIN).round(2)

    rank = now["predicted_6m_spend"].rank(ascending=False, method="first") / len(now)
    now["value_tier"] = np.where(rank <= config.HIGH_TIER_SHARE, "High",
                                 np.where(rank <= config.HIGH_TIER_SHARE + config.MEDIUM_TIER_SHARE, "Medium", "Low"))
    seg = pd.read_csv(f"{config.OUTPUT_DIR}/03_customer_segments.csv", usecols=["CustomerID", "segment"])
    now = now.reset_index().merge(seg, on="CustomerID", how="left")
    cols = ["CustomerID", "segment", "frequency", "total_spend", "avg_order_value", "historical_clv",
            "predicted_6m_spend", "value_tier"]
    now = now[cols].sort_values("predicted_6m_spend", ascending=False)
    save_csv(now.round(2), "05_customer_value.csv")

    tiers = now.groupby("value_tier").agg(customers=("CustomerID", "count"), predicted=("predicted_6m_spend", "sum"))
    tiers["share_of_predicted_spend_pct"] = (tiers["predicted"] / tiers["predicted"].sum() * 100).round(2)
    by_seg = now.groupby("segment")["predicted_6m_spend"].mean().sort_values(ascending=False)
    bar_chart(by_seg.index, by_seg.values, "Average predicted six-month spend by segment (£)", "£ per customer",
              "05_predicted_by_segment")
    save_json({"cutoff_date": cut.date().isoformat(), "end_date": end.date().isoformat(),
               "train_customers": len(tr), "test_customers": len(te), "selected_model": best,
               "avg_historical_clv": round(float(now["historical_clv"].mean()), 2),
               "tiers": tiers.reset_index().to_dict(orient="records"),
               "avg_predicted_by_segment": by_seg.round(2).to_dict()}, "05_clv_summary.json")
