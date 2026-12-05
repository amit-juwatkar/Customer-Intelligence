"""
Step 5 - Customer lifetime value (Objectives 9 and 10).

Part A, historical CLV for every customer:
    CLV = average order value x purchases per year x expected lifespan x profit margin

Part B, predicting future spend:
    The data is split in time. Customer behaviour before the cut-off date
    (features) is used to predict each customer's spend in the following
    PREDICTION_MONTHS months (target). A linear regression is trained on 70% of
    customers and tested on the other 30%, and compared with a simple baseline
    ("next 6 months = last 6 months"). The final model then scores every
    customer using all available history.
"""
import random
from collections import defaultdict
from datetime import timedelta

import config
from retail import charts, utils
from retail.regression import LinearRegression, mae, r_squared, rmse
from retail.stats import mean, quantile

FEATURES = ["recency_days", "frequency", "monetary", "avg_order_value", "tenure_days",
            "distinct_products", "orders_last_90d", "spend_last_90d", "orders_last_180d",
            "spend_last_180d", "spend_rate_6m"]


def customer_features(tx, ref_date):
    """Behaviour of each customer using only transactions before ref_date."""
    first, last = {}, {}
    invoices, invoices90, invoices180 = defaultdict(set), defaultdict(set), defaultdict(set)
    spend, spend90, spend180 = defaultdict(float), defaultdict(float), defaultdict(float)
    products = defaultdict(set)
    window = ref_date - timedelta(days=90)
    window180 = ref_date - timedelta(days=round(config.PREDICTION_MONTHS * 30.44))
    for t in tx:
        d = t.date.date()
        if d >= ref_date:
            continue
        c = t.customer_id
        first[c] = min(first.get(c, d), d)
        last[c] = max(last.get(c, d), d)
        invoices[c].add(t.invoice)
        spend[c] += t.revenue
        products[c].add(t.stock_code)
        if d >= window:
            invoices90[c].add(t.invoice)
            spend90[c] += t.revenue
        if d >= window180:
            invoices180[c].add(t.invoice)
            spend180[c] += t.revenue
    feats = {}
    for c in spend:
        f = len(invoices[c])
        tenure = (ref_date - first[c]).days
        feats[c] = {
            "recency_days": (ref_date - last[c]).days,
            "frequency": f,
            "monetary": spend[c],
            "avg_order_value": spend[c] / f,
            "tenure_days": tenure,
            "distinct_products": len(products[c]),
            "orders_last_90d": len(invoices90[c]),
            "spend_last_90d": spend90[c],
            "orders_last_180d": len(invoices180[c]),
            "spend_last_180d": spend180[c],
            # average spend per prediction window over the customer's history
            "spend_rate_6m": spend[c] / max(30, tenure) * config.PREDICTION_MONTHS * 30.44,
        }
    return feats


def to_x(f):
    return [f[name] for name in FEATURES]


def run():
    utils.ensure_dirs()
    seg_path = utils.out_path("03_customer_segments.csv")
    utils.require(seg_path, "step 3 (segmentation)")
    segment_of = {r["customer_id"]: r["segment"] for r in utils.read_csv(seg_path)}
    tx = utils.load_clean()
    end_date = max(t.date for t in tx).date()
    snapshot = end_date + timedelta(days=1)
    horizon = timedelta(days=round(config.PREDICTION_MONTHS * 30.44))
    cutoff = snapshot - horizon
    print(f"   training cut-off {cutoff}; predicting spend {cutoff} to {end_date}")

    # ------------------------------------------------- Part B: train and test
    calib = customer_features(tx, cutoff)
    holdout = defaultdict(float)
    prev_period = defaultdict(float)
    for t in tx:
        d = t.date.date()
        if d >= cutoff:
            holdout[t.customer_id] += t.revenue
        elif d >= cutoff - horizon:
            prev_period[t.customer_id] += t.revenue

    customers = sorted(calib)
    rng = random.Random(config.RANDOM_SEED)
    rng.shuffle(customers)
    n_test = int(len(customers) * config.TEST_SHARE)
    test, train = customers[:n_test], customers[n_test:]

    model = LinearRegression().fit([to_x(calib[c]) for c in train], [holdout[c] for c in train])
    pred = [max(0.0, p) for p in model.predict([to_x(calib[c]) for c in test])]
    actual = [holdout[c] for c in test]
    base = [prev_period[c] for c in test]

    metrics = [
        ["R-squared", r_squared(actual, pred), r_squared(actual, base)],
        ["Mean absolute error (GBP)", mae(actual, pred), mae(actual, base)],
        ["Root mean squared error (GBP)", rmse(actual, pred), rmse(actual, base)],
    ]
    utils.write_csv(utils.out_path("05_model_metrics.csv"),
                    ["metric", "regression_model", "baseline_last_period"],
                    [[m, round(a, 4), round(b, 4)] for m, a, b in metrics])
    utils.write_csv(utils.out_path("05_model_coefficients.csv"),
                    ["feature (standardised)", "coefficient"],
                    [["intercept", round(model.intercept, 4)]] +
                    [[f, round(c, 4)] for f, c in zip(FEATURES, model.coef)])
    utils.write_csv(utils.out_path("05_calibration_holdout.csv"),
                    ["customer_id", "calibration_frequency", "calibration_monetary", "holdout_spend"],
                    [[c, calib[c]["frequency"], round(calib[c]["monetary"], 2), round(holdout[c], 2)]
                     for c in sorted(calib)])

    # decile check: average predicted vs actual spend, test customers ranked by prediction
    order = sorted(range(len(test)), key=lambda i: pred[i])
    deciles = []
    for d in range(10):
        idx = order[d * len(order) // 10:(d + 1) * len(order) // 10]
        deciles.append((f"D{d + 1}", mean([pred[i] for i in idx]), mean([actual[i] for i in idx])))
    charts.save(charts.grouped_columns(
        [d[0] for d in deciles],
        [("Predicted (£)", [round(d[1]) for d in deciles]), ("Actual (£)", [round(d[2]) for d in deciles])],
        f"Model check on test customers: predicted vs actual {config.PREDICTION_MONTHS}-month spend by decile"),
        "05_model_deciles.svg")

    # --------------------------------------- Part A + final scoring (all data)
    now = customer_features(tx, snapshot)
    final_pred = dict(zip(sorted(now), (max(0.0, p) for p in model.predict([to_x(now[c]) for c in sorted(now)]))))
    preds_sorted = sorted(final_pred.values())
    high_cut = quantile(preds_sorted, 0.80)
    med_cut = quantile(preds_sorted, 0.50)

    rows = []
    for c in sorted(now):
        f = now[c]
        observed_years = max(config.MIN_OBSERVATION_DAYS, f["tenure_days"]) / 365.25
        annual_freq = f["frequency"] / observed_years
        hist_clv = f["avg_order_value"] * annual_freq * config.CUSTOMER_LIFESPAN_YEARS * config.PROFIT_MARGIN
        p = final_pred[c]
        tier = "High" if p >= high_cut else "Medium" if p >= med_cut else "Low"
        rows.append([c, segment_of.get(c, ""), f["frequency"], round(f["monetary"], 2),
                     round(f["avg_order_value"], 2), round(annual_freq, 2), round(hist_clv, 2), round(p, 2), tier])
    rows.sort(key=lambda r: -r[7])
    utils.write_csv(utils.out_path("05_customer_value.csv"),
                    ["customer_id", "segment", "frequency", "monetary", "avg_order_value",
                     "purchases_per_year", "historical_clv", f"predicted_{config.PREDICTION_MONTHS}m_spend",
                     "value_tier"], rows)

    seg_pred = defaultdict(list)
    for r in rows:
        seg_pred[r[1]].append(r[7])
    seg_items = sorted(seg_pred.items(), key=lambda kv: -mean(kv[1]))
    charts.save(charts.bar_chart_h([s for s, _ in seg_items], [mean(v) for _, v in seg_items],
                                   f"Average predicted {config.PREDICTION_MONTHS}-month spend by segment (£)",
                                   label_width=200, colour=charts.COLOURS[4]), "05_predicted_by_segment.svg")

    total_pred = sum(final_pred.values())
    high_share = sum(r[7] for r in rows if r[8] == "High") / total_pred if total_pred else 0
    utils.write_json(utils.out_path("05_clv_summary.json"), {
        "cutoff_date": cutoff.isoformat(), "train_customers": len(train), "test_customers": len(test),
        "r2_model": round(metrics[0][1], 4), "r2_baseline": round(metrics[0][2], 4),
        "mae_model": round(metrics[1][1], 2), "mae_baseline": round(metrics[1][2], 2),
        "total_predicted_spend": round(total_pred, 2), "high_tier_share_of_predicted": round(high_share, 4),
        "avg_historical_clv": round(mean([r[6] for r in rows]), 2),
        "profit_margin": config.PROFIT_MARGIN, "lifespan_years": config.CUSTOMER_LIFESPAN_YEARS})

    for m, a, b in metrics:
        print(f"   {m:<32} model {a:>12,.3f}   baseline {b:>12,.3f}")
    print(f"   High-value tier (top 20%) holds {high_share:.1%} of predicted spend")


if __name__ == "__main__":
    with utils.Timer("Step 5: customer lifetime value"):
        run()
