"""
Step 8 - Results dashboard (Objective 12).

Builds docs/index.html: one self-contained web page (no external files or
internet needed) with the key figures, charts and tables. Publishing the
docs folder with GitHub Pages turns it into the project's working URL.
"""
import os
from datetime import date
from html import escape

import config
from retail import utils


def svg(name):
    path = os.path.join(config.CHART_DIR, name)
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as f:
        return f'<figure>{f.read()}</figure>'


def table(rows, columns, headers=None, limit=None, numeric=()):
    """rows: list of dicts; columns: keys to show."""
    headers = headers or columns
    rows = rows[:limit] if limit else rows
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = ""
    for r in rows:
        cells = ""
        for c in columns:
            v = r.get(c, "")
            cls = ' class="num"' if c in numeric else ""
            if c in numeric and isinstance(v, str) and v.isdigit():
                v = f"{int(v):,}"
            cells += f"<td{cls}>{escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def money_cols(rows, cols):
    for r in rows:
        for c in cols:
            try:
                r[c] = utils.money(float(r[c]))
            except (ValueError, KeyError):
                pass
    return rows


def card(label, value, note=""):
    return (f'<div class="card"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div><div class="note">{escape(note)}</div></div>')


CSS = """
:root{--ink:#1f2937;--muted:#6b7280;--line:#e5e7eb;--bg:#f8fafc;--accent:#2563eb}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.5}
header{background:#0f172a;color:#fff;padding:32px 24px}header h1{margin:0 0 6px;font-size:24px;max-width:1100px}
header p{margin:0;color:#cbd5e1;font-size:14px}
nav{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);padding:10px 24px;z-index:5;overflow-x:auto;white-space:nowrap}
nav a{color:var(--accent);text-decoration:none;margin-right:18px;font-size:14px;font-weight:600}
main{max-width:1120px;margin:0 auto;padding:24px}
section{background:#fff;border:1px solid var(--line);border-radius:10px;padding:22px;margin-bottom:22px}
h2{margin:0 0 4px;font-size:20px}.lead{color:var(--muted);margin:0 0 16px;font-size:14px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:22px}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px}
.card .label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.card .value{font-size:24px;font-weight:700;margin-top:2px}.card .note{font-size:12px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px}
figure{margin:0 0 12px;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#fff}
.table-wrap{overflow-x:auto;margin:8px 0 4px}table{border-collapse:collapse;width:100%;font-size:13px}
th{background:#f1f5f9;text-align:left;padding:8px;border-bottom:2px solid var(--line);white-space:nowrap}
td{padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}td.num{text-align:right;white-space:nowrap}
footer{text-align:center;color:var(--muted);font-size:13px;padding:10px 24px 40px}footer a{color:var(--accent)}
@media(max-width:560px){.grid2{grid-template-columns:1fr}}
"""


def run():
    utils.ensure_dirs()
    need = ["kpis.json", "03_segmentation_summary.json", "04_basket_summary.json", "05_clv_summary.json",
            "06_hypothesis_tests.csv", "07_segment_strategy.csv"]
    for n in need:
        utils.require(utils.out_path(n), "the earlier steps")
    k = utils.read_json(utils.out_path("kpis.json"))
    segsum = utils.read_json(utils.out_path("03_segmentation_summary.json"))
    basket = utils.read_json(utils.out_path("04_basket_summary.json"))
    clv = utils.read_json(utils.out_path("05_clv_summary.json"))
    cross = utils.read_json(utils.out_path("07_cross_sell_summary.json"))
    pred_col = f"predicted_{config.PREDICTION_MONTHS}m_spend"

    profile = money_cols(utils.read_csv(utils.out_path("03_segment_profile.csv")),
                         ["revenue", "avg_monetary", "median_monetary"])
    rules, seen_pairs = [], set()
    for r in utils.read_csv(utils.out_path("04_association_rules.csv")):
        pair = frozenset(r["antecedent_codes"].split("|") + r["consequent_codes"].split("|"))
        if pair not in seen_pairs:          # show A -> B once, not also B -> A
            seen_pairs.add(pair)
            rules.append(r)
    metrics = utils.read_csv(utils.out_path("05_model_metrics.csv"))
    top_customers = money_cols(utils.read_csv(utils.out_path("05_customer_value.csv"))[:10],
                               ["monetary", "historical_clv", pred_col])
    hyp = utils.read_csv(utils.out_path("06_hypothesis_tests.csv"))
    strategy = money_cols(utils.read_csv(utils.out_path("07_segment_strategy.csv")), [f"avg_{pred_col}"])
    recs = utils.read_csv(utils.out_path("07_customer_recommendations.csv"))[:10]
    cleaning = utils.read_csv(utils.out_path("01_cleaning_log.csv"))

    cards = "".join([
        card("Revenue", utils.money(k["revenue"]), f'{k["period_start"]} to {k["period_end"]}'),
        card("Orders", f'{k["orders"]:,}', f'Avg order {utils.money(k["avg_order_value"])}'),
        card("Customers", f'{k["customers"]:,}', f'{k["orders_per_customer"]} orders each on average'),
        card("Products", f'{k["products"]:,}', f'{k["countries"]} countries'),
        card("Segments", str(segsum["k"]), f'Silhouette {segsum["silhouette"]:.2f}'),
        card("Product rules", f'{basket["rules"]:,}', f'Lift ≥ {basket["min_lift"]}'),
        card("Spend model R²", f'{clv["r2_model"]:.2f}', f'Baseline {clv["r2_baseline"]:.2f}'),
        card("Rule-based offers", utils.pct(cross["rule_based_coverage"], 0), "of customers"),
    ])

    for r in rules:
        r["support"] = utils.pct(float(r["support"]), 2)
        r["confidence"] = utils.pct(float(r["confidence"]), 0)
        r["lift"] = f'{float(r["lift"]):.2f}'
    for m in metrics:
        for c in ("regression_model", "baseline_last_period"):
            v = float(m[c])
            m[c] = utils.money(v) if "GBP" in m["metric"] else f"{v:.3f}"

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(config.PROJECT_TITLE)}</title><style>{CSS}</style></head><body>
<header><h1>{escape(config.PROJECT_TITLE)}</h1>
<p>Results dashboard &middot; UCI Online Retail II data, {k["period_start"]} to {k["period_end"]} &middot; {escape(config.AUTHOR)}, {escape(config.INSTITUTE)}</p></header>
<nav><a href="#overview">Overview</a><a href="#sales">Sales</a><a href="#segments">Segments</a><a href="#basket">Market basket</a>
<a href="#value">Customer value</a><a href="#hypotheses">Hypotheses</a><a href="#strategy">Cross-sell strategy</a><a href="#data">Data</a></nav>
<main>
<div id="overview" class="cards">{cards}</div>

<section id="sales"><h2>1. Sales patterns</h2>
<p class="lead">Revenue peaks in {k["peak_month"]}; {escape(k["top_country"])} contributes {utils.pct(k["top_country_share"], 0)} of revenue.</p>
<div class="grid2">{svg("02_monthly_revenue.svg")}{svg("02_monthly_customers.svg")}</div>
<div class="grid2">{svg("02_top_products.svg")}{svg("02_top_countries.svg")}</div></section>

<section id="segments"><h2>2. Customer segments (RFM + K-means)</h2>
<p class="lead">{segsum["customers"]:,} customers grouped into {segsum["k"]} segments by recency, frequency and spend.</p>
<div class="grid2">{svg("03_elbow.svg")}{svg("03_silhouette.svg")}</div>
{svg("03_segment_shares.svg")}
{table(profile, ["segment", "customers", "customer_share", "revenue", "revenue_share", "avg_recency_days", "avg_frequency", "avg_monetary"],
       ["Segment", "Customers", "% customers", "Revenue", "% revenue", "Avg recency (days)", "Avg orders", "Avg spend"],
       numeric=("customers", "customer_share", "revenue", "revenue_share", "avg_recency_days", "avg_frequency", "avg_monetary"))}</section>

<section id="basket"><h2>3. Products bought together</h2>
<p class="lead">{basket["baskets"]:,} invoices analysed with the Apriori algorithm; {basket["rules"]:,} rules meet the thresholds.</p>
{svg("04_top_rules_lift.svg")}
{table(rules, ["antecedent", "consequent", "support", "confidence", "lift"],
       ["If the basket contains", "it also tends to contain", "Support", "Confidence", "Lift"], limit=15,
       numeric=("support", "confidence", "lift"))}</section>

<section id="value"><h2>4. Customer lifetime value</h2>
<p class="lead">Spend in the next {config.PREDICTION_MONTHS} months is predicted from past behaviour; tested on {clv["test_customers"]:,} held-out customers.</p>
{table(metrics, ["metric", "regression_model", "baseline_last_period"], ["Measure", "Regression model", "Baseline (last period)"],
       numeric=("regression_model", "baseline_last_period"))}
<div class="grid2">{svg("05_model_deciles.svg")}{svg("05_predicted_by_segment.svg")}</div>
<h3>Top 10 customers by predicted spend</h3>
{table(top_customers, ["customer_id", "segment", "frequency", "monetary", "historical_clv", pred_col, "value_tier"],
       ["Customer", "Segment", "Orders", "Total spend", "Historical CLV", f"Predicted {config.PREDICTION_MONTHS}-month spend", "Tier"],
       numeric=("frequency", "monetary", "historical_clv", pred_col))}</section>

<section id="hypotheses"><h2>5. Hypothesis tests (5% level)</h2>
{table(hyp, ["hypothesis", "statement", "test", "result", "p_value", "decision"],
       ["No.", "Hypothesis", "Test", "Result", "p-value", "Decision"])}</section>

<section id="strategy"><h2>6. Cross-selling strategy by segment</h2>
<p class="lead">{utils.pct(cross["rule_based_coverage"], 0)} of customers receive at least one offer backed by an association rule.</p>
{table(strategy, ["segment", "customers", "revenue_share", f"avg_{pred_col}", "strategy", "recommended_action", "best_cross_sell_rule"],
       ["Segment", "Customers", "% revenue", "Avg predicted spend", "Strategy", "Recommended action", "Best cross-sell rule"],
       numeric=("customers", "revenue_share", f"avg_{pred_col}"))}
<h3>Sample: top-priority customers and their offers</h3>
{table(recs, ["customer_id", "segment", "value_tier", "rec1_product", "rec2_product", "rec3_product"],
       ["Customer", "Segment", "Tier", "Offer 1", "Offer 2", "Offer 3"])}</section>

<section id="data"><h2>Data and method</h2>
<p class="lead">Source: <a href="{config.DATA_URL}">UCI Machine Learning Repository, Online Retail II</a> (CC BY 4.0). All analysis coded in Python using only the standard library.</p>
{table(cleaning, ["step", "rows", "share_of_rows_read"], ["Cleaning step", "Rows", "Share of rows read"], numeric=("rows", "share_of_rows_read"))}
<p class="lead">Assumptions: profit margin {config.PROFIT_MARGIN:.0%}, customer lifespan {config.CUSTOMER_LIFESPAN_YEARS} years, minimum support {basket["min_support"]:.1%}, minimum confidence {basket["min_confidence"]:.0%}.</p></section>
</main>
<footer>Code: <a href="{escape(config.GITHUB_URL)}">{escape(config.GITHUB_URL)}</a> &middot; Generated {date.today().isoformat()}</footer>
</body></html>"""
    out = os.path.join(config.DOCS_DIR, "index.html")
    utils.write_text(out, html)
    print(f"   dashboard written to {out}")


if __name__ == "__main__":
    with utils.Timer("Step 8: dashboard"):
        run()
