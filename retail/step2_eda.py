"""
Step 2 - Exploratory data analysis (Objectives 2 and 3).

Describes sales patterns by month, product and country, and saves the
headline figures (KPIs) used across the report and dashboard.
"""
from collections import Counter, defaultdict

from retail import charts, utils


def run():
    utils.ensure_dirs()
    tx = utils.load_clean()
    print(f"   {len(tx):,} clean transaction lines")

    # ------------------------------------------------------------ monthly
    month_rev = defaultdict(float)
    month_orders = defaultdict(set)
    month_customers = defaultdict(set)
    prod_rev, prod_qty, prod_orders = Counter(), Counter(), defaultdict(set)
    prod_name = {}
    name_votes = defaultdict(Counter)
    country_rev, country_customers = Counter(), defaultdict(set)
    invoices, customers = set(), set()

    for t in tx:
        m = t.date.strftime("%Y-%m")
        month_rev[m] += t.revenue
        month_orders[m].add(t.invoice)
        month_customers[m].add(t.customer_id)
        prod_rev[t.stock_code] += t.revenue
        prod_qty[t.stock_code] += t.quantity
        prod_orders[t.stock_code].add(t.invoice)
        if t.description:
            name_votes[t.stock_code][t.description] += 1
        country_rev[t.country] += t.revenue
        country_customers[t.country].add(t.customer_id)
        invoices.add(t.invoice)
        customers.add(t.customer_id)

    for code, votes in name_votes.items():
        prod_name[code] = votes.most_common(1)[0][0]

    first, last = tx[0].date, tx[-1].date
    months = sorted(month_rev)
    monthly_rows = []
    for m in months:
        orders = len(month_orders[m])
        partial = " (partial)" if m == last.strftime("%Y-%m") and last.day < 25 else ""
        monthly_rows.append([m + partial, round(month_rev[m], 2), orders,
                             len(month_customers[m]), round(month_rev[m] / orders, 2)])
    utils.write_csv(utils.out_path("02_monthly_sales.csv"),
                    ["month", "revenue", "orders", "active_customers", "avg_order_value"], monthly_rows)

    # ----------------------------------------------------------- products
    top_products = prod_rev.most_common(20)
    utils.write_csv(utils.out_path("02_top_products.csv"),
                    ["rank", "stock_code", "description", "revenue", "quantity", "orders"],
                    [[i + 1, c, prod_name.get(c, ""), round(v, 2), prod_qty[c], len(prod_orders[c])]
                     for i, (c, v) in enumerate(top_products)])
    utils.write_csv(utils.out_path("product_names.csv"), ["stock_code", "description"],
                    sorted(prod_name.items()))

    # ---------------------------------------------------------- countries
    total_rev = sum(country_rev.values())
    utils.write_csv(utils.out_path("02_countries.csv"),
                    ["rank", "country", "revenue", "revenue_share", "customers"],
                    [[i + 1, c, round(v, 2), f"{v / total_rev:.2%}", len(country_customers[c])]
                     for i, (c, v) in enumerate(country_rev.most_common())])

    # --------------------------------------------------------------- KPIs
    top_country, top_country_rev = country_rev.most_common(1)[0]
    peak_month = max(months, key=lambda m: month_rev[m])
    kpis = {
        "period_start": first.date().isoformat(),
        "period_end": last.date().isoformat(),
        "transaction_lines": len(tx),
        "revenue": round(total_rev, 2),
        "orders": len(invoices),
        "customers": len(customers),
        "products": len(prod_rev),
        "countries": len(country_rev),
        "avg_order_value": round(total_rev / len(invoices), 2),
        "orders_per_customer": round(len(invoices) / len(customers), 2),
        "top_country": top_country,
        "top_country_share": round(top_country_rev / total_rev, 4),
        "peak_month": peak_month,
        "peak_month_revenue": round(month_rev[peak_month], 2),
    }
    utils.write_json(utils.out_path("kpis.json"), kpis)

    # ------------------------------------------------------------- charts
    full_months = [r for r in monthly_rows if "(partial)" not in r[0]]
    charts.save(charts.line_chart([r[0] for r in full_months], [r[1] for r in full_months],
                                  "Monthly revenue (£)", label_every=3), "02_monthly_revenue.svg")
    charts.save(charts.line_chart([r[0] for r in full_months], [r[3] for r in full_months],
                                  "Active customers per month", label_every=3,
                                  colour=charts.COLOURS[2]), "02_monthly_customers.svg")
    top10 = top_products[:10]
    charts.save(charts.bar_chart_h([prod_name.get(c, c) for c, _ in top10], [v for _, v in top10],
                                   "Top 10 products by revenue (£)"), "02_top_products.svg")
    others = [(c, v) for c, v in country_rev.most_common() if c != top_country][:10]
    charts.save(charts.bar_chart_h([c for c, _ in others], [v for _, v in others],
                                   f"Top 10 countries by revenue, excluding {top_country} (£)",
                                   colour=charts.COLOURS[1], label_width=200), "02_top_countries.svg")

    print(f"   revenue {utils.money(total_rev)} | orders {len(invoices):,} | customers {len(customers):,} "
          f"| products {len(prod_rev):,}")
    print(f"   peak month {peak_month}; {top_country} = {top_country_rev / total_rev:.1%} of revenue")


if __name__ == "__main__":
    with utils.Timer("Step 2: exploratory analysis"):
        run()
