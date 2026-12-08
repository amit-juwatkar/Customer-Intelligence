"""Step 2 - Sales patterns by month, product and country (Objectives 2 and 3)."""
import pandas as pd

from retail.utils import load_clean, save_csv, save_json, line_chart, barh_chart, COLOURS


def run():
    df = load_clean()
    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    orders = df.groupby("Invoice")["Revenue"].sum()
    monthly = (df.groupby("Month")
                 .agg(revenue=("Revenue", "sum"), orders=("Invoice", "nunique"),
                      customers=("CustomerID", "nunique"))
                 .reset_index())
    monthly["avg_order_value"] = (monthly["revenue"] / monthly["orders"]).round(2)
    monthly["revenue"] = monthly["revenue"].round(2)
    save_csv(monthly, "02_monthly_sales.csv")

    products = (df.groupby(["StockCode", "Description"])
                  .agg(revenue=("Revenue", "sum"), units=("Quantity", "sum"), orders=("Invoice", "nunique"))
                  .reset_index().sort_values("revenue", ascending=False))
    products["revenue"] = products["revenue"].round(2)
    save_csv(products.head(20), "02_top_products.csv")

    countries = (df.groupby("Country")
                   .agg(revenue=("Revenue", "sum"), customers=("CustomerID", "nunique"),
                        orders=("Invoice", "nunique"))
                   .reset_index().sort_values("revenue", ascending=False))
    countries["share_of_revenue_pct"] = (countries["revenue"] / countries["revenue"].sum() * 100).round(2)
    countries["revenue"] = countries["revenue"].round(2)
    save_csv(countries, "02_countries.csv")

    total = df["Revenue"].sum()
    peak = monthly.loc[monthly["revenue"].idxmax()]
    top = countries.iloc[0]
    kpis = {
        "period_start": df["InvoiceDate"].min().date().isoformat(),
        "period_end": df["InvoiceDate"].max().date().isoformat(),
        "revenue": round(float(total), 2),
        "orders": int(df["Invoice"].nunique()),
        "customers": int(df["CustomerID"].nunique()),
        "products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
        "avg_order_value": round(float(orders.mean()), 2),
        "orders_per_customer": round(df["Invoice"].nunique() / df["CustomerID"].nunique(), 2),
        "largest_market": top["Country"],
        "largest_market_share_pct": float(top["share_of_revenue_pct"]),
        "peak_month": peak["Month"],
        "peak_month_revenue": float(peak["revenue"]),
        "top10_products_share_pct": round(float(products.head(10)["revenue"].sum() / total * 100), 2),
    }
    save_json(kpis, "kpis.json")

    months = pd.to_datetime(monthly["Month"])
    line_chart(months, monthly["revenue"], "Monthly revenue (£)", "Revenue (£)", "02_monthly_revenue")
    line_chart(months, monthly["customers"], "Active customers per month", "Customers", "02_monthly_customers")
    top10 = products.head(10)
    barh_chart(top10["Description"], top10["revenue"], "Top 10 products by revenue (£)", "Revenue (£)",
               "02_top_products")
    abroad = countries[countries["Country"] != kpis["largest_market"]].head(10)
    barh_chart(abroad["Country"], abroad["revenue"],
               f"Top 10 countries by revenue, excluding {kpis['largest_market']} (£)", "Revenue (£)",
               "02_top_countries", colour=COLOURS[1])
    print(f"   revenue £{total:,.0f}; peak month {kpis['peak_month']}")
