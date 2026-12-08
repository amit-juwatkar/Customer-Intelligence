"""Step 1 - Read the raw Excel file, clean it and log every rule (Objective 1)."""
import os

import pandas as pd

import config
from retail.utils import save_csv


COLUMN_NAMES = {"Customer ID": "CustomerID"}


def read_raw():
    """Read both yearly sheets of online_retail_II.xlsx into one table."""
    if not os.path.exists(config.RAW_XLSX):
        raise FileNotFoundError(
            f"Dataset not found: {config.RAW_XLSX}\n"
            f"Download it from {config.DATA_URL} and place online_retail_II.xlsx in the data folder.")
    print("   reading Excel file (both sheets; this takes a few minutes the first time) ...")
    sheets = pd.read_excel(config.RAW_XLSX, sheet_name=None,
                           dtype={"Invoice": str, "StockCode": str, "Description": str})
    df = pd.concat(sheets.values(), ignore_index=True).rename(columns=COLUMN_NAMES)
    return df


def clean(df):
    """Apply the six cleaning rules in order and record rows removed by each."""
    log = [("Rows read", len(df))]

    def drop(mask, label):
        nonlocal df
        removed = int(mask.sum())
        df = df[~mask]
        log.append((f"Removed: {label}", removed))

    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    drop(df["Invoice"].str.upper().str.startswith("C"), "cancelled invoices")
    drop(df["CustomerID"].isna(), "missing customer ID")
    drop(df["Quantity"] <= 0, "zero or negative quantity")
    drop(df["Price"] <= 0, "zero or negative price")
    non_product = df["StockCode"].isin(config.NON_PRODUCT_CODES) | df["StockCode"].str.startswith("TEST")
    drop(non_product, "non-product codes")
    drop(df.duplicated(), "duplicate rows")

    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["Description"] = df["Description"].fillna("").str.strip().str.upper()
    # one name per product: the most common description of each stock code
    names = (df.groupby("StockCode")["Description"]
               .agg(lambda s: s.value_counts().index[0] if len(s) else ""))
    df["Description"] = df["StockCode"].map(names)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Revenue"] = (df["Quantity"] * df["Price"]).round(2)
    log.append(("Rows kept for analysis", len(df)))
    return df, log


def run():
    df = read_raw()
    df, log = clean(df)
    total = log[0][1]
    log_df = pd.DataFrame(log, columns=["step", "rows"])
    log_df["share_of_rows_read"] = (log_df["rows"] / total * 100).round(2)
    save_csv(log_df, "01_cleaning_log.csv")
    df.to_csv(config.CLEAN_CSV, index=False, compression="gzip")
    print(f"   clean data: {len(df):,} rows, {df['CustomerID'].nunique():,} customers")
    for step, rows in log:
        print(f"     {step:<32} {rows:>10,}")
