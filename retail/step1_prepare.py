"""
Step 1 - Data preparation (Objective 1).

Reads every sheet of the Online Retail II Excel file, applies the cleaning
rules below, and writes data/clean_transactions.csv. The number of rows
removed by each rule is saved to outputs/01_cleaning_log.csv for the
methodology chapter.

Cleaning rules, applied in this order:
  1. Cancelled invoices (invoice number starts with "C")
  2. Missing customer ID
  3. Quantity zero or negative
  4. Unit price zero or negative
  5. Non-product codes (postage, fees, adjustments)
  6. Exact duplicate rows
"""
import csv
import hashlib
import os
from collections import OrderedDict
from datetime import datetime

import config
from retail import utils
from retail.xlsx_reader import excel_date, iter_rows, list_sheets

EXPECTED = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
            "Price", "Customer ID", "Country"]


def _text(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _is_non_product(code):
    c = code.upper()
    return c in config.NON_PRODUCT_CODES or c.startswith("TEST") or c.startswith("GIFT_")


def run():
    utils.ensure_dirs()
    if not os.path.exists(config.RAW_XLSX):
        raise SystemExit(
            f"Data file not found: {config.RAW_XLSX}\n"
            f"Download it from {config.DATA_URL}, unzip it, and place "
            f"online_retail_II.xlsx in the data folder.")

    log = OrderedDict([
        ("Rows read", 0),
        ("Removed: cancelled invoices", 0),
        ("Removed: missing customer ID", 0),
        ("Removed: zero or negative quantity", 0),
        ("Removed: zero or negative price", 0),
        ("Removed: non-product codes", 0),
        ("Removed: duplicate rows", 0),
        ("Rows kept", 0),
    ])
    seen = set()
    kept = []

    for sheet_name, target in list_sheets(config.RAW_XLSX):
        print(f"   reading sheet '{sheet_name}' ...")
        rows = iter_rows(config.RAW_XLSX, target)
        header = [_text(h) for h in next(rows)]
        try:
            col = {name: header.index(name) for name in EXPECTED}
        except ValueError:
            raise SystemExit(f"Unexpected columns in sheet '{sheet_name}': {header}")

        for n, r in enumerate(rows, 1):
            if n % 200000 == 0:
                print(f"      {n:,} rows")
            r = r + [None] * (len(header) - len(r))
            log["Rows read"] += 1
            invoice = _text(r[col["Invoice"]])
            customer = _text(r[col["Customer ID"]])
            code = _text(r[col["StockCode"]])
            qty = r[col["Quantity"]]
            price = r[col["Price"]]
            qty = float(qty) if qty not in (None, "") else 0.0
            price = float(price) if price not in (None, "") else 0.0

            if invoice.upper().startswith("C"):
                log["Removed: cancelled invoices"] += 1
                continue
            if not customer:
                log["Removed: missing customer ID"] += 1
                continue
            if qty <= 0:
                log["Removed: zero or negative quantity"] += 1
                continue
            if price <= 0:
                log["Removed: zero or negative price"] += 1
                continue
            if _is_non_product(code):
                log["Removed: non-product codes"] += 1
                continue

            date_val = r[col["InvoiceDate"]]
            date = excel_date(date_val) if isinstance(date_val, float) else datetime.fromisoformat(str(date_val))
            record = (invoice, code.upper(), _text(r[col["Description"]]), int(qty),
                      date.replace(microsecond=0).isoformat(sep=" "), round(price, 4),
                      customer, _text(r[col["Country"]]))
            # 128-bit digest of the row: small enough to keep in memory, and stable
            # across Python runs (built-in hash() is randomised per process)
            key = hashlib.blake2b(repr(record).encode("utf-8"), digest_size=16).digest()
            if key in seen:
                log["Removed: duplicate rows"] += 1
                continue
            seen.add(key)
            kept.append(record + (round(qty * price, 2),))

    kept.sort(key=lambda rec: rec[4])
    log["Rows kept"] = len(kept)

    with open(config.CLEAN_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["invoice", "stock_code", "description", "quantity", "invoice_date",
                    "price", "customer_id", "country", "revenue"])
        w.writerows(kept)

    total = log["Rows read"]
    utils.write_csv(utils.out_path("01_cleaning_log.csv"), ["step", "rows", "share_of_rows_read"],
                    [[k, v, f"{v / total:.2%}" if total else ""] for k, v in log.items()])
    for k, v in log.items():
        print(f"   {k:<38}{v:>12,}")
    print(f"   clean data written to {config.CLEAN_CSV}")


if __name__ == "__main__":
    with utils.Timer("Step 1: data preparation"):
        run()
