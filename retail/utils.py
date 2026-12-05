"""Shared helpers: folders, CSV/JSON input and output, loading clean data."""
import csv
import json
import os
import time
from datetime import datetime

import config


def ensure_dirs():
    for d in (config.DATA_DIR, config.OUTPUT_DIR, config.CHART_DIR, config.DOCS_DIR):
        os.makedirs(d, exist_ok=True)


def out_path(name):
    """Path of a file inside the outputs folder."""
    return os.path.join(config.OUTPUT_DIR, name)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_csv(path):
    """Read a CSV into a list of dicts (all values as text)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def require(path, step_name):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {os.path.basename(path)}. Run {step_name} first "
                         f"(or simply run: python run_all.py).")


class Transaction:
    """One cleaned line of an invoice."""
    __slots__ = ("invoice", "stock_code", "description", "quantity",
                 "date", "price", "customer_id", "country", "revenue")

    def __init__(self, row):
        self.invoice = row[0]
        self.stock_code = row[1]
        self.description = row[2]
        self.quantity = int(row[3])
        self.date = datetime.fromisoformat(row[4])
        self.price = float(row[5])
        self.customer_id = row[6]
        self.country = row[7]
        self.revenue = float(row[8])


def load_clean():
    """Load the cleaned transactions written by step 1."""
    require(config.CLEAN_CSV, "step 1 (data preparation)")
    with open(config.CLEAN_CSV, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)                     # header
        return [Transaction(r) for r in reader]


def money(x):
    return f"£{x:,.0f}"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


class Timer:
    """Prints how long a step took."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.start = time.time()
        print(f"\n=== {self.label} ===")
        return self

    def __exit__(self, *exc):
        print(f"--- done in {time.time() - self.start:.1f} s")
