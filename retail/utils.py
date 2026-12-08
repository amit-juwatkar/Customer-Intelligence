"""Small helpers shared by every step: folders, file output and charts."""
import json
import os

import matplotlib
matplotlib.use("Agg")                      # draw charts without a screen
import matplotlib.pyplot as plt           # noqa: E402
import pandas as pd                        # noqa: E402

import config                              # noqa: E402

COLOURS = ["#B91C1C", "#1D4ED8", "#047857", "#B45309", "#6D28D9", "#0E7490", "#BE185D", "#4B5563"]


def ensure_dirs():
    for d in (config.DATA_DIR, config.OUTPUT_DIR, config.CHART_DIR, config.DOCS_DIR):
        os.makedirs(d, exist_ok=True)


def out(name):
    return os.path.join(config.OUTPUT_DIR, name)


def save_csv(df, name, index=False):
    path = out(name)
    df.to_csv(path, index=index)
    print(f"   saved {os.path.relpath(path, config.BASE_DIR)}")
    return path


def save_json(obj, name):
    path = out(name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    print(f"   saved {os.path.relpath(path, config.BASE_DIR)}")
    return path


def load_json(name):
    with open(out(name), encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


def load_clean():
    """Read the cleaned transactions written by step 1."""
    df = pd.read_csv(config.CLEAN_CSV, dtype={"Invoice": str, "StockCode": str, "CustomerID": "Int64"},
                     parse_dates=["InvoiceDate"])
    return df


# ------------------------------------------------------------------ charts
def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)


def save_chart(fig, name):
    """Save each chart as PNG (for Word/PowerPoint) and SVG (sharp, for the web)."""
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(config.CHART_DIR, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   chart  outputs/charts/{name}.png")


def line_chart(x, y, title, ylabel, name, xlabel=""):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x, y, color=COLOURS[0], linewidth=2, marker="o", markersize=3)
    _style(ax, title, xlabel, ylabel)
    fig.autofmt_xdate()
    save_chart(fig, name)


def barh_chart(labels, values, title, xlabel, name, colour=COLOURS[0]):
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(labels) + 1.2))
    labels = [str(l)[:45] for l in labels]
    ax.barh(labels[::-1], list(values)[::-1], color=colour)
    _style(ax, title, xlabel)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    save_chart(fig, name)


def bar_chart(labels, values, title, ylabel, name, colour=COLOURS[0]):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(l) for l in labels], values, color=colour)
    _style(ax, title, "", ylabel)
    save_chart(fig, name)
