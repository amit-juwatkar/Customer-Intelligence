"""Step 4 - Market basket analysis with the Apriori algorithm (Objectives 7 and 8)."""
from collections import Counter
from itertools import combinations

import pandas as pd

import config
from retail.utils import load_clean, save_csv, save_json, barh_chart

try:                                     # preferred: the mlxtend library
    from mlxtend.frequent_patterns import apriori as mlx_apriori
    from mlxtend.frequent_patterns import association_rules as mlx_rules
    HAVE_MLXTEND = True
except ImportError:                      # fallback: same algorithm, written out below
    HAVE_MLXTEND = False


def basket_matrix(df):
    """One row per invoice, one True/False column per product that can be frequent."""
    pairs = df[["Invoice", "StockCode"]].drop_duplicates()
    n = pairs["Invoice"].nunique()
    item_counts = pairs["StockCode"].value_counts()
    keep = item_counts[item_counts >= config.MIN_SUPPORT * n].index   # Apriori pruning, level 1
    pairs = pairs[pairs["StockCode"].isin(keep)]
    onehot = pd.crosstab(pairs["Invoice"], pairs["StockCode"]).astype(bool)
    return onehot, n


def frequent_itemsets_fallback(onehot, n, min_support, max_size):
    baskets = [frozenset(onehot.columns[row]) for row in onehot.values]
    min_count = min_support * n
    counts = Counter(i for b in baskets for i in b)
    frequent = {frozenset([i]): c for i, c in counts.items() if c >= min_count}
    level = [s for s in frequent]
    size = 1
    while level and size < max_size:
        size += 1
        items = sorted({i for s in level for i in s})
        prev = set(level)
        cand_counts = Counter()
        for b in baskets:
            bi = sorted(i for i in b if i in items)
            for c in combinations(bi, size):
                fs = frozenset(c)
                if all(frozenset(sub) in prev for sub in combinations(c, size - 1)):
                    cand_counts[fs] += 1
        level = [s for s, c in cand_counts.items() if c >= min_count]
        frequent.update({s: cand_counts[s] for s in level})
    return pd.DataFrame({"support": [c / n for c in frequent.values()], "itemsets": list(frequent.keys())})


def rules_fallback(itemsets, min_conf):
    sup = dict(zip(itemsets["itemsets"], itemsets["support"]))
    rows = []
    for s, s_sup in sup.items():
        if len(s) < 2:
            continue
        for k in range(1, len(s)):
            for ante in combinations(sorted(s), k):
                a = frozenset(ante)
                c = s - a
                conf = s_sup / sup[a]
                if conf >= min_conf:
                    rows.append({"antecedents": a, "consequents": c, "antecedent support": sup[a],
                                 "consequent support": sup[c], "support": s_sup, "confidence": conf,
                                 "lift": conf / sup[c]})
    return pd.DataFrame(rows)


def mine_rules(df, names=None):
    """Frequent item sets and association rules (support, confidence, lift) for a set of transactions."""
    if names is None:
        names = df.drop_duplicates("StockCode").set_index("StockCode")["Description"].to_dict()
    onehot, n = basket_matrix(df)
    if onehot.shape[1] == 0:
        return pd.DataFrame(columns=["support", "itemsets"]), pd.DataFrame(), n, onehot
    itemsets = rules = None
    if HAVE_MLXTEND:
        try:
            # mlxtend computes support over the rows given; rescale to all invoices
            itemsets = mlx_apriori(onehot, min_support=config.MIN_SUPPORT * n / len(onehot),
                                   use_colnames=True, max_len=config.MAX_ITEMSET_SIZE)
            itemsets["support"] = itemsets["support"] * len(onehot) / n
            try:
                rules = mlx_rules(itemsets, metric="confidence", min_threshold=config.MIN_CONFIDENCE,
                                  num_itemsets=n)
            except TypeError:            # older mlxtend versions have no num_itemsets argument
                rules = mlx_rules(itemsets, metric="confidence", min_threshold=config.MIN_CONFIDENCE)
        except Exception as e:           # any version problem: use the built-in Apriori instead
            print(f"   mlxtend failed ({e}); using the built-in Apriori")
            itemsets = rules = None
    if rules is None:
        itemsets = frequent_itemsets_fallback(onehot, n, config.MIN_SUPPORT, config.MAX_ITEMSET_SIZE)
        rules = rules_fallback(itemsets, config.MIN_CONFIDENCE)
    if len(rules) == 0:
        return itemsets, pd.DataFrame(), n, onehot
    rules = rules[rules["lift"] >= config.MIN_LIFT].copy()
    rules["count_both"] = (rules["support"] * n).round().astype(int)
    rules["count_antecedent"] = (rules["antecedent support"] * n).round().astype(int)
    rules["count_consequent"] = (rules["consequent support"] * n).round().astype(int)
    rules["antecedent"] = rules["antecedents"].apply(lambda s: " + ".join(sorted(s)))
    rules["consequent"] = rules["consequents"].apply(lambda s: " + ".join(sorted(s)))
    rules["antecedent_name"] = rules["antecedents"].apply(lambda s: " + ".join(names.get(i, i) for i in sorted(s)))
    rules["consequent_name"] = rules["consequents"].apply(lambda s: " + ".join(names.get(i, i) for i in sorted(s)))
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    return itemsets, rules, n, onehot


def run():
    df = load_clean()
    names = df.drop_duplicates("StockCode").set_index("StockCode")["Description"].to_dict()
    sizes = df.groupby("Invoice")["StockCode"].nunique()
    itemsets, rules, n, onehot = mine_rules(df, names)
    print(f"   {n:,} baskets; {onehot.shape[1]} products reach {config.MIN_SUPPORT:.0%} support"
          f" ({'mlxtend' if HAVE_MLXTEND else 'built-in Apriori'})")
    cols = ["antecedent", "antecedent_name", "consequent", "consequent_name", "support", "confidence", "lift",
            "count_both", "count_antecedent", "count_consequent"]
    save_csv(rules[cols].round(4) if len(rules) else pd.DataFrame(columns=cols), "04_association_rules.csv")

    bundles = itemsets[itemsets["itemsets"].apply(len) >= 2].sort_values("support", ascending=False).head(100)
    bundles = pd.DataFrame({
        "products": bundles["itemsets"].apply(lambda s: " + ".join(names.get(i, i) for i in sorted(s))),
        "stock_codes": bundles["itemsets"].apply(lambda s: " + ".join(sorted(s))),
        "size": bundles["itemsets"].apply(len),
        "baskets": (bundles["support"] * n).round().astype(int),
        "support": bundles["support"].round(4)})
    save_csv(bundles, "04_frequent_bundles.csv")

    summary = {"baskets": n, "median_products_per_basket": float(sizes.median()),
               "min_support": config.MIN_SUPPORT, "min_confidence": config.MIN_CONFIDENCE,
               "min_lift": config.MIN_LIFT, "frequent_itemsets": int(len(itemsets)),
               "rules": int(len(rules)), "max_lift": round(float(rules["lift"].max()), 2) if len(rules) else None,
               "engine": "mlxtend" if HAVE_MLXTEND else "built-in Apriori"}
    save_json(summary, "04_basket_summary.json")

    # chart: top 10 product pairs by lift (one direction per pair)
    pairs = pd.DataFrame()
    if len(rules):
        pairs = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)].copy()
        pairs["pair"] = pairs.apply(lambda r: tuple(sorted([r["antecedent"], r["consequent"]])), axis=1)
        pairs = pairs.drop_duplicates("pair").head(10)
    if len(pairs):
        barh_chart(pairs["antecedent_name"].str[:22] + " → " + pairs["consequent_name"].str[:22], pairs["lift"],
                   "Top 10 product pairs by lift", "Lift", "04_top_rules_lift")
    print(f"   {len(itemsets):,} frequent item sets; {len(rules):,} rules (lift >= {config.MIN_LIFT})")
