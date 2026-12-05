"""
Step 4 - Market basket analysis (Objectives 7 and 8).

Each invoice is treated as one basket. The Apriori algorithm finds item sets
bought together in at least MIN_SUPPORT of baskets, and association rules
are kept when confidence >= MIN_CONFIDENCE and lift >= MIN_LIFT.
"""
from collections import defaultdict

import config
from retail import charts, utils
from retail.apriori import association_rules, frequent_itemsets


def product_names():
    path = utils.out_path("product_names.csv")
    utils.require(path, "step 2 (exploratory analysis)")
    return {r["stock_code"]: r["description"] for r in utils.read_csv(path)}


def run():
    utils.ensure_dirs()
    names = product_names()
    tx = utils.load_clean()
    baskets_by_invoice = defaultdict(set)
    for t in tx:
        baskets_by_invoice[t.invoice].add(t.stock_code)
    baskets = list(baskets_by_invoice.values())
    sizes = sorted(len(b) for b in baskets)
    print(f"   {len(baskets):,} baskets; median {sizes[len(sizes) // 2]} distinct products per basket")

    frequent, n = frequent_itemsets(baskets, config.MIN_SUPPORT, config.MAX_ITEMSET_SIZE)
    rules = association_rules(frequent, n, config.MIN_CONFIDENCE, config.MIN_LIFT)
    print(f"   {len(rules):,} rules with confidence >= {config.MIN_CONFIDENCE} and lift >= {config.MIN_LIFT}")
    if not rules:
        print("   No rules found: lower MIN_SUPPORT, MIN_CONFIDENCE or MIN_LIFT in config.py")

    label = lambda codes: " + ".join(names.get(c, c) for c in codes)
    utils.write_csv(
        utils.out_path("04_association_rules.csv"),
        ["rule_id", "antecedent_codes", "antecedent", "consequent_codes", "consequent", "support",
         "confidence", "lift", "baskets_with_both", "baskets_with_antecedent", "baskets_with_consequent",
         "total_baskets"],
        [[i + 1, "|".join(r["antecedent"]), label(r["antecedent"]), "|".join(r["consequent"]),
          label(r["consequent"]), round(r["support"], 5), round(r["confidence"], 4), round(r["lift"], 3),
          r["count_both"], r["count_antecedent"], r["count_consequent"], n] for i, r in enumerate(rules)])

    # Bundles: frequent pairs and triples ranked by how often they are bought together
    bundles = sorted(((s, c) for s, c in frequent.items() if len(s) >= 2), key=lambda x: -x[1])
    utils.write_csv(utils.out_path("04_frequent_bundles.csv"),
                    ["rank", "items", "products", "baskets", "support"],
                    [[i + 1, "|".join(sorted(s)), label(sorted(s)), c, round(c / n, 5)]
                     for i, (s, c) in enumerate(bundles[:100])])

    top, shown = [], set()
    for r in rules:
        pair = frozenset(r["antecedent"] + r["consequent"])
        if len(pair) == 2 and pair not in shown:   # one direction per product pair
            shown.add(pair)
            top.append(r)
        if len(top) == 10:
            break
    if top:
        charts.save(charts.bar_chart_h(
            [f'{names.get(r["antecedent"][0], "")[:22]} → {names.get(r["consequent"][0], "")[:22]}'
             for r in top], [round(r["lift"], 2) for r in top],
            "Top 10 product pairs by lift", fmt=lambda v: f"{v:.1f}", label_width=380,
            colour=charts.COLOURS[2]), "04_top_rules_lift.svg")

    utils.write_json(utils.out_path("04_basket_summary.json"), {
        "baskets": n, "median_basket_size": sizes[len(sizes) // 2],
        "frequent_itemsets": len(frequent), "rules": len(rules),
        "min_support": config.MIN_SUPPORT, "min_confidence": config.MIN_CONFIDENCE, "min_lift": config.MIN_LIFT})

    for r in rules[:5]:
        print(f'   {label(r["antecedent"])[:45]:<45} -> {label(r["consequent"])[:35]:<35} '
              f'conf {r["confidence"]:.2f}  lift {r["lift"]:.1f}')


if __name__ == "__main__":
    with utils.Timer("Step 4: market basket analysis"):
        run()
