"""
Step 7 - Cross-selling and upselling strategy (Objective 11).

Combines the three analyses:
  * Segments (step 3) decide the type of campaign.
  * Association rules (step 4) decide which products to offer: if a customer
    has bought every product on the left side of a rule but not the product on
    the right side, that product becomes a candidate. Candidates are ranked by
    confidence x lift.
  * Customer value (step 5) decides priority: high-value customers first.
Customers with no matching rule get the most popular products of their
segment that they have not bought yet.
"""
from collections import Counter, defaultdict

import config
from retail import utils
from retail.stats import mean

STRATEGIES = [
    ("Champions", "Reward and retain",
     "Loyalty rewards, early access to new ranges and premium bundles to raise order value (upsell)."),
    ("Loyal", "Grow the basket",
     "'Frequently bought together' bundles and volume discounts on complementary products (cross-sell)."),
    ("Potential", "Grow the basket",
     "Bundle offers on complementary products and a loyalty programme invitation."),
    ("New", "Build the habit",
     "Welcome emails featuring best-selling bundles and an incentive for the next order."),
    ("Recent", "Build the habit",
     "Recommendations based on the first purchase and a small incentive for a repeat order."),
    ("Cannot Lose", "Win back high value",
     "Personal win-back offers on products they used to buy plus related items, with a time limit."),
    ("At Risk", "Win back",
     "Reminder campaigns with related products and a limited-time discount."),
    ("Hibernating", "Low-cost reactivation",
     "Seasonal best-seller bundles by email only; limit spend if there is no response."),
    ("Lost", "Low-cost reactivation",
     "Occasional low-cost emails with best sellers; focus budget on other segments."),
]


def strategy_for(segment):
    for key, theme, action in STRATEGIES:
        if segment.startswith(key):
            return theme, action
    return "Targeted offers", "Personalised product suggestions based on past purchases."


def run():
    utils.ensure_dirs()
    paths = {"seg": utils.out_path("03_customer_segments.csv"),
             "rules": utils.out_path("04_association_rules.csv"),
             "value": utils.out_path("05_customer_value.csv"),
             "names": utils.out_path("product_names.csv")}
    for key, step in (("names", "step 2"), ("seg", "step 3"), ("rules", "step 4"), ("value", "step 5")):
        utils.require(paths[key], step)

    names = {r["stock_code"]: r["description"] for r in utils.read_csv(paths["names"])}
    segment_of = {r["customer_id"]: r["segment"] for r in utils.read_csv(paths["seg"])}
    pred_col = f"predicted_{config.PREDICTION_MONTHS}m_spend"
    value = {r["customer_id"]: r for r in utils.read_csv(paths["value"])}
    rules = [(set(r["antecedent_codes"].split("|")), r["consequent_codes"].split("|"),
              float(r["confidence"]), float(r["lift"]), r["antecedent"])
             for r in utils.read_csv(paths["rules"])]

    bought = defaultdict(set)
    for t in utils.load_clean():
        bought[t.customer_id].add(t.stock_code)

    # popularity of each product inside each segment (share of segment customers buying it)
    seg_members = defaultdict(list)
    for c, s in segment_of.items():
        seg_members[s].append(c)
    seg_popular = {}
    for s, members in seg_members.items():
        cnt = Counter(p for c in members for p in bought[c])
        seg_popular[s] = [p for p, _ in cnt.most_common(50)]

    priority = {"High": 1, "Medium": 2, "Low": 3}
    rec_rows, rule_based = [], 0
    for c in sorted(segment_of, key=lambda c: -float(value.get(c, {}).get(pred_col, 0) or 0)):
        own = bought[c]
        cands = {}
        for ante, cons, conf, lift, ante_name in rules:
            if ante <= own:
                score = conf * lift
                for item in cons:
                    if item not in own and score > cands.get(item, (0, ""))[0]:
                        cands[item] = (score, f"Bought with: {ante_name}")
        recs = sorted(cands.items(), key=lambda kv: -kv[1][0])[:config.RECOMMENDATIONS_PER_CUSTOMER]
        if recs:
            rule_based += 1
        for p in seg_popular.get(segment_of[c], []):
            if len(recs) >= config.RECOMMENDATIONS_PER_CUSTOMER:
                break
            if p not in own and p not in dict(recs):
                recs.append((p, (0.0, "Popular in this segment")))
        v = value.get(c, {})
        tier = v.get("value_tier", "Low")
        row = [c, segment_of[c], tier, priority.get(tier, 3), v.get(pred_col, "")]
        for p, (score, reason) in recs:
            row += [p, names.get(p, p), reason]
        row += [""] * (5 + 3 * config.RECOMMENDATIONS_PER_CUSTOMER - len(row))
        rec_rows.append(row)

    header = ["customer_id", "segment", "value_tier", "priority", pred_col]
    for i in range(1, config.RECOMMENDATIONS_PER_CUSTOMER + 1):
        header += [f"rec{i}_code", f"rec{i}_product", f"rec{i}_reason"]
    rec_rows.sort(key=lambda r: (r[3], -float(r[4] or 0)))
    utils.write_csv(utils.out_path("07_customer_recommendations.csv"), header, rec_rows)

    # ---------------------------------------------------- segment strategy
    total_rev = sum(float(v["monetary"]) for v in value.values())
    strat_rows = []
    for s, members in sorted(seg_members.items(), key=lambda kv: -mean(
            [float(value[c][pred_col]) for c in kv[1] if c in value])):
        vals = [value[c] for c in members if c in value]
        rev = sum(float(v["monetary"]) for v in vals)
        high = sum(1 for v in vals if v["value_tier"] == "High")
        # rule that applies to the most customers in the segment
        best_rule, best_n = None, 0
        for ante, cons, conf, lift, ante_name in rules:
            n_applicable = sum(1 for c in members if ante <= bought[c] and not set(cons) <= bought[c])
            if n_applicable > best_n:
                best_rule, best_n = (ante_name, " + ".join(names.get(x, x) for x in cons)), n_applicable
        theme, action = strategy_for(s)
        strat_rows.append([
            s, len(members), f"{rev / total_rev:.1%}" if total_rev else "",
            round(mean([float(v[pred_col]) for v in vals]), 2) if vals else 0,
            f"{high / len(members):.0%}", theme, action,
            "; ".join(names.get(p, p) for p in seg_popular[s][:3]),
            f"{best_rule[0]} → {best_rule[1]} ({best_n:,} customers)" if best_rule else "-"])
    utils.write_csv(utils.out_path("07_segment_strategy.csv"),
                    ["segment", "customers", "revenue_share", f"avg_{pred_col}", "high_value_share",
                     "strategy", "recommended_action", "top_products_in_segment", "best_cross_sell_rule"],
                    strat_rows)
    utils.write_json(utils.out_path("07_cross_sell_summary.json"), {
        "customers": len(rec_rows), "customers_with_rule_based_offer": rule_based,
        "rule_based_coverage": round(rule_based / len(rec_rows), 4) if rec_rows else 0})

    print(f"   recommendations for {len(rec_rows):,} customers; "
          f"{rule_based / max(1, len(rec_rows)):.1%} have at least one rule-based offer")
    for r in strat_rows:
        print(f"   {r[0]:<22} {r[5]}")


if __name__ == "__main__":
    with utils.Timer("Step 7: cross-sell strategy"):
        run()
