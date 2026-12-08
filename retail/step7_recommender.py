"""Step 7 - AI-based cross-selling and upselling engine (Objective 11).

The engine blends two signals for every customer and product:
  * item-based collaborative filtering (Sarwar et al., 2001; Linden et al., 2003):
    products whose buyers overlap with the buyers of what the customer already bought;
  * association rules from Step 4 (confidence x lift).
Upselling suggests a higher-priced product from the customer's favourite product group.

The blend weight is chosen on a validation window (the six months before the cut-off).
The engine is then tested on data never used for tuning: it is trained on purchases before
the cut-off date and scored on what customers actually bought in the following six months
(hit rate@3), against a popularity baseline, rules alone and collaborative filtering alone.
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

import config
from retail.step4_basket import mine_rules
from retail.step5_clv import cutoff_date
from retail.utils import COLOURS, _style, load_clean, save_chart, save_csv, save_json

K = config.RECOMMENDATIONS_PER_CUSTOMER

STRATEGIES = [   # (segment name starts with, strategy theme, recommended action)
    ("Champions", "Retain and grow",
     "Loyalty rewards, early access to new ranges, premium bundles and upsell to higher-value items."),
    ("Loyal", "Retain and grow",
     "Personalised 'frequently bought together' offers and volume discounts."),
    ("New", "Build the buying habit",
     "Welcome bundles built on the first purchase and an incentive for the second order."),
    ("Potential", "Build the buying habit",
     "Recommendations based on recent purchases and bundle discounts."),
    ("Cannot Lose", "Win back",
     "Personal win-back offers on past and related products; contact the largest accounts directly."),
    ("At Risk", "Win back",
     "Time-limited offers on past and related products."),
    ("Hibernating", "Low-cost reactivation",
     "Seasonal best-seller emails only; stop costly campaigns if there is no response."),
    ("Lost", "Low-cost reactivation",
     "Occasional seasonal emails only."),
]


def strategy_for(segment):
    for key, theme, action in STRATEGIES:
        if str(segment).startswith(key):
            return theme, action
    return "Targeted offers", "Personalised product suggestions based on past purchases."


def product_group(description):
    for kw in config.PRODUCT_GROUPS:
        if re.search(r"\b" + re.escape(kw) + r"S?\b", description):
            return kw
    return "OTHER"


class HybridRecommender:
    """Item-based collaborative filtering + association rules, fitted on one set of transactions."""

    def __init__(self, df, rules):
        self.customers = np.sort(df["CustomerID"].unique())
        self.items = np.sort(df["StockCode"].unique())
        self.c_index = {c: i for i, c in enumerate(self.customers)}
        self.i_index = {s: i for i, s in enumerate(self.items)}
        ci = df["CustomerID"].map(self.c_index).values
        ii = df["StockCode"].map(self.i_index).values
        M = sparse.csr_matrix((np.ones(len(ci), dtype=np.float32), (ci, ii)),
                              shape=(len(self.customers), len(self.items)))
        M.data[:] = 1.0                                   # bought / not bought
        self.M = M
        # item-item cosine similarity, keeping the top neighbours of each item
        cols = normalize(M.T.tocsr(), axis=1)
        S = (cols @ cols.T).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        self.S = self._top_k(S, config.CF_NEIGHBOURS)
        self.popularity = np.asarray(M.sum(axis=0)).ravel()
        # single-item consequent rules -> list of (antecedent indices, consequent index, score, name)
        self.rules = []
        if len(rules):
            r = rules[rules["consequents"].apply(len) == 1]
            top = (r["confidence"] * r["lift"]).max()
            for a, c, conf, lift, name in zip(r["antecedents"], r["consequents"], r["confidence"], r["lift"],
                                              r["antecedent_name"]):
                if all(x in self.i_index for x in a) and next(iter(c)) in self.i_index:
                    self.rules.append(([self.i_index[x] for x in a], self.i_index[next(iter(c))],
                                       conf * lift / top, name))
        # rule score of every (customer, product) pair, computed once: best rule whose "if" products
        # the customer has bought and whose "then" product they have not
        best, self.reason = {}, {}
        owned_sets = [set(self.M[i].indices) for i in range(self.M.shape[0])]
        for ante, cons, score, name in self.rules:
            for i, s in enumerate(owned_sets):
                if cons not in s and all(a in s for a in ante) and score > best.get((i, cons), 0):
                    best[(i, cons)] = score
                    self.reason[(i, cons)] = name
        keys = list(best)
        self.R = sparse.csr_matrix(([best[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])),
                                   shape=self.M.shape, dtype=np.float32)

    @staticmethod
    def _top_k(S, k):
        rows, cols, vals = [], [], []
        for i in range(S.shape[0]):
            start, end = S.indptr[i], S.indptr[i + 1]
            if end == start:
                continue
            d, idx = S.data[start:end], S.indices[start:end]
            keep = np.argsort(-d)[:k]
            rows += [i] * len(keep)
            cols += list(idx[keep])
            vals += list(d[keep])
        return sparse.csr_matrix((vals, (rows, cols)), shape=S.shape, dtype=np.float32)

    def scores(self, customer_ids, method="hybrid", w_cf=config.HYBRID_WEIGHT_CF):
        """Score matrix (customers x items); items already bought get -inf."""
        rows = np.array([self.c_index[c] for c in customer_ids])
        owned = self.M[rows]
        n = len(rows)
        cf = np.zeros((n, len(self.items)), dtype=np.float32)
        rl = np.zeros_like(cf)
        reason = {}
        if method in ("cf", "hybrid"):
            cf = (owned @ self.S).toarray()
            mx = cf.max(axis=1, keepdims=True)
            cf = np.divide(cf, mx, out=np.zeros_like(cf), where=mx > 0)
        if method in ("rules", "hybrid"):
            rl = self.R[rows].toarray()
            pos = {r: i for i, r in enumerate(rows)}
            reason = {(pos[r], j): name for (r, j), name in self.reason.items() if r in pos}
        if method == "cf":
            sc = cf
        elif method == "rules":
            sc = rl
        elif method == "popularity":
            sc = np.tile(self.popularity / self.popularity.max(), (n, 1)).astype(np.float32)
        else:
            sc = w_cf * cf + (1 - w_cf) * rl
        # tie-break / fill with a little popularity so every customer gets K offers
        sc = sc + 1e-4 * (self.popularity / self.popularity.max())
        sc[owned.nonzero()] = -np.inf
        return sc, rl, reason

    def top_k(self, customer_ids, method="hybrid", w_cf=config.HYBRID_WEIGHT_CF, k=K, batch=1000):
        out = {}
        for start in range(0, len(customer_ids), batch):
            ids = customer_ids[start:start + batch]
            sc, _, _ = self.scores(ids, method, w_cf)
            best = np.argsort(-sc, axis=1)[:, :k]
            for c, b in zip(ids, best):
                out[c] = [self.items[j] for j in b]
        return out


def hit_rate(rec, train, test, method, w_cf=config.HYBRID_WEIGHT_CF):
    """Share of customers who bought at least one of their 3 recommended (new) products."""
    owned = train.groupby("CustomerID")["StockCode"].apply(set)
    new_buys = test.groupby("CustomerID")["StockCode"].apply(set)
    eligible = [c for c in new_buys.index if c in owned.index and len(new_buys[c] - owned[c]) > 0]
    if not eligible:
        return 0.0, 0.0, 0
    recs = rec.top_k(eligible, method, w_cf)
    hits = [len(set(recs[c]) & (new_buys[c] - owned[c])) for c in eligible]
    return float(np.mean([h > 0 for h in hits])), float(np.mean(hits) / K), len(eligible)


def evaluate(df):
    """1) choose the hybrid weight on a validation window; 2) test every method on the last six months.

    Validation: train before (cut-off - 6 months), score the six months up to the cut-off.
    Test:       train before the cut-off, score the six months after it (never used for tuning).
    """
    cut, end = cutoff_date(df)
    months = pd.DateOffset(months=config.PREDICTION_MONTHS)
    v_train, v_test = df[df["InvoiceDate"] < cut - months], df[(df["InvoiceDate"] >= cut - months) & (df["InvoiceDate"] < cut)]
    rec_v = HybridRecommender(v_train, mine_rules(v_train)[1])
    tuning = []
    for w in config.HYBRID_WEIGHT_GRID:
        hr, _, n = hit_rate(rec_v, v_train, v_test, "hybrid", w)
        tuning.append({"weight_cf": w, "weight_rules": round(1 - w, 2), "validation_hit_rate_at_3": hr, "customers": n})
        print(f"     validation: CF weight {w:.1f} -> hit rate@3 = {hr:.1%}")
    tuning = pd.DataFrame(tuning)
    w_best = float(tuning.sort_values(["validation_hit_rate_at_3", "weight_cf"], ascending=[False, True])
                   .iloc[0]["weight_cf"])

    train, test = df[df["InvoiceDate"] < cut], df[(df["InvoiceDate"] >= cut) & (df["InvoiceDate"] < end)]
    rules_tr = mine_rules(train)[1]
    rec = HybridRecommender(train, rules_tr)
    rows = []
    for label, method in [("Popularity baseline", "popularity"), ("Association rules only", "rules"),
                          ("Collaborative filtering only", "cf"), ("Hybrid AI engine (CF + rules)", "hybrid")]:
        hr, prec, n = hit_rate(rec, train, test, method, w_best)
        rows.append({"method": label, "customers_tested": n, "hit_rate_at_3": hr, "precision_at_3": prec})
        print(f"     test: {label:<32} hit rate@3 = {hr:.1%}")
    return pd.DataFrame(rows), tuning, w_best, len(rules_tr)


def run():
    df = load_clean()
    names = df.drop_duplicates("StockCode").set_index("StockCode")["Description"].to_dict()

    print("   testing the engine on held-out months ...")
    ev, tuning, w_best, n_rules_train = evaluate(df)
    save_csv(ev.round(4), "07_recommender_eval.csv")
    save_csv(tuning.round(4), "07_hybrid_weight_tuning.csv")
    print(f"   hybrid weights chosen on validation data: CF {w_best:.1f} / rules {1 - w_best:.1f}")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(ev["method"][::-1], ev["hit_rate_at_3"][::-1] * 100,
            color=[COLOURS[0] if "Hybrid" in m else COLOURS[7] for m in ev["method"][::-1]])
    _style(ax, "Recommendation accuracy: hit rate@3 on the next six months", "Customers with a hit (%)")
    ax.grid(axis="x", color="#E5E7EB")
    ax.grid(axis="y", visible=False)
    save_chart(fig, "07_recommender_hit_rate")

    # final engine on the full history
    rules = mine_rules(df, names)[1]
    rec = HybridRecommender(df, rules)
    value = pd.read_csv(f"{config.OUTPUT_DIR}/05_customer_value.csv")
    value = value.set_index("CustomerID").loc[rec.customers].reset_index()

    # product facts for upselling
    prod = df.groupby("StockCode").agg(price=("Price", "median")).reindex(rec.items)
    prod["group"] = [product_group(names.get(s, "")) for s in rec.items]
    item_group = prod["group"].values
    item_price = prod["price"].values
    cust_group = (df.assign(group=df["StockCode"].map(prod["group"]))
                    .query("group != 'OTHER'")
                    .groupby(["CustomerID", "group"]).agg(rev=("Revenue", "sum"), price=("Price", "median"))
                    .reset_index().sort_values("rev", ascending=False).drop_duplicates("CustomerID")
                    .set_index("CustomerID"))

    out_rows = []
    ids = list(rec.customers)
    tier_of = dict(zip(value["CustomerID"], value["value_tier"]))
    for start in range(0, len(ids), 1000):
        batch = ids[start:start + 1000]
        sc, rl, reason = rec.scores(batch, "hybrid", w_best)
        order = np.argsort(-sc, axis=1)[:, :K + 5]
        for i, c in enumerate(batch):
            offers = []
            upsell = None
            if tier_of.get(c) in config.UPSELL_TIERS and c in cust_group.index:
                g, paid = cust_group.loc[c, "group"], cust_group.loc[c, "price"]
                cand = np.where((item_group == g) & (item_price >= config.UPSELL_PRICE_FACTOR * paid)
                                & np.isfinite(sc[i]))[0]
                if len(cand):
                    j = cand[np.argmax(sc[i, cand])]
                    upsell = (j, "Upsell", f"Premium option in {g.lower()} (about £{item_price[j]:.2f} vs "
                                           f"£{paid:.2f} usually paid)")
            n_cross = K - 1 if upsell is not None else K
            for j in order[i]:
                if len(offers) == n_cross:
                    break
                if upsell is not None and j == upsell[0]:
                    continue
                why = (f"Bought with: {reason[(i, j)]}" if (i, j) in reason
                       else "Customers who bought your products also bought this")
                offers.append((j, "Cross-sell", why))
            if upsell is not None:
                offers.append(upsell)
            row = {"CustomerID": c, "rule_backed": any((i, j) in reason for j, _, _ in offers),
                   "has_upsell": upsell is not None}
            for n, (j, kind, why) in enumerate(offers, 1):
                row[f"offer_{n}_code"] = rec.items[j]
                row[f"offer_{n}"] = names.get(rec.items[j], rec.items[j])
                row[f"offer_{n}_type"] = kind
                row[f"offer_{n}_reason"] = why
            out_rows.append(row)

    recs = value[["CustomerID", "segment", "value_tier", "predicted_6m_spend"]].merge(
        pd.DataFrame(out_rows), on="CustomerID")
    tier_rank = recs["value_tier"].map({"High": 0, "Medium": 1, "Low": 2})
    recs = recs.assign(_t=tier_rank).sort_values(["_t", "predicted_6m_spend"], ascending=[True, False]).drop(columns="_t")
    recs.insert(0, "priority", range(1, len(recs) + 1))
    save_csv(recs, "07_customer_recommendations.csv")

    # segment-wise strategy
    seg = pd.read_csv(f"{config.OUTPUT_DIR}/03_segment_profile.csv")
    strat = []
    for _, s in seg.iterrows():
        theme, action = strategy_for(s["segment"])
        members = recs[recs["segment"] == s["segment"]]
        top_offer = members["offer_1"].value_counts()
        best_rule = ""
        if len(rules):
            owned = df[df["CustomerID"].isin(members["CustomerID"])].groupby("CustomerID")["StockCode"].apply(set)
            single = rules[(rules["antecedents"].apply(len) == 1) & (rules["consequents"].apply(len) == 1)]
            best, best_n = None, 0
            for a, c, an, cn in zip(single["antecedent"], single["consequent"], single["antecedent_name"],
                                    single["consequent_name"]):
                n_app = int(sum(1 for o in owned if a in o and c not in o))
                if n_app > best_n:
                    best, best_n = f"{an} → {cn} ({n_app} customers)", n_app
            best_rule = best or ""
        strat.append({"segment": s["segment"], "customers": int(s["customers"]), "pct_revenue": s["pct_revenue"],
                      "avg_predicted_6m_spend": round(float(members["predicted_6m_spend"].mean()), 2),
                      "strategy": theme, "recommended_action": action,
                      "most_recommended_product": top_offer.index[0] if len(top_offer) else "",
                      "upsell_share_pct": round(float(members["has_upsell"].mean() * 100), 1),
                      "best_cross_sell_rule": best_rule})
    save_csv(pd.DataFrame(strat), "07_segment_strategy.csv")

    hyb = ev[ev["method"].str.startswith("Hybrid")].iloc[0]
    pop = ev[ev["method"].str.startswith("Popularity")].iloc[0]
    save_json({"customers": len(recs), "rule_backed_share_pct": round(float(recs["rule_backed"].mean() * 100), 1),
               "upsell_share_pct": round(float(recs["has_upsell"].mean() * 100), 1),
               "hybrid_hit_rate_at_3": round(float(hyb["hit_rate_at_3"]), 4),
               "popularity_hit_rate_at_3": round(float(pop["hit_rate_at_3"]), 4),
               "customers_tested": int(hyb["customers_tested"]), "rules_used_in_test": n_rules_train,
               "hybrid_weight_cf": w_best, "hybrid_weight_rules": round(1 - w_best, 2)},
              "07_summary.json")
    print(f"   offers for {len(recs):,} customers; {recs['has_upsell'].mean():.0%} include an upsell")
