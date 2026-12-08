"""Step 6 - Hypothesis tests H1-H4 at the 5% level (SciPy)."""
import numpy as np
import pandas as pd
from scipy import stats

import config
from retail.utils import load_clean, save_csv


def decision(ok):
    return "Supported" if ok else "Not supported"


def run():
    seg = pd.read_csv(f"{config.OUTPUT_DIR}/03_customer_segments.csv")
    rows = []

    # H1: average spending differs across segments (one-way ANOVA on log spend)
    groups = [np.log1p(g["monetary"].values) for _, g in seg.groupby("segment")]
    f, p = stats.f_oneway(*groups)
    allv = np.concatenate(groups)
    ss_b = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    ss_t = ((allv - allv.mean()) ** 2).sum()
    df_b, df_w = len(groups) - 1, len(allv) - len(groups)
    rows.append({"hypothesis": "H1", "test": "One-way ANOVA on log(spend) across segments",
                 "statistic": f"F({df_b}, {df_w}) = {f:.2f}; eta2 = {ss_b / ss_t:.3f}", "p_value": p,
                 "decision": decision(p < config.ALPHA)})

    # H2: past frequency (before cut-off) is positively related to future spend (after it)
    tf = pd.read_csv(f"{config.OUTPUT_DIR}/05_training_features.csv")
    r, p = stats.pearsonr(tf["frequency"], tf["future_spend"], alternative="greater")
    n = len(tf)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    rows.append({"hypothesis": "H2", "test": "Pearson correlation: past frequency vs future spend (one-sided)",
                 "statistic": f"r = {r:.3f}; t = {t:.2f}; n = {n}", "p_value": p,
                 "decision": decision(r > 0 and p < config.ALPHA)})

    # H3: top 20% of customers give at least 70% of revenue (bootstrap lower bound)
    spend = seg["monetary"].values
    rng = np.random.default_rng(config.RANDOM_SEED)

    def top_share(v):
        v = np.sort(v)[::-1]
        return v[: int(round(0.2 * len(v)))].sum() / v.sum()
    share = top_share(spend)
    boots = [top_share(rng.choice(spend, len(spend), replace=True)) for _ in range(config.BOOTSTRAP_RUNS)]
    low = float(np.percentile(boots, 2.5))
    rows.append({"hypothesis": "H3", "test": "Top-20% revenue share, bootstrap (1,000 resamples)",
                 "statistic": f"share = {share:.1%}; lower 95% bound = {low:.1%}", "p_value": None,
                 "decision": decision(low >= config.PARETO_THRESHOLD)})

    # H4: product pairs bought together more often than chance (chi-square, Bonferroni)
    rules = pd.read_csv(f"{config.OUTPUT_DIR}/04_association_rules.csv", dtype=str)
    pairs = rules[~rules["antecedent"].str.contains(r"\+") & ~rules["consequent"].str.contains(r"\+")]
    pairs = {tuple(sorted(x)) for x in zip(pairs["antecedent"], pairs["consequent"])}
    df = load_clean()
    baskets = df.groupby("Invoice")["StockCode"].apply(set)
    N = len(baskets)
    chi_rows = []
    for a, b in sorted(pairs):
        has_a = baskets.apply(lambda s: a in s)
        has_b = baskets.apply(lambda s: b in s)
        n_ab = int((has_a & has_b).sum())
        n_a, n_b = int(has_a.sum()), int(has_b.sum())
        table = [[n_ab, n_a - n_ab], [n_b - n_ab, N - n_a - n_b + n_ab]]
        chi2, pv, _, _ = stats.chi2_contingency(table, correction=False)
        chi_rows.append({"product_a": a, "product_b": b, "baskets_both": n_ab, "chi_square": round(chi2, 2),
                         "p_value": pv})
    chi = pd.DataFrame(chi_rows)
    if len(chi):
        threshold = config.ALPHA / len(chi)                 # Bonferroni: alpha / number of pairs
        chi["significant_bonferroni"] = chi["p_value"] < threshold
        sig = int(chi["significant_bonferroni"].sum())
        min_p = float(chi["p_value"].min())                  # strongest pair, reported as the p-value
    else:
        sig, min_p = 0, None
    save_csv(chi, "06_rule_chi_square.csv")
    # H0 is rejected for the hypothesis as a whole when at least one pair is significant after correction
    rows.append({"hypothesis": "H4", "test": "Chi-square per product pair, Bonferroni-corrected",
                 "statistic": f"{sig} of {len(chi)} pairs significant", "p_value": min_p,
                 "decision": decision(sig > 0)})

    res = pd.DataFrame(rows)
    save_csv(res, "06_hypothesis_tests.csv")
    for r in rows:
        print(f"     {r['hypothesis']}: {r['statistic']} -> {r['decision']}")
