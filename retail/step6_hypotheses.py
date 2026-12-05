"""
Step 6 - Hypothesis testing (5% significance level).

H1  Average customer spending differs significantly across segments.   One-way ANOVA
H2  Purchase frequency is positively related to customer value.        Pearson correlation
H3  The top 20% of customers contribute at least 70% of revenue.       Bootstrap confidence interval
H4  Some product pairs are bought together more often than chance.     Chi-square test per rule

H2 uses past frequency (before the cut-off date) and future spend (after it),
so the test is not circular.
"""
import math
from collections import defaultdict

import config
from retail import utils
from retail.stats import anova_oneway, bootstrap_ci, chi_square_2x2, pearson


def top_share(values, top=0.20):
    s = sorted(values, reverse=True)
    k = max(1, int(round(top * len(s))))
    total = sum(s)
    return sum(s[:k]) / total if total else 0.0


def fmt_p(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def run():
    utils.ensure_dirs()
    alpha = config.ALPHA
    seg_path = utils.out_path("03_customer_segments.csv")
    cal_path = utils.out_path("05_calibration_holdout.csv")
    rules_path = utils.out_path("04_association_rules.csv")
    for p, s in ((seg_path, "step 3"), (rules_path, "step 4"), (cal_path, "step 5")):
        utils.require(p, s)
    seg = utils.read_csv(seg_path)
    results = []

    # ---------------------------------------------------------------- H1
    groups = defaultdict(list)
    for r in seg:
        groups[r["segment"]].append(math.log1p(float(r["monetary"])))
    a = anova_oneway(groups)
    ok = a["p"] < alpha
    results.append(["H1", "Average customer spending differs significantly across customer segments.",
                    "One-way ANOVA on log(spend)",
                    f'F({a["df_between"]}, {a["df_within"]}) = {a["F"]:.2f}; eta-squared = {a["eta_squared"]:.3f}',
                    fmt_p(a["p"]), "Supported (H0 rejected)" if ok else "Not supported (H0 not rejected)",
                    f'Segments explain {a["eta_squared"]:.0%} of the variation in customer spending.'])

    # ---------------------------------------------------------------- H2
    cal = utils.read_csv(cal_path)
    xs = [math.log1p(float(r["calibration_frequency"])) for r in cal]
    ys = [math.log1p(float(r["holdout_spend"])) for r in cal]
    pr = pearson(xs, ys)
    ok = pr["p_one_sided"] < alpha and pr["r"] > 0
    results.append(["H2", "Purchase frequency is positively related to customer value (future spend).",
                    "Pearson correlation (one-sided), log scale",
                    f'r = {pr["r"]:.3f}; t({pr["df"]}) = {pr["t"]:.2f}; n = {pr["n"]:,}',
                    fmt_p(pr["p_one_sided"]), "Supported (H0 rejected)" if ok else "Not supported (H0 not rejected)",
                    "Customers who bought more often in the past spend more in the following period."
                    if ok else "Past frequency does not significantly predict future spend."])

    # ---------------------------------------------------------------- H3
    spend = [float(r["monetary"]) for r in seg]
    est, lo, _ = bootstrap_ci(spend, top_share, runs=config.BOOTSTRAP_RUNS, alpha=2 * alpha,
                              seed=config.RANDOM_SEED)
    ok = lo >= config.PARETO_THRESHOLD
    results.append(["H3", f"The top 20% of customers contribute at least {config.PARETO_THRESHOLD:.0%} of total revenue.",
                    f"Pareto analysis with bootstrap ({config.BOOTSTRAP_RUNS:,} resamples)",
                    f"Top-20% share = {est:.1%}; 95% lower bound = {lo:.1%}",
                    "-", "Supported" if ok else "Not supported",
                    f"The top fifth of customers generate {est:.0%} of revenue."])

    # ---------------------------------------------------------------- H4
    rules = [r for r in utils.read_csv(rules_path) if "|" not in r["antecedent_codes"]
             and "|" not in r["consequent_codes"]]
    tested = []
    seen_pairs = set()
    for r in rules:
        pair = frozenset((r["antecedent_codes"], r["consequent_codes"]))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        chi2, p = chi_square_2x2(int(r["total_baskets"]), int(r["baskets_with_antecedent"]),
                                 int(r["baskets_with_consequent"]), int(r["baskets_with_both"]))
        tested.append((r, chi2, p))
    m = len(tested)
    bonf = alpha / m if m else alpha
    sig = [t for t in tested if t[2] < bonf]
    utils.write_csv(utils.out_path("06_rule_chi_square.csv"),
                    ["antecedent", "consequent", "lift", "chi_square", "p_value", "significant_after_bonferroni"],
                    [[t[0]["antecedent"], t[0]["consequent"], t[0]["lift"], round(t[1], 2), f"{t[2]:.3g}",
                      "Yes" if t[2] < bonf else "No"] for t in tested])
    ok = len(sig) > 0
    results.append(["H4", "Certain product pairs are purchased together more often than expected by chance.",
                    "Chi-square test of independence (2x2) per product pair, Bonferroni-corrected",
                    f"{len(sig)} of {m} pairs significant (threshold p < {bonf:.2g})",
                    fmt_p(min((t[2] for t in tested), default=1.0)),
                    "Supported (H0 rejected)" if ok else "Not supported (H0 not rejected)",
                    f"{len(sig)} product pairs show a genuine buying association." if ok
                    else "No product pair shows a significant association."])

    utils.write_csv(utils.out_path("06_hypothesis_tests.csv"),
                    ["hypothesis", "statement", "test", "result", "p_value", "decision", "interpretation"],
                    results)
    for r in results:
        print(f"   {r[0]}: {r[5]:<32} {r[3]}")


if __name__ == "__main__":
    with utils.Timer("Step 6: hypothesis testing"):
        run()
