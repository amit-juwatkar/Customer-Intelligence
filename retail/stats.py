"""
Statistics written from first principles (standard library only).

Includes descriptive measures, quantiles, Pearson correlation, one-way ANOVA,
the chi-square test for a 2x2 table, and bootstrap confidence intervals.
p-values come from the regularised incomplete beta function, the standard
method used by statistical packages.
"""
import math
import random


# ------------------------------------------------------------ descriptive
def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def variance(xs, sample=True):
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - 1 if sample else n)


def stdev(xs, sample=True):
    return math.sqrt(variance(xs, sample))


def median(xs):
    return quantile(xs, 0.5)


def quantile(xs, q):
    """Linear-interpolation quantile (same method as Excel's PERCENTILE.INC)."""
    s = sorted(xs)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def zscore_params(xs):
    m = mean(xs)
    sd = stdev(xs) or 1.0
    return m, sd


# ------------------------------------------------- special functions (p-values)
def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    max_iter, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a, b, x):
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_sf(f, d1, d2):
    """P(F > f) for the F distribution with (d1, d2) degrees of freedom."""
    if f <= 0:
        return 1.0
    return betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))


def t_sf_two_sided(t, df):
    """Two-sided p-value for Student's t."""
    return betai(df / 2.0, 0.5, df / (df + t * t))


def chi2_sf_df1(x):
    """P(chi-square with 1 df > x)."""
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


# ------------------------------------------------------------------- tests
def pearson(xs, ys):
    """Pearson r, t statistic and one-sided p-value (H1: r > 0)."""
    n = len(xs)
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0
    r = max(min(r, 0.999999999), -0.999999999)
    df = n - 2
    t = r * math.sqrt(df / (1 - r * r))
    p_two = t_sf_two_sided(t, df)
    p_one = p_two / 2 if r > 0 else 1 - p_two / 2
    return {"r": r, "t": t, "df": df, "p_one_sided": p_one, "n": n}


def anova_oneway(groups):
    """One-way ANOVA. groups: dict name -> list of values."""
    all_vals = [v for g in groups.values() for v in g]
    grand = mean(all_vals)
    k, n = len(groups), len(all_vals)
    ss_between = sum(len(g) * (mean(g) - grand) ** 2 for g in groups.values())
    ss_within = sum(sum((v - mean(g)) ** 2 for v in g) for g in groups.values())
    df_b, df_w = k - 1, n - k
    ms_b, ms_w = ss_between / df_b, ss_within / df_w
    f = ms_b / ms_w if ms_w else float("inf")
    return {"F": f, "df_between": df_b, "df_within": df_w, "p": f_sf(f, df_b, df_w),
            "eta_squared": ss_between / (ss_between + ss_within)}


def chi_square_2x2(n, n_a, n_b, n_ab):
    """Chi-square test of independence for 'A in basket' x 'B in basket'."""
    a = n_ab
    b = n_a - n_ab
    c = n_b - n_ab
    d = n - n_a - n_b + n_ab
    num = n * (a * d - b * c) ** 2
    den = (a + b) * (c + d) * (a + c) * (b + d)
    chi2 = num / den if den else 0.0
    return chi2, chi2_sf_df1(chi2)


def bootstrap_ci(values, statistic, runs=1000, alpha=0.05, seed=42):
    """Percentile bootstrap: returns (estimate, lower, upper)."""
    rng = random.Random(seed)
    n = len(values)
    est = statistic(values)
    stats = sorted(statistic([values[rng.randrange(n)] for _ in range(n)]) for _ in range(runs))
    lo = stats[int((alpha / 2) * runs)]
    hi = stats[min(runs - 1, int((1 - alpha / 2) * runs))]
    return est, lo, hi
