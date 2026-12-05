"""
Apriori algorithm and association rules, written from scratch.

Apriori principle: an item set can only be frequent if all of its subsets
are frequent. So we count single items first, keep the frequent ones, build
pairs only from frequent items, then triples only from frequent pairs.

For a rule A -> B:
    support    = baskets containing A and B / all baskets
    confidence = baskets containing A and B / baskets containing A
    lift       = confidence / support of B   (lift > 1 means A raises the chance of B)
"""
from collections import Counter
from itertools import combinations


def frequent_itemsets(baskets, min_support, max_size=3):
    """baskets: list of sets. Returns {frozenset: count} for all frequent item sets."""
    n = len(baskets)
    min_count = max(1, int(round(min_support * n)))

    counts = Counter(item for b in baskets for item in b)
    frequent = {frozenset([i]): c for i, c in counts.items() if c >= min_count}
    level = {next(iter(s)) for s in frequent}
    print(f"   frequent single items: {len(level):,}")

    if max_size >= 2:
        pair_counts = Counter()
        for b in baskets:
            items = sorted(i for i in b if i in level)
            pair_counts.update(combinations(items, 2))
        pairs = {frozenset(p): c for p, c in pair_counts.items() if c >= min_count}
        frequent.update(pairs)
        print(f"   frequent pairs: {len(pairs):,}")

        if max_size >= 3 and pairs:
            pair_set = set(pairs)
            pair_items = {i for p in pairs for i in p}
            triple_counts = Counter()
            for b in baskets:
                items = sorted(i for i in b if i in pair_items)
                for t in combinations(items, 3):
                    a, b2, c = t
                    if (frozenset((a, b2)) in pair_set and frozenset((a, c)) in pair_set
                            and frozenset((b2, c)) in pair_set):
                        triple_counts[t] += 1
            triples = {frozenset(t): c for t, c in triple_counts.items() if c >= min_count}
            frequent.update(triples)
            print(f"   frequent triples: {len(triples):,}")
    return frequent, n


def association_rules(frequent, n, min_confidence, min_lift):
    """Generate rules A -> B from every frequent item set of size 2 or more."""
    rules = []
    for itemset, count in frequent.items():
        if len(itemset) < 2:
            continue
        items = sorted(itemset)
        for size in range(1, len(items)):
            for ante in combinations(items, size):
                ante = frozenset(ante)
                cons = itemset - ante
                ante_count = frequent[ante]
                cons_count = frequent[cons]
                confidence = count / ante_count
                lift = confidence / (cons_count / n)
                if confidence >= min_confidence and lift >= min_lift:
                    rules.append({
                        "antecedent": tuple(sorted(ante)),
                        "consequent": tuple(sorted(cons)),
                        "support": count / n,
                        "confidence": confidence,
                        "lift": lift,
                        "count_both": count,
                        "count_antecedent": ante_count,
                        "count_consequent": cons_count,
                    })
    rules.sort(key=lambda r: (-r["lift"], -r["confidence"]))
    return rules
