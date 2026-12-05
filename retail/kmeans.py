"""
K-means clustering written from scratch.

Steps:
1. Choose starting centres with k-means++ (spread-out starting points).
2. Assign every customer to the nearest centre (Euclidean distance).
3. Move each centre to the average of its customers.
4. Repeat 2-3 until assignments stop changing.
The whole process is repeated several times and the run with the lowest
total within-cluster error (SSE) is kept.
"""
import random


def sq_dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _init_plus_plus(points, k, rng):
    centres = [list(points[rng.randrange(len(points))])]
    d2 = [sq_dist(p, centres[0]) for p in points]
    for _ in range(1, k):
        total = sum(d2)
        r = rng.random() * total
        acc = 0.0
        idx = len(points) - 1
        for i, w in enumerate(d2):
            acc += w
            if acc >= r:
                idx = i
                break
        centres.append(list(points[idx]))
        d2 = [min(old, sq_dist(p, centres[-1])) for old, p in zip(d2, points)]
    return centres


def _run_once(points, k, rng, max_iter):
    centres = _init_plus_plus(points, k, rng)
    dims = len(points[0])
    labels = [-1] * len(points)
    for _ in range(max_iter):
        changed = False
        for i, p in enumerate(points):
            best = min(range(k), key=lambda c: sq_dist(p, centres[c]))
            if best != labels[i]:
                labels[i] = best
                changed = True
        sums = [[0.0] * dims for _ in range(k)]
        counts = [0] * k
        for p, lab in zip(points, labels):
            counts[lab] += 1
            for d in range(dims):
                sums[lab][d] += p[d]
        for c in range(k):
            if counts[c]:
                centres[c] = [s / counts[c] for s in sums[c]]
            else:                                   # empty cluster: restart it
                centres[c] = list(points[rng.randrange(len(points))])
        if not changed:
            break
    sse = sum(sq_dist(p, centres[lab]) for p, lab in zip(points, labels))
    return labels, centres, sse


def kmeans(points, k, restarts=10, max_iter=100, seed=42):
    """Return (labels, centres, sse) of the best of several runs."""
    rng = random.Random(seed)
    best = None
    for _ in range(restarts):
        result = _run_once(points, k, rng, max_iter)
        if best is None or result[2] < best[2]:
            best = result
    return best


def silhouette(points, labels, sample=2000, seed=42):
    """Average silhouette score on a random sample of points (-1 to 1, higher is better)."""
    rng = random.Random(seed)
    idx = list(range(len(points)))
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    pts = [points[i] for i in idx]
    labs = [labels[i] for i in idx]
    clusters = sorted(set(labs))
    if len(clusters) < 2:
        return 0.0
    scores = []
    for i, p in enumerate(pts):
        dist_by_cluster = {c: [0.0, 0] for c in clusters}
        for j, q in enumerate(pts):
            if i == j:
                continue
            d = sq_dist(p, q) ** 0.5
            dist_by_cluster[labs[j]][0] += d
            dist_by_cluster[labs[j]][1] += 1
        own = dist_by_cluster[labs[i]]
        if own[1] == 0:
            scores.append(0.0)
            continue
        a = own[0] / own[1]
        b = min(v[0] / v[1] for c, v in dist_by_cluster.items() if c != labs[i] and v[1])
        scores.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return sum(scores) / len(scores)
