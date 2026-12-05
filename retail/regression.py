"""
Multiple linear regression written from scratch.

The coefficients are found with the normal equations (X'X) b = X'y, solved
by Gaussian elimination. A very small ridge term keeps the system stable.
"""
import math


def _solve(a, b):
    """Solve a x = b for square matrix a (Gaussian elimination with pivoting)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        if abs(m[col][col]) < 1e-12:
            raise ValueError("Matrix is singular; check for constant features.")
        for r in range(n):
            if r != col:
                factor = m[r][col] / m[col][col]
                for c in range(col, n + 1):
                    m[r][c] -= factor * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


class LinearRegression:
    def __init__(self, ridge=1e-6):
        self.ridge = ridge
        self.coef = None          # coefficient per feature (standardised scale)
        self.intercept = 0.0
        self.means = None
        self.sds = None

    def fit(self, X, y):
        k = len(X[0])
        self.means = [sum(r[j] for r in X) / len(X) for j in range(k)]
        self.sds = []
        for j in range(k):
            var = sum((r[j] - self.means[j]) ** 2 for r in X) / max(1, len(X) - 1)
            self.sds.append(math.sqrt(var) or 1.0)
        Z = [[1.0] + [(r[j] - self.means[j]) / self.sds[j] for j in range(k)] for r in X]
        p = k + 1
        xtx = [[sum(z[i] * z[j] for z in Z) for j in range(p)] for i in range(p)]
        for i in range(1, p):
            xtx[i][i] += self.ridge
        xty = [sum(z[i] * t for z, t in zip(Z, y)) for i in range(p)]
        beta = _solve(xtx, xty)
        self.intercept, self.coef = beta[0], beta[1:]
        return self

    def predict(self, X):
        return [self.intercept + sum(c * (r[j] - self.means[j]) / self.sds[j]
                                     for j, c in enumerate(self.coef)) for r in X]


def r_squared(y, yhat):
    m = sum(y) / len(y)
    ss_tot = sum((v - m) ** 2 for v in y)
    ss_res = sum((v - p) ** 2 for v, p in zip(y, yhat))
    return 1 - ss_res / ss_tot if ss_tot else 0.0


def mae(y, yhat):
    return sum(abs(v - p) for v, p in zip(y, yhat)) / len(y)


def rmse(y, yhat):
    return math.sqrt(sum((v - p) ** 2 for v, p in zip(y, yhat)) / len(y))
