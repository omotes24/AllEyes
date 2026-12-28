"""The law of fog (Sections 4 and 5.1), with numpy alone:   1 / d'^2 = 1 / (g delta)^2 + 1 / c^2

g: the acuity, one number for every observer;  delta and c: the difference and the ceiling, two numbers for every pair or family of groups."""

import numpy as np

FLOOR = 0.05  # values of d'^2 below this are not told apart from 0


def pairs(table):
    return table[np.triu_indices(len(table), 1)]


def typical(table):
    """log of the geometric mean of d' over the pairs of a table of d'^2"""
    return float(np.log(np.clip(pairs(table), FLOOR, None)).mean() / 2)


def compare(a, b):
    """two observers of the same pairs, tables of d'^2:  how many times larger is d' for b, how much does the factor vary from pair to pair, ..."""
    a, b = pairs(a), pairs(b)
    ok = (a > FLOOR) & (b > FLOOR)
    x, y = np.log(a[ok]) / 2, np.log(b[ok]) / 2
    return {"factor": float(np.exp((y - x).mean())), "spread": float((y - x).std()), "slope": float(y.std() / x.std()), "r": float(np.corrcoef(x, y)[0, 1])}


def curve(s, log_c):
    """log d' from s = log(g delta)"""
    return s - 0.5 * np.log1p(np.exp(2 * (s - log_c)))


def fit(a, reference):
    """a [observers, families]: log of the typical d' (nan: not measured) -> log g, log delta, log c;  delta of the family `reference` is 1"""
    from scipy.optimize import least_squares

    n, m = a.shape
    ok, free = np.isfinite(a), [j for j in range(m) if j != reference]

    def parts(p):
        d = np.zeros(m)
        d[free] = p[n : n + m - 1]
        return p[:n], d, p[n + m - 1 :]

    def left(p):
        g, d, c = parts(p)
        return np.concatenate([(curve(g[:, None] + d, c) - a)[ok], 1e-3 * (c - 3)])

    start = np.concatenate([np.nanmean(a, 1), np.zeros(m - 1), np.full(m, 3.0)])
    return parts(least_squares(left, start, loss="soft_l1", f_scale=0.1).x)  # taught differences are far from the law and must not bend it


def acuity(a, d, c, without=None):
    """the one number of a new observer from the families it has seen, and what the law leaves for each;  `without`: a family that is not used"""
    g = np.linspace(-1.5, 5.5, 1401)[:, None]
    used = np.isfinite(a)
    if without is not None:
        used = used.copy()
        used[without] = False
    k = np.abs((curve(g + d[None], c) - a)[:, used]).sum(1).argmin()
    return float(g[k, 0]), a - curve(g[k, 0] + d, c)
