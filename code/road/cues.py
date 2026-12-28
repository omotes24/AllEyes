"""What an eye sees is a sum of cues (Section 4.3, Appendix C.4)

    d'^2(X, Y)  =  sum over the cues c of   a_c  D_c^2(X, Y) / mean of D_c^2

D_c: the table of an eye made by hand that uses the cue c only (road/eyes.py).  Cues that are independent of each other add their d'^2 (Green and Swets, 1966).
a_c >= 0: the amount of the cue in this eye, its part of the mean of d'^2."""

import numpy as np
from scipy.optimize import minimize

from .tables import load

CUES = ("colour", "texture", "layout", "outline")


def evidence(tables=None):
    """d'^2 of the four eyes made by hand [pairs, 4], each with mean 1;  tables: {cue: log d'}, else the 365 kinds of places"""
    t = tables or load("cues")
    e = np.stack([np.exp(2 * t[c].astype(float)) for c in CUES], 1)
    return e / e.mean(0)


def amounts(table, e):
    """log d' of an eye -> the four amounts, error (rms of log d')"""
    y = np.asarray(table, float)

    def loss(u):
        m = e @ np.exp(u) + 1e-9
        r = 0.5 * np.log(m) - y
        return np.mean(r * r), (r / m) @ e / len(y) * np.exp(u)

    level = np.log(np.mean(np.exp(2 * y)))
    best = min((minimize(loss, np.full(e.shape[1], level - k), jac=True, method="L-BFGS-B", bounds=[(-14, 10)] * e.shape[1]) for k in (1, 3)), key=lambda o: o.fun)
    return np.exp(best.x), float(best.fun**0.5)


def without(table, other, tables):
    """correlation of the table with `other` after the influence of the four cues (log d') has been taken out of both"""
    x = np.stack([np.ones(len(table))] + [tables[c].astype(float) for c in CUES], 1)
    q, _ = np.linalg.qr(x)
    a, b = (v.astype(float) - q @ (q.T @ v.astype(float)) for v in (table, other))
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))
