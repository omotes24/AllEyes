"""Why do errors fall as a power of the number of pictures?  (Section 6.3, Appendices A.9 and C.13)      python scripts/scaling.py

The evidence g^2 grows with log N.  The error of a pair, Phi(-d'/2), falls about as exp(-g^2 delta^2 / 8).  So the error is a power of N, and the exponent, about b delta^2 / 8, belongs to the pair."""

import os
import sys

import numpy as np
from scipy.stats import norm, spearmanr

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]
from foretell import acuities, after  # noqa: E402
from fog.analysis import FAMILIES, Results, differences, log_d, normal, road  # noqa: E402
from fog.law import curve, fit  # noqa: E402

UNTAUGHT = ("worlds", "patterns", "dishes")
NUMBERS = (1000, 1700, 3000, 5500, 10000, 17000, 30000, 55000, 100000)


def error(log_d):
    """log of the share of wrong answers"""
    return np.log(norm.cdf(-np.exp(log_d) / 2))


def exponents(R, question, least=10000):
    """{N: evidence}, slope b of the evidence against log N from `least` pictures on, delta of every pair, its exponent as measured, and from delta alone"""
    see = acuities(R)
    _, d, c = fit(road(R)[1], FAMILIES.index("kinds"))
    g = {n: after(R, see, question, n) for n in NUMBERS}
    g = {n: v for n, v in g.items() if v}
    N = [n for n in g if n >= least]
    run = {"names_100": "hundred", "names_10": "ten"}

    def tables(n, f):
        for source, key in ((R.learning, f"take{n}|20|3|{f}" if question == "names" else f"{run.get(question)}|20|3|{f}" if n == 100000 else ""), (R.taught, f"{question}|3|{f}" if n == 100000 else f"{question} {n}|3|{f}")):
            if key in source:
                return source[key]
        raise KeyError((question, n, f))

    delta, measured, law = [], [], []
    for f in UNTAUGHT:
        j = FAMILIES.index(f)
        p = differences({k: v for k, v in normal(R, f).items() if not k.endswith("|all")})
        full, m = int(round((1 + np.sqrt(1 + 8 * len(p))) / 2)), int(round((1 + np.sqrt(1 + 8 * len(tables(N[0], f)))) / 2))
        square = np.full((full, full), np.nan)
        square[np.triu_indices(full, 1)] = p
        p = d[j] + square[:m, :m][np.triu_indices(m, 1)]
        delta.append(np.exp(p))
        measured.append([error(log_d(tables(n, f))) for n in N])
        law.append([error(curve(np.log(g[n]) + p, c[j])) for n in N])
    power = lambda v: -np.polyfit(np.log(N), np.concatenate(v, 1), 1)[0]  # noqa: E731
    return {n: v**2 for n, v in g.items()}, np.polyfit(np.log(N), [g[n] ** 2 for n in N], 1)[0], np.concatenate(delta), power(measured), power(law)


if __name__ == "__main__":
    R = Results(os.path.join(HERE, "results"))
    for question in ("names", "names_10"):
        g2, b, delta, measured, law = exponents(R, question)
        print(f"{question}: evidence " + ", ".join(f"{v:.1f} ({n})" for n, v in g2.items()) + f";  b = {b:.1f};  {len(delta)} pairs, rank correlation of the exponents {spearmanr(measured, law)[0]:.2f}")
        edges = np.quantile(delta, np.linspace(0, 1, 6))
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (delta >= lo) & (delta <= hi)
            print(f"   delta {np.median(delta[k]):.2f}: exponent {np.median(measured[k]):.2f}, from delta {np.median(law[k]):.2f}")
