"""How far will a question clear the fog?  (Section 6.2, Appendices A.8 and B.7)          N v = k(g^2)

    v          value of a question: nats that an eye knows more about the answer when its evidence g^2 grows by 1;  v = I_0 / g_0^2, from the untrained network alone
    N          number of pictures
    k(g^2)     price: nats that one more unit of evidence costs;  taken from one question, the names, for all others"""

import numpy as np


def reached(paid, points, start):
    """the evidence at which paid(g^2) = N v equals the price;  points: [(g^2, k)], between them log k is a straight line in g^2;  start: evidence before learning"""
    x, k = np.array(sorted(points)).T
    k = np.log(k)

    def log_price(t):
        i = int(np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2))
        return k[i] + (t - x[i]) * (k[i + 1] - k[i]) / (x[i + 1] - x[i])

    f = lambda t: np.log(max(paid(t), 1e-9)) - log_price(t)  # noqa: E731
    lo, hi = start, 40.0
    if f(lo) <= 0:
        return lo  # not even the first piece of evidence is worth its price
    for _ in range(60):
        lo, hi = ((lo + hi) / 2, hi) if f((lo + hi) / 2) > 0 else (lo, (lo + hi) / 2)
    return (lo + hi) / 2


def slope(evidence, nats, at):
    """dI / dg^2 at g^2 = `at` from several eyes: a straight line, or a + b (1 - exp(-g^2 / c)) if that leaves less than 0.7 of the line's error"""
    x, y = np.asarray(evidence, float), np.asarray(nats, float)
    b, a = np.polyfit(x, y, 1)
    least, found = np.std(y - a - b * x), b
    if len(x) >= 4:
        for c in np.exp(np.linspace(np.log(1.5), np.log(60), 60)):
            f = 1 - np.exp(-x / c)
            q, p = np.polyfit(f, y, 1)
            left = np.std(y - p - q * f)
            if left < 0.7 * least - 1e-9:
                least, found = left, q / c * np.exp(-at / c)
    return float(found)


def neutral(question):
    """the runs whose eyes were never taught this question or one like it: "self" (which picture?) and "names" """
    if question.split("_")[0] in ("names", "mixed", "noisy", "random", "meaning", "other"):
        return ("self",)
    return ("names",) if question in ("self", "near") else ("self", "names")
