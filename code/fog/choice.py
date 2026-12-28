"""The law for people (Section 4.2, Appendix B.5): from answers to differences.

    P(answer Y | picture of X) = b_Y exp(-g delta(X, Y)) / sum over Y

n [conditions, 16, 16]: numbers of answers;  g and b belong to a condition, delta to the world.  Needs numpy and scipy."""

import csv
import glob
import os

import numpy as np
from scipy.optimize import minimize

KINDS = "airplane bear bicycle bird boat bottle car cat chair clock dog elephant keyboard knife oven truck".split()
EXPERIMENTS = ["contrast", "eidolonI", "eidolonII", "eidolonIII", "high-pass", "low-pass", "phase-scrambling", "uniform-noise", "rotation", "colour", "false-colour", "power-equalisation"]
UPPER = np.triu_indices(16, 1)


def answers(folder):
    """folder: raw-data of github.com/bethgelab/model-vs-human  ->  conditions [(experiment, strength)], numbers of answers [conditions, 4 people, 16, 16]"""
    table = {}
    for e in EXPERIMENTS:
        for file in sorted(glob.glob(os.path.join(folder, e, "*subject*"))):
            for r in csv.DictReader(open(file)):
                if r["object_response"] in KINDS:
                    key = (e, r["condition"]), int(r["subj"].split("-")[-1])
                    table.setdefault(key, np.zeros((16, 16)))[KINDS.index(r["category"]), KINDS.index(r["object_response"])] += 1
    conditions = sorted({c for c, _ in table}, key=lambda c: (EXPERIMENTS.index(c[0]), c[1]))
    return conditions, np.array([[table.get((c, s), np.zeros((16, 16))) for s in (1, 2, 3, 4)] for c in conditions])


def softmax(z):
    z = np.exp(z - z.max(2, keepdims=True))
    return z / z.sum(2, keepdims=True)


def square(rows):
    """[tables, 120] -> symmetric [tables, 16, 16]"""
    d = np.zeros((len(rows), 16, 16))
    d[:, UPPER[0], UPPER[1]] = rows
    return d + d.transpose(0, 2, 1)


def fit(n, table_of, penalty, alike=False):
    """table_of [conditions]: the table of differences that a condition uses (all 0: the law);  penalty on the variance of log delta;
    alike: all pairs are equally different.   -> g [conditions], b [conditions, 16], delta [tables, 16, 16]"""
    table_of, c = np.asarray(table_of), len(n)
    t, total = table_of.max() + 1, n.sum(2, keepdims=True)

    def parts(p):
        return p[:c], p[c : 17 * c].reshape(c, 16), np.zeros((t, 120)) if alike else p[17 * c :].reshape(t, 120)

    def loss(p):
        log_g, b, log_d = parts(p)
        gd = np.exp(log_g)[:, None, None] * square(np.exp(log_d))[table_of]
        q = softmax(b[:, None, :] - gd)
        spread, centre, sway = log_d - log_d.mean(1, keepdims=True), log_d.mean(1), b - b.mean(1, keepdims=True)
        value = -(n * np.log(np.clip(q, 1e-300, None))).sum() + penalty * (spread**2).sum() + 1e3 * (centre**2).sum() + 0.5 * (sway**2).sum() + 1e-2 * (b.mean(1) ** 2).sum() + 1e-2 * (log_g**2).sum()
        r = total * q - n  # derivative by the exponent
        by_g = -(r * gd).sum((1, 2)) + 2e-2 * log_g
        by_b = r.sum(1) + sway + 2e-2 * b.mean(1, keepdims=True) / 16
        if alike:
            return value, np.concatenate([by_g, by_b.ravel()])
        m = np.zeros((t, 16, 16))
        np.add.at(m, table_of, -r * gd)
        by_d = (m + m.transpose(0, 2, 1))[:, UPPER[0], UPPER[1]] + 2 * penalty * spread + 2e3 * centre[:, None] / 120
        return value, np.concatenate([by_g, by_b.ravel(), by_d.ravel()])

    p = minimize(loss, np.zeros(17 * c + (0 if alike else 120 * t)), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000}).x
    log_g, b, log_d = parts(p)
    return np.exp(log_g), b, square(np.exp(log_d))


def likelihood(n, table_of, g, b, d):
    """sum of the log-likelihoods of the answers n"""
    return float((n * np.log(np.clip(softmax(b[:, None, :] - g[:, None, None] * d[np.asarray(table_of)]), 1e-300, None))).sum())


def held_out(n, table_of, penalty, alike=False):
    """fitted to three of the four people of every experiment, tested on the fourth: log-likelihood per answer;  n [conditions, 4, 16, 16]"""
    value = 0.0
    for s in range(4):
        value += likelihood(n[:, s], table_of, *fit(n[:, [i for i in range(4) if i != s]].sum(1), table_of, penalty, alike))
    return value / n.sum()
