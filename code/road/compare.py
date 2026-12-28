"""What the road is compared with (Table 1, Appendix B.4).  Everything is made from the tables of the other kinds of networks.
v: the table that is to be described, fit: the pairs that its numbers are taken from, test: the pairs of the test  ->  error (rms of log d')."""

import numpy as np

from .tables import KINDS, kind


def halves(n, repeats=2, seed=0):
    """random halves of the pairs, each used once to find the numbers and once for the test"""
    draw = np.random.default_rng(seed)
    for _ in range(repeats):
        o = draw.permutation(n)
        yield o[: n // 2], o[n // 2 :]
        yield o[n // 2 :], o[: n // 2]


def principal(tables, without, count):
    """mean table and the first principal components of all tables, before and after learning, every kind with the same weight"""
    names = [k for k in tables if kind(k[0]) != without]
    x = np.array([tables[k] for k in names], float)
    size = {q: sum(kind(n) == q for n, _ in names) for q in KINDS}
    w = np.array([1 / size[kind(n)] for n, _ in names])
    mean = (w / w.sum()) @ x
    _, _, axes = np.linalg.svd((x - mean) * np.sqrt(w)[:, None], full_matrices=False)
    return mean, list(axes[:count])


def common(tables, without=None):
    """mean table of all layers after learning, every kind with the same weight"""
    return np.mean([np.mean([v for (n, _), v in tables.items() if n == q], 0) for q in KINDS if q != without], 0)


def linear(v, base, directions, fit, test):
    """v = base + the sum of c_i directions_i, one number c_i for each direction"""
    x = np.stack(directions, 1)
    c = np.linalg.lstsq(x[fit], v[fit] - base[fit], rcond=None)[0]
    return float(np.sqrt(np.mean((v[test] - base[test] - x[test] @ c) ** 2)))


def nearest(v, tables, without, fit, test):
    """the nearest of the tables of the other kinds of networks, as it is"""
    x = np.array([t for (n, _), t in tables.items() if kind(n) != without])
    i = np.argmin(((x[:, fit] - v[fit]) ** 2).mean(1))
    return float(np.sqrt(np.mean((x[i, test] - v[test]) ** 2)))


def duels(tables, places, groups, apart=0.25, seed=0):
    """every two eyes of different groups that stand `apart` or more from each other on the road: the share of the pairs that the farther one tells apart better,
    and the same share after the pairs of one of the two have been shuffled (what the levels of the two eyes alone would give)"""
    draw = np.random.default_rng(seed)
    v = np.asarray(tables)
    shuffled = [v[:, draw.permutation(v.shape[1])] for _ in range(5)]
    return np.array([((v[j] > v[i]).mean(), np.mean([(w[j] > v[i]).mean() for w in shuffled])) for i in range(len(v)) for j in range(len(v)) if places[j] - places[i] >= apart and groups[i] != groups[j]])
