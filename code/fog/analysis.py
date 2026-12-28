"""From tables of separations to the numbers of the paper, with numpy and scipy.  A table is the vector of d'^2 over the pairs i < j of its groups.

An observer is named "<network>|<layer>" (seen normally) or "<network>:<condition>|<layer>".  Networks before and after learning belong to one kind:
what is known about the world is always taken from the other kinds."""

import json
import os

import numpy as np

from .law import FLOOR, acuity, curve, fit

FAMILIES = ["worlds", "kinds", "patterns", "breeds", "renditions", "dishes"]


class Results:
    """the folder results: normal, conditions, learning, ... are read when they are asked for"""

    def __init__(self, folder):
        self.folder = folder

    def __getattr__(self, name):
        path = os.path.join(self.folder, name)
        value = json.load(open(path + ".json")) if os.path.exists(path + ".json") else dict(np.load(path + ".npz"))
        setattr(self, name, value)
        return value


def kind(observer):
    return observer.split("|")[0].split(":")[0].rstrip("0")


def log_d(table):
    return np.log(np.clip(table, FLOOR, None)) / 2


def typical(table):
    return float(log_d(table).mean())


def normal(results, family="worlds"):
    """{observer: log d'} of all networks and layers seen normally"""
    return {k.split("|", 1)[1]: log_d(v) for k, v in results.normal.items() if k.startswith(family + "|")}


def everyone(results):
    """the same with every condition on the 17 worlds"""
    out = normal(results)
    for k, v in results.conditions.items():
        family, net, condition, layer = k.split("|")
        if family == "worlds" and condition != "normal":
            out[f"{net}:{condition}|{layer}"] = log_d(v)
    return out


def differences(tables, without=None):
    """log delta (mean 0) from the observers of all kinds but one;  every kind has the same weight"""
    groups = {}
    for k, v in tables.items():
        if kind(k) != without:
            groups.setdefault(kind(k), []).append(v - v.mean())
    p = np.mean([np.mean(v, 0) for v in groups.values()], 0)
    return p - p.mean()


def shares(tables):
    """variation of log d' over observers and pairs: share of one number per observer, of one number per pair, and what is left"""
    v = np.array(list(tables.values()))
    m, o, w = v.mean(), v.mean(1, keepdims=True), v.mean(0, keepdims=True)
    total = ((v - m) ** 2).sum()
    return ((o - m) ** 2).sum() * v.shape[1] / total, ((w - m) ** 2).sum() * v.shape[0] / total, ((v - o - w + m) ** 2).sum() / total


def compared(a, b):
    """the same pairs under two conditions: factor of d', spread of the factor, ratio of the spreads of log d', correlation"""
    ok = (a > FLOOR) & (b > FLOOR)
    x, y = np.log(a[ok]) / 2, np.log(b[ok]) / 2
    return float(np.exp((y - x).mean())), float((y - x).std()), float(y.std() / x.std()), float(np.corrcoef(x, y)[0, 1])


def conditions(results, layers=True):
    """{(network, layer, kind of condition, strength): compared(...)} for the 17 worlds"""
    c, out = results.conditions, {}
    for k, v in c.items():
        family, net, name, layer = k.split("|")
        if family == "worlds" and name != "normal" and " + " not in name:
            what, strength = name.split()
            out[net, layer, what, float(strength)] = compared(c[f"worlds|{net}|normal|{layer}"], v)
    return out


def road(results):
    """observers x families: log of the typical d'  (networks and layers seen normally, at least two families)"""
    seen = {}
    for k, v in results.normal.items():
        family, observer = k.split("|", 1)
        if not observer.endswith("|all"):
            seen.setdefault(observer, {})[family] = typical(v)
    names = [k for k in seen if len(seen[k]) > 1]
    return names, np.array([[seen[k].get(f, np.nan) for f in FAMILIES] for k in names])


def left_out(results):
    """[(observer, family, acuity from the other families, what the law leaves)]: the constants of the world come from the other kinds of networks"""
    names, a = road(results)
    out = []
    for k0 in sorted({kind(k) for k in names}):
        _, d, c = fit(a[[kind(k) != k0 for k in names]], FAMILIES.index("kinds"))
        for i, k in enumerate(names):
            if kind(k) == k0:
                for j, f in enumerate(FAMILIES):
                    if np.isfinite(a[i, j]):
                        g, rest = acuity(a[i], d, c, j)
                        out.append((k, f, float(np.exp(g)), float(rest[j])))
    return out


def ranks(v):
    return np.argsort(np.argsort(v))
