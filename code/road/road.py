"""The road (Section 4, Appendix B.4)

A table holds log d' of all pairs of groups for one layer of one network: how well this eye tells every two groups apart.

    path of a kind of network    its mean table before learning, then the tables of its layers after learning; straight lines between neighbours
    place                        projection on the straight line from the mean table before learning (0) to the mean table of the last two layers (1), every kind with the same weight
    road                         at every place the mean of the paths that pass there

There is no free number.  An eye is described by ONE number: the place of the nearest point of the road.  The road then says how well it tells every two groups apart."""

import numpy as np

STEP = 0.01


class Road:
    """networks: {kind: (tables before learning [m, pairs], tables of the layers after learning [n, pairs])}"""

    def __init__(self, networks, last=2):
        paths = {k: np.concatenate([np.mean(np.asarray(a, np.float32), 0, keepdims=True), np.asarray(b, np.float32)]) for k, (a, b) in networks.items()}
        self.start = np.mean([p[0] for p in paths.values()], 0)
        self.end = np.mean([p[-last:].mean(0) for p in paths.values()], 0)
        self.nodes = {k: self.project(p) for k, p in paths.items()}
        lo, hi = min(u.min() for u in self.nodes.values()), max(u.max() for u in self.nodes.values())
        self.places = np.arange(np.ceil(lo / STEP), np.floor(hi / STEP) + 1) * STEP
        total, count = np.zeros((len(self.places), len(self.start)), np.float32), np.zeros(len(self.places))
        for k, p in paths.items():
            order = np.argsort(self.nodes[k], kind="stable")
            u, p = self.nodes[k][order], p[order]
            on = (self.places >= u[0] - STEP / 2) & (self.places <= u[-1] + STEP / 2)
            j = np.searchsorted(u, self.places[on]).clip(1, len(u) - 1)
            w = ((self.places[on] - u[j - 1]) / np.maximum(u[j] - u[j - 1], 1e-9)).clip(0, 1)[:, None].astype(np.float32)
            total[on] += (1 - w) * p[j - 1] + w * p[j]
            count += on
        self.curve = total / count[:, None]

    def project(self, tables):
        d = self.end - self.start
        return (np.asarray(tables, np.float32) - self.start) @ d / float(d @ d)

    def distances(self, table, pairs=slice(None)):
        """root mean squares over the pairs of the differences from every point of the road"""
        return np.sqrt(np.mean((self.curve[:, pairs] - np.asarray(table, np.float32)[pairs]) ** 2, 1))

    def locate(self, table):
        """place, error (rms of log d')"""
        d = self.distances(table)
        return float(self.places[d.argmin()]), float(d.min())

    def test(self, table, fit, test):
        """the place from the pairs fit, the error on the pairs test"""
        i = self.distances(table, fit).argmin()
        return float(np.sqrt(np.mean((np.asarray(table, np.float32)[test] - self.curve[i, test]) ** 2)))

    def at(self, place):
        """log d' of all pairs, as the road foretells it for this place"""
        return self.curve[int(np.abs(self.places - place).argmin())]
