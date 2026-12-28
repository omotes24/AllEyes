"""From the features of a network to its tables: d'^2 of every pair of groups, for the whole set of pictures and for two halves of it."""

import numpy as np
import torch

from .dprime import components, plain, separations, tied


def halved(groups):
    """for h = 0, 1: the numbers of every second picture of every group, and the slices of the groups in them"""
    for h in (0, 1):
        parts = [np.arange(g.start + h, g.stop, 2) for g in groups]
        ends = np.cumsum([0] + [len(p) for p in parts])
        yield np.concatenate(parts), [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]


def upper(table):
    """the pairs i < j of a table [n, n], in the order of numpy.triu_indices"""
    return table.cpu().numpy()[np.triu_indices(len(table), 1)].astype(np.float32)


def tables(features, parts, groups, k=150, more=False, one=True):
    """features [N, D] of all layers side by side, parts: their sizes  ->  {"<layer>": d'^2, "<layer>|half1", "<layer>|half2"}
    one: one covariance for all groups (about 100 pictures each), else the mean of the two;  more: also 50 and 400 components and the plain distance of the means"""
    tell, out = tied if one else separations, {}
    for l, x in enumerate(features.split(parts or features.shape[1], 1)):
        name = str(l + 1)
        p = components(x, 400 if more else k)
        out[name] = upper(tell(p[:, :k], groups))
        for h, (i, g) in enumerate(halved(groups)):
            out[f"{name}|half{h + 1}"] = upper(tell(p[torch.from_numpy(i).to(p.device)][:, :k], g))
        if more:
            for m in (50, 400):
                if p.shape[1] >= m:
                    out[f"{name}|k{m}"] = upper(tell(p[:, :m], groups))
            z = x.double() - x.double().mean(0)
            s = z.std(0)
            ok = s > 1e-6 * s.max()
            out[f"{name}|plain"] = upper(plain(z[:, ok] / s[ok], groups))
    return out
