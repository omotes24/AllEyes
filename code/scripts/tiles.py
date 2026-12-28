"""Pictures of which only some of the 256 squares (16 x 16 pixels) are shown (Section 6, Appendix C.5).

    python scripts/tiles.py vgg inception dino clip vgg0 inception0 clip0
    python scripts/tiles.py nets/names/0.00.pt nets/names/60.00.pt            networks of our own

For any function f of the picture, the mean over the choices of the squares is  sum_n r^n f_n(x) ,  r: probability of a square to be shown,  f_n: what needs n squares together (Proposition 1).

results/tables/tiles_<network>.npz
    "<layer>|<r>|self"    squared distances of the mean answers of every two kinds of places (the channels have variance 1, no bias)
    "<layer>|<r>|full"    products of the difference with share r and the difference with whole pictures  =  sum_n r^n <D_n, D>"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from road.networks import network  # noqa: E402
from road.pictures import family, photographs, resize, to_tensor  # noqa: E402
from road.resnet import own  # noqa: E402

SHARES = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1)
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("nets", nargs="+")
p.add_argument("--take", type=int, default=50, help="pictures of every kind")
p.add_argument("--batch", type=int, default=16)
a = p.parse_args()
device, draw = torch.device("cuda"), torch.Generator("cuda")
x, groups = family("places")
index = np.concatenate([np.arange(g.start, g.start + a.take) for g in groups])
label = torch.from_numpy(np.repeat(np.arange(len(groups)), a.take)).to(device)
half = torch.arange(len(index), device=device) % 2
pairs = np.triu_indices(len(groups), 1)


def means(v):
    """means of the two halves of every kind [2, n, D]"""
    m = torch.zeros(2, len(groups), v.shape[1], device=device, dtype=torch.float64)
    for h in (0, 1):
        k = half == h
        m[h].index_add_(0, label[k], v[k].double())
        m[h] /= torch.bincount(label[k])[:, None]
    return m


def product(p, q):
    c = p @ q.T
    g = c.diagonal()
    return ((g[:, None] + g[None] - c - c.T) / p.shape[1]).cpu().numpy()[pairs].astype(np.float32)


@torch.no_grad()
def features(f, side, share):
    draw.manual_seed(int(1000 * share))
    out = []
    for i in range(0, len(index), a.batch):
        t = to_tensor(x[index[i : i + a.batch]], device)
        if share < 1:
            t = t * F.interpolate((torch.rand(len(t), 1, 16, 16, device=device, generator=draw) < share).float(), scale_factor=16, mode="nearest")
        v, parts = f(resize(t, side))
        out.append(v.float())
    return torch.cat(out), parts


os.makedirs("results/tables", exist_ok=True)
for name in a.nets:
    f, side = own(name, device, photographs) if name.endswith(".pt") else network(name, device)
    if hasattr(f, "settle"):
        for q in np.array_split(photographs(), 20):
            f.settle(resize(to_tensor(q, device), side))
        f.settle(None)
    out, whole, s = {}, None, None
    for share in SHARES:
        v, parts = features(f, side, share)
        s = v.std(0).clamp_min(1e-6 * v.std(0).max()) if s is None else s
        m = means(v / s).split(parts, 2)
        whole = whole or m
        for l, (q, o) in enumerate(zip(m, whole)):
            out[f"{l + 1}|{share}|self"] = product(q[0], q[1])
            out[f"{l + 1}|{share}|full"] = (product(q[0], o[1]) + product(q[1], o[0])) / 2
    path = f"results/tables/tiles_{'_'.join(name[:-3].split(os.sep)[-2:]) if name.endswith('.pt') else name}.npz"
    np.savez(path, **out)
    print(path, {l + 1: [round(float(out[f"{l + 1}|{r}|full"].mean() / out[f"{l + 1}|1.0|full"].mean()), 3) for r in SHARES] for l in range(len(parts))}, flush=True)
