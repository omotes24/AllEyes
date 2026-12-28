"""How far are generated pictures from photographs, by the FID and by d'?  (Section 7.3)      python scripts/rank.py vgg   -> results/rank/vgg.npz

Both come from the same means and covariances of the last layer that is read; ImageNet: 1,000 photographs."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.dprime import components, separations  # noqa: E402
from fog.groups import drawn, family, to_tensor  # noqa: E402
from fog.networks import network  # noqa: E402

name, device = sys.argv[1], torch.device("cuda" if torch.cuda.is_available() else "cpu")
f, side = network(name, device)
photographs, groups, _ = family("worlds", 1000)
made, sets, _ = family("generated")
x = np.concatenate([photographs[groups[0]], np.array(made)])
n = groups[0].stop
if hasattr(f, "settle"):
    axes = np.load(f"{os.environ.get('IMAGES', 'images')}/imagenet_train.npy", mmap_mode="r")
    for i in np.array_split(drawn(len(axes), 1000, 2), 20):
        f.settle(F.interpolate(to_tensor(axes[i], device), size=side, mode="bicubic", antialias=True))
    f.settle(None)
with torch.no_grad():
    v = []
    for i in range(0, len(x), 20):
        t = to_tensor(x[i : i + 20], device)
        q, parts = f(F.interpolate(t, size=side, mode="bicubic", antialias=True) if side != t.shape[-1] else t)
        v.append(q[:, -parts[-1] :])
v = torch.cat(v).double()


def root(a):
    w, u = torch.linalg.eigh((a + a.T) / 2)
    return (u * w.clamp_min(0).sqrt()) @ u.T


def fid(a, b):
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    r = root(ca)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + ca.trace() + cb.trace() - 2 * torch.linalg.eigvalsh(r @ cb @ r).clamp_min(0).sqrt().sum())


groups = [slice(0, n)] + [slice(n + g.start, n + g.stop) for g in sets]
d2 = separations(components(v), groups)[0, 1:].clamp_min(0)
values = np.array([fid(v[groups[0]], v[g]) for g in groups[1:]])
print(name, "FID", values.round(1), "d'", d2.sqrt().cpu().numpy().round(2))
os.makedirs("results/rank", exist_ok=True)
np.savez(f"results/rank/{name}.npz", fid=values, d=d2.sqrt().cpu().numpy())
