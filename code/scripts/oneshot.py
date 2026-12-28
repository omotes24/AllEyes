"""Finding pictures of an unknown world after seeing n of them (Section 7.2).      python scripts/oneshot.py vgg   -> results/oneshot/vgg.json

ImageNet is the known world: its mean and its principal components come from one half of its photographs. The direction from this mean to the mean
of the n examples ranks new pictures.  Printed and saved: {layer: {world: [AUROC for n = 1, 3, 10], AUROC without any example (Mahalanobis)}}"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.groups import WORLDS, drawn, family, to_tensor  # noqa: E402
from fog.networks import network  # noqa: E402

EXAMPLES, K, DRAWS = (1, 3, 10), 150, 200
name, device = sys.argv[1], torch.device("cuda" if torch.cuda.is_available() else "cpu")
x, groups, _ = family("worlds", 1000)
f, side = network(name, device)
if hasattr(f, "settle"):  # batch normalization of a network before learning
    photographs = np.load(f"{os.environ.get('IMAGES', 'images')}/imagenet_train.npy", mmap_mode="r")
    for i in np.array_split(drawn(len(photographs), 1000, 2), 20):
        f.settle(F.interpolate(to_tensor(photographs[i], device), size=side, mode="bicubic", antialias=True))
    f.settle(None)
with torch.no_grad():
    v = []
    for i in range(0, len(x), 25):
        t = to_tensor(x[i : i + 25], device)
        q, parts = f(F.interpolate(t, size=side, mode="bicubic", antialias=True) if side != t.shape[-1] else t)
        v.append(q)
v, ends, draw, out = torch.cat(v).double(), np.cumsum([0, *parts]), torch.Generator(device).manual_seed(0), {}


def auroc(low, high):
    """low [draws, a], high [draws, b] -> share of the pairs in the right order, for every draw"""
    rank = torch.cat([low, high], 1).argsort(1).argsort(1).double() + 1
    n = high.shape[1]
    return (rank[:, low.shape[1] :].sum(1) - n * (n + 1) / 2) / (n * low.shape[1])


for layer in range(len(parts)):
    w = v[:, ends[layer] : ends[layer + 1]]
    result = {world: [0.0, 0.0, 0.0, 0.0] for world in WORLDS[1:]}
    for half in (0, 1):
        known, test = w[groups[0]][half::2], w[groups[0]][1 - half :: 2]
        m, s = known.mean(0), known.std(0)
        ok = s > 1e-6 * s.max()
        z = (known[:, ok] - m[ok]) / s[ok]
        e, u = torch.linalg.eigh(z.T @ z / len(z))
        e, u = e.flip(0)[:K], u.flip(1)[:, :K]
        white = lambda t: (t[:, ok] - m[ok]) / s[ok] @ u / e.clamp_min(1e-12).sqrt()  # noqa: E731, B023
        a = white(test)
        for world, g in zip(WORLDS[1:], groups[1:]):
            b = white(w[g])
            for c, n in enumerate(EXAMPLES):
                order = torch.rand(DRAWS, len(b), device=device, generator=draw).argsort(1)
                d = b[order[:, :n]].mean(1)
                result[world][c] += float(auroc(d @ a.T, (d @ b.T).gather(1, order[:, n:])).mean()) / 2
            result[world][3] += float(auroc((a**2).sum(1)[None], (b**2).sum(1)[None])[0]) / 2
    out[str(layer + 1)] = result
    print(name, layer + 1, "mean AUROC for 1, 3, 10 examples and without:", np.mean(list(result.values()), 0).round(3), flush=True)
os.makedirs("results/oneshot", exist_ok=True)
json.dump(out, open(f"results/oneshot/{name}.json", "w"))
