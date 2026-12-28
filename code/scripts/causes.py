"""Worlds that differ in k causes, k = 1, 2, 4, 8: with more causes, do all differences fade together?  (Section 5.3, Appendix C.8)

    python scripts/causes.py vgg      -> results/causes/vgg.npz,  keys "<k>|<draw>|<condition>|<layer>"

A world is a set of photographs on which k of the 12 changes were laid, each with a random sign and a strength of about 1 / sqrt(k) of its unit.
The unit of a change is the strength at which this change alone gives d' = 6 in the network (all layers together)."""

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.causes import causes  # noqa: E402
from fog.dprime import components, separations  # noqa: E402
from fog.groups import folder, to_tensor  # noqa: E402
from fog.networks import network  # noqa: E402
from fog.views import blur, contrast, grey, noise  # noqa: E402

WORLDS, N, BATCH = 17, 300, 50
name, device = sys.argv[1], torch.device("cuda")
photographs = np.load(f"{folder()}/imagenet_train.npy", mmap_mode="r")
photographs = np.array(photographs[np.random.RandomState(1).permutation(len(photographs))[: (WORLDS + 1) * N]])  # the files are in the order of the classes
change, (f, side), draw = causes(device), network(name, device), torch.Generator(device).manual_seed(0)
SEE = {"normal": lambda x: x, "grey": grey, "blur": lambda x: blur(x, 2), "contrast": lambda x: contrast(x, 0.1), "noise": lambda x: noise(x, 0.2, draw)}


@torch.no_grad()
def features(world, causes_of_it, see="normal"):
    out = []
    for i in range(world * N, (world + 1) * N, BATCH):
        x = to_tensor(photographs[i : i + BATCH], device)
        for c, s in causes_of_it:
            x = change[c](x, s)
        x = SEE[see](x.clamp(-1, 1))
        v, parts = f(F.interpolate(x, size=side, mode="bicubic", antialias=True) if side != 256 else x)
        out.append(v)
    return torch.cat(out).double(), parts


groups = lambda n: [slice(j * N, (j + 1) * N) for j in range(n)]  # noqa: E731
plain, unit = features(WORLDS, [])[0], {}
for c in change:
    low, high = 0.0, 1.0
    for _ in range(7):
        s = (low + high) / 2
        d2 = separations(components(torch.cat([plain, features(0, [(c, s)])[0]])), groups(2))[0, 1]
        low, high = (s, high) if d2 < 36 else (low, s)
    unit[c] = (low + high) / 2
print(name, {c: round(u, 3) for c, u in unit.items()}, flush=True)

out, rs, names = {}, np.random.RandomState(0), list(change)
for draw_of_worlds in range(2):
    for k in (1, 2, 4, 8):
        worlds = []
        for j in range(WORLDS):
            pick = [(j + draw_of_worlds) % len(names)] if k == 1 else rs.permutation(len(names))[:k]
            worlds.append([(names[q], float(unit[names[q]] * rs.choice([-1, 1]) * rs.uniform(0.7, 1.3) / math.sqrt(k))) for q in pick])
        for see in SEE:
            v = [features(j, w, see) for j, w in enumerate(worlds)]
            ends, v = np.cumsum([0, *v[0][1]]), torch.cat([q for q, _ in v])
            for layer in range(len(ends) - 1):
                out[f"{k}|{draw_of_worlds}|{see}|{layer + 1}"] = separations(components(v[:, ends[layer] : ends[layer + 1]]), groups(WORLDS)).cpu().numpy()
        print(name, k, draw_of_worlds, flush=True)
os.makedirs("results/causes", exist_ok=True)
np.savez(f"results/causes/{name}.npz", **out)
