"""The 17 worlds and 8 collections that were never used, seen by one observer (Section 4.3).

    python scripts/unseen.py dit                 ->  results/unseen/dit.npz        {layer: table [25, 25] of d'^2}
    python scripts/unseen.py colour --even       all pictures through 64 x 64 pixels first, so that they were processed alike   ->  results/unseen/even_colour.npz

New observers: iddpm64, edm2, bedroom, dit, and the eyes colour, layout, texture, outline.  500 pictures from every world."""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.dprime import components, separations  # noqa: E402
from fog.groups import NEW, WORLDS, drawn, folder, to_tensor  # noqa: E402
from fog.networks import network  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("net")
p.add_argument("--even", action="store_true")
p.add_argument("--batch", type=int, default=20)
a = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
parts = [np.load(f"{folder()}/{w}.npy", mmap_mode="r") for w in WORLDS + NEW]
x = np.concatenate([np.array(q[drawn(len(q), 500, 21)]) for q in parts])
ends = np.cumsum([0] + [min(len(q), 500) for q in parts])
groups = [slice(int(i), int(j)) for i, j in zip(ends, ends[1:])]
resize = lambda t, s: F.interpolate(t, size=s, mode="bicubic", antialias=True) if t.shape[-1] != s else t  # noqa: E731
f, side = network(a.net, device)
if hasattr(f, "settle"):  # batch normalization of a network before learning: its statistics come from photographs
    photographs = np.load(f"{folder()}/imagenet_train.npy", mmap_mode="r")
    for i in np.array_split(drawn(len(photographs), 1000, 2), 20):
        f.settle(resize(to_tensor(photographs[i], device), side))
    f.settle(None)
seen = []
with torch.no_grad():
    for i in range(0, len(x), a.batch):
        t = to_tensor(x[i : i + a.batch], device)
        v, sizes = f(resize(resize(resize(t, 64), 256) if a.even else t, side))
        seen.append(v)
seen, at = torch.cat(seen), np.cumsum([0, *sizes])
layers = {str(n + 1): slice(int(at[n]), int(at[n + 1])) for n in range(len(sizes))} | ({"all": slice(0, int(at[-1]))} if len(sizes) > 1 else {})
os.makedirs("results/unseen", exist_ok=True)
np.savez(f"results/unseen/{'even_' if a.even else ''}{a.net}.npz", **{k: separations(components(seen[:, c]), groups).cpu().numpy() for k, c in layers.items()})
print(a.net, "done")
