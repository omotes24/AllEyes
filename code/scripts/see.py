"""Tables of d'^2 for one network, seen normally and under every condition (Sections 4 and 5).

    python scripts/see.py vgg --family worlds                    all conditions  -> results/tables/worlds_vgg.npz
    python scripts/see.py vgg0 --family breeds --normal          seen normally only
    python scripts/see.py vgg --two                              five conditions and all pairs of them (Appendix C.1)

Keys of the file: "<condition> <strength>|<layer>", the layers counted from the first one that is read, "all": all of them together;
"normal|<layer>";  "channels <m>|<layer>": m channels drawn at random, mean of 5 draws;  "accuracy ...": the linear reader of the names of the groups."""

import argparse
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.dprime import components, reader, separations, tied  # noqa: E402
from fog.groups import drawn, family, to_tensor  # noqa: E402
from fog.networks import network  # noqa: E402
from fog.views import VIEWS, WEIGHTS  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("net")
p.add_argument("--family", default="worlds")
p.add_argument("--images", type=int, default=600, help="images per world")
p.add_argument("--normal", action="store_true")
p.add_argument("--two", action="store_true")
p.add_argument("--even", action="store_true", help="bring all images to 128 pixels and back first, so that no trace of their processing is left")
p.add_argument("--k", type=int, default=150)
p.add_argument("--batch", type=int, default=30)
a = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x, groups, one = family(a.family, a.images)
f, side = network(a.net, device)
patch = {"dino": 14, "clip": 14, "vae": 32, "church": 32, "adm": 32, "dit": 32}.get(a.net.rstrip("0"), 1)
fixed = a.net.rstrip("0") in ("clip", "church", "adm", "dit")  # networks that take one size of image only
draw = torch.Generator(device)


def resize(t, s):
    return F.interpolate(t, size=s, mode="bicubic", antialias=True) if t.shape[-1] != s else t


def weights(run):
    """the weights of the network, wherever its function keeps them"""
    if isinstance(run, torch.nn.Module):
        return [q.data for q in run.parameters() if q.ndim > 1]
    found = []
    for cell in run.__closure__ or []:
        v = cell.cell_contents
        if isinstance(v, torch.nn.Module) or (callable(v) and getattr(v, "__closure__", None)):
            found += weights(v)
        elif isinstance(v, dict):
            found += [q for q in v.values() if torch.is_tensor(q) and q.ndim > 1]
    return found


@torch.no_grad()
def together(names):
    """several conditions at once, laid over the images in the size of the network"""
    draw.manual_seed(0)
    out = []
    for i in range(0, len(x), a.batch):
        t = resize(to_tensor(x[i : i + a.batch], device), side)
        for name in names:
            kind, strength = name.split()
            view = VIEWS[kind][0]
            if kind == "window":
                t = view(t, float(strength), patch)
            else:
                t = view(t, float(strength), draw) if kind == "noise" else view(t, float(strength))
        v, parts = f(t)
        out.append(v)
    return torch.cat(out).double(), parts


@torch.no_grad()
def features(kind=None, strength=None):
    draw.manual_seed(1)
    out = []
    for i in range(0, len(x), a.batch):
        t = to_tensor(x[i : i + a.batch], device)
        t = resize(resize(t, 128), 256) if a.even else t
        if kind in VIEWS and kind != "window":
            view = VIEWS[kind][0]
            t = view(t, strength, draw) if kind in ("noise", "hidden") else view(t, strength)
        t = resize(t, side)
        if kind == "window":
            t = VIEWS["window"][0](t, strength, patch, 75 if a.net.startswith("inception") else 32)
        v, parts = f(t)
        out.append(v)
    return torch.cat(out).double(), parts


def tables(name, v, parts, out):
    ends = np.cumsum([0, *parts])
    layers = {str(l + 1): slice(int(ends[l]), int(ends[l + 1])) for l in range(len(parts))} | {"all": slice(0, int(ends[-1]))}
    tell = tied if one else separations
    for layer, c in layers.items():
        q = components(v[:, c], a.k)
        out[f"{name}|{layer}"] = tell(q, groups).cpu().numpy()
        if one:
            out[f"accuracy {name}|{layer}"] = np.array(reader(q, groups))
        if name == "normal":
            for m in (8, 16, 32, 64, 128, 256, 512):
                if m < c.stop - c.start:
                    pick = [torch.randperm(c.stop - c.start, device=device, generator=draw)[:m] for _ in range(5)]
                    out[f"channels {m}|{layer}"] = np.mean([tell(components(v[:, c][:, i], a.k), groups).cpu().numpy() for i in pick], 0)


if hasattr(f, "settle"):  # batch normalization of a network before learning: its statistics come from photographs
    photographs = np.load(f"{os.environ.get('IMAGES', 'images')}/imagenet_train.npy", mmap_mode="r")
    for i in np.array_split(drawn(len(photographs), 1000, 2), 20):
        f.settle(resize(to_tensor(photographs[i], device), side))
    f.settle(None)

out = {}
if a.two:
    five = [c for c in ("grey 1", "blur 2", "contrast 0.1", "noise 0.2", "window 0.5") if not (fixed and c.startswith("window"))]
    tables("normal", *together([]), out)
    for names in [(c,) for c in five] + list(itertools.combinations(five, 2)):
        tables(" + ".join(names), *together(names), out)
        print(a.net, a.family, names, flush=True)
else:
    tables("normal", *features(), out)
if not a.normal and not a.two:
    for kind, (_, strengths) in VIEWS.items():
        if kind == "window" and fixed:
            continue
        for s in strengths:
            tables(f"{kind} {s}", *features(kind, s), out)
            print(a.net, a.family, kind, s, flush=True)
    w = weights(f.run)
    kept = [q.clone() for q in w]
    for s in WEIGHTS:
        draw.manual_seed(1)
        for q, k in zip(w, kept):
            q.copy_(k + s * k.float().std() * torch.randn(k.shape, device=device, generator=draw).to(k.dtype))
        tables(f"weights {s}", *features(), out)
    for q, k in zip(w, kept):
        q.copy_(k)
os.makedirs("results/tables", exist_ok=True)
np.savez(f"results/tables/{a.family}_{a.net}{'_two' if a.two else '_even' if a.even else ''}.npz", **out)
