"""Tables of the public networks (Sections 3 to 5).

    python scripts/see.py vgg inception dino clip vgg0 inception0 clip0            365 kinds of places, whole pictures    -> results/tables/places_vgg.npz ...
    python scripts/see.py vgg --more                                               also other measures of the distance (Appendix C.2)
    python scripts/see.py vgg --damage "hidden 0.75" "blur 4" "weights 0.4"        degraded pictures, damaged weights     -> results/tables/places_vgg@hidden_0.75.npz ...
    python scripts/see.py vgg --family breeds                                      another set of pictures
    python scripts/see.py nets/names/60.00.pt --damage "" "hidden 0.75"            a network of our own, made by scripts/teach.py    -> results/tables/places_names_60.00.npz ...
    python scripts/see.py iddpm64 iddpm64_out                                      a generative network: from the picture to the middle, and back to the picture
    python scripts/see.py colour texture layout outline                            eyes made by hand that use one cue only (Section 4.3)

Keys: "<layer>", the layers counted from the first one that is read: d'^2 of the pairs i < j;  "<layer>|half1", "<layer>|half2": the same from separate halves of the pictures."""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from road.damage import damaged_weights, degraded  # noqa: E402
from road.measure import tables  # noqa: E402
from road.networks import network, weights  # noqa: E402
from road.pictures import FAMILIES, family, photographs, resize, to_tensor  # noqa: E402
from road.resnet import own  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("nets", nargs="+")
p.add_argument("--family", default="places", choices=FAMILIES)
p.add_argument("--damage", nargs="*", default=[""])
p.add_argument("--more", action="store_true")
p.add_argument("--batch", type=int, default=32)
p.add_argument("--out", default="results/tables")
a = p.parse_args()
device, draw = torch.device("cuda"), torch.Generator("cuda")
x, groups = family(a.family)
os.makedirs(a.out, exist_ok=True)


@torch.no_grad()
def features(f, side, damage):
    out = []
    for i in range(0, len(x), a.batch):
        v, parts = f(resize(degraded(to_tensor(x[i : i + a.batch], device), damage, draw), side))
        out.append(v)
    return torch.cat(out), parts


for name in a.nets:
    ours = name.endswith(".pt")
    f, side = own(name, device, photographs) if ours else network(name, device)
    name = "_".join(name[:-3].split(os.sep)[-2:]) if ours else name
    if hasattr(f, "settle"):  # batch normalization before learning: its statistics come from photographs
        for q in np.array_split(photographs(), 20):
            f.settle(resize(to_tensor(q, device), side))
        f.settle(None)
    for damage in a.damage:
        draw.manual_seed(1)
        if damage.startswith("weights"):
            with torch.no_grad(), damaged_weights(weights(f.net if ours else f.run), float(damage.split()[1]), draw):
                v, parts = features(f, side, damage)
        else:
            v, parts = features(f, side, damage)
        path = f"{a.out}/{a.family}_{name}{'@' + damage.replace(' ', '_') if damage else ''}.npz"
        np.savez(path, **tables(v, parts, groups, more=a.more, one=a.family != "worlds"))
        print(path, flush=True)
    del f
    torch.cuda.empty_cache()
