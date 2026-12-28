"""Tables of d'^2 for every state of a network that learns (Section 6).

    python scripts/checkpoints.py names                  ->  results/learning/names.npz
    python scripts/checkpoints.py names --see 32         the pictures reduced to 32 x 32 are shown (Appendix C.11)   ->  results/learning/names_see32.npz
    python scripts/checkpoints.py hand                   the four eyes made by hand (fog/eyes.py), each alone (Appendix B.7)   ->  results/learning/hand.npz

Keys: "<epoch>|<stage>|<family>" (or "<eye>|<family>").  The dishes: the first 60 kinds."""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.dprime import components, separations, tied  # noqa: E402
from fog.eyes import EYES  # noqa: E402
from fog.groups import family, to_tensor  # noqa: E402
from fog.resnet import ResNet, reduced  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run")
p.add_argument("--see", type=int, default=0)
a = p.parse_args()
device, run, out = torch.device("cuda"), a.run, {}
families = {}
for name in ("worlds", "kinds", "patterns", "breeds", "dishes"):
    x, groups, one = family(name, 500)
    groups = groups[:60]
    x = [F.interpolate(to_tensor(b, device), size=128, mode="bicubic", antialias=True).half().cpu() for b in np.array_split(x[: groups[-1].stop], groups[-1].stop // 200)]
    families[name] = (torch.cat(x), groups, one)
if run == "hand":
    for name, (x, groups, one) in families.items():
        x = [F.interpolate(b.to(device).float(), size=112, mode="bilinear", antialias=True, align_corners=False) for b in x.split(200)]
        for eye, f in EYES.items():
            out[f"{eye}|{name}"] = (tied if one else separations)(components(torch.cat([f(b) for b in x]).double()), groups).cpu().numpy()
for file in sorted(glob.glob(f"nets/{run}/*.pt"), key=lambda f: float(os.path.basename(f)[:-3])):
    epoch, state = os.path.basename(file)[:-3], torch.load(file, map_location="cpu")
    net = ResNet().to(device)
    net.load_state_dict(state["net"])
    see = lambda b: reduced(b.to(device).float(), a.see or state["pixels"])  # noqa: E731
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        if float(epoch) == 0:  # the statistics of the batch normalization have to come from pictures
            for m in net.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.momentum = None
                    m.reset_running_stats()
            x = families["worlds"][0]
            for _ in range(10):
                net(see(x[torch.randperm(len(x))[:200]]))
        net.eval()
        for name, (x, groups, one) in families.items():
            maps = [[h.float().mean((2, 3)) for h in net.maps(see(b))] for b in x.split(200)]
            for stage in range(4):
                q = components(torch.cat([m[stage] for m in maps]).double())
                out[f"{epoch}|{stage + 1}|{name}"] = (tied if one else separations)(q, groups).cpu().numpy()
    print(run, epoch, flush=True)
os.makedirs("results/learning", exist_ok=True)
np.savez(f"results/learning/{run}{f'_see{a.see}' if a.see else ''}.npz", **out)
