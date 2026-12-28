"""Eyes that see one aspect only, and all their unions (Section 5.2, Appendix C.7).      python scripts/aspects.py      ->  results/aspects.npz

Keys: "<family>|<aspects>": 150 principal components, as for the networks;  "<family>|<aspects>|full": all components, to add up the evidence."""

import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.dprime import components, separations, tied  # noqa: E402
from fog.eyes import EYES  # noqa: E402
from fog.groups import family, to_tensor  # noqa: E402

device, out = torch.device("cuda" if torch.cuda.is_available() else "cpu"), {}
for name in ("worlds", "kinds", "patterns", "breeds", "dishes"):
    x, groups, one = family(name)
    tell, seen = tied if one else separations, {k: [] for k in EYES}
    with torch.no_grad():
        for i in range(0, groups[-1].stop, 200):
            b = to_tensor(x[i : min(i + 200, groups[-1].stop)], device)
            for k, eye in EYES.items():
                seen[k].append(eye(b))
    seen = {k: torch.cat(v).double() for k, v in seen.items()}
    seen = {k: ((v - v.mean(0)) / v.std(0))[:, v.std(0) > 1e-6 * v.std(0).max()] for k, v in seen.items()}
    for n in range(1, 5):
        for q in itertools.combinations(EYES, n):
            v = torch.cat([seen[k] for k in q], 1)
            for tag, k in (("", 150), ("|full", 600)):
                t = tell(components(v, k), groups).cpu().numpy()
                out[f"{name}|{'+'.join(q)}{tag}"] = t[np.triu_indices(len(t), 1)].astype(np.float32)
    print(name, flush=True)
os.makedirs("results", exist_ok=True)
np.savez_compressed("results/aspects.npz", **out)
