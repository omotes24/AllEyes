"""What does an untrained public network know about the answers of the questions about names?  (Appendix C.12)

    python scripts/value_public.py vgg0 inception0        ->  results/value_public/<network>.npz   "<layer>|<question>": loss, loss without looking, share of right answers

$LEARN/pictures_256.npy: the pictures of pictures.npy at 256 pixels (scripts/labels.py <folder> --large).  27,000 pictures, two crops of each, teach the head; 5,000 others judge it."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.groups import drawn  # noqa: E402
from fog.networks import network  # noqa: E402
from fog.questions import Question, crop, data  # noqa: E402
from fog.reader import linear, split  # noqa: E402

device = torch.device("cuda")
X = data("pictures_256")
teach, judge = split(len(X), 30000, device)
judge[torch.nonzero(judge)[5000:, 0]] = False
used = torch.nonzero(teach | judge)[:, 0]
teach, judge, at = teach[used], judge[used], used.cpu().numpy()


def pictures(i):
    return torch.from_numpy(np.array(X[i])).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


os.makedirs("results/value_public", exist_ok=True)
for name in sys.argv[1:]:
    f, side = network(name, device)
    if hasattr(f, "settle"):  # batch normalization of a network before learning: its statistics come from photographs
        for i in np.array_split(drawn(len(X), 1000, 2), 20):
            f.settle(F.interpolate(pictures(i), size=side, mode="bicubic", antialias=True))
        f.settle(None)
    v, out = [], {}
    with torch.no_grad():
        for view in range(2):
            torch.manual_seed(100 + view)
            for i in range(0, len(at), 48):
                h, sizes = f(crop(pictures(at[i : i + 48]), 0.25, size=side))
                v.append(h.float().cpu())
    v = torch.stack(torch.cat(v).split(len(at)))
    ends = np.cumsum([0, *sizes])
    for layer in range(len(sizes)):
        z = v[:, :, int(ends[layer]) : int(ends[layer + 1])].to(device)
        for q in ("names", "names_100", "names_10", "meaning_10", "meaning_2"):
            question = Question(q, 1, device)
            out[f"{layer + 1}|{q}"] = np.array(linear(z, question.answers[used].expand(2, len(used)), question.count, teach, judge, True))
        print(name, layer + 1, {k.split("|")[1]: round(float(r[1] - r[0]), 3) for k, r in out.items() if k.startswith(f"{layer + 1}|")}, flush=True)
    np.savez(f"results/value_public/{name}.npz", **out)
