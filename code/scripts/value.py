"""How much does a frozen eye know about the answer of a question?  (Section 6.2, Appendix B.7)

    python scripts/value.py self --rounds 0.00 1.00 10.00 60.00 --questions names names_10 turned      ->  results/value/self.npz
    python scripts/value.py self --rounds 0.00 60.00 --questions names --take 10000                    the head learns from 9,000 pictures   ->  self_take10000.npz
    python scripts/value.py hand --questions names blur                                                the four eyes made by hand (fog/eyes.py), each alone   ->  hand.npz

The network nets/<run>/<round>.pt is not changed. Only the head of the question is taught, with 90,000 pictures (two crops of each); 10,000 others judge it.
Keys: "<round>|<question>" (or "<eye>|<question>"): loss, loss without looking at the picture, share of right answers.  An eye knows (loss without looking - loss) nats about the answer; for the untrained network this is I_0.
results/value.npz holds all these files: "<run>|<pictures>|<round>|<question>";  the four eyes are in results/hand.npz."""

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.eyes import EYES  # noqa: E402
from fog.questions import QUESTIONS, SIDE, STRIPES, Question, crop, data  # noqa: E402
from fog.reader import linear, split  # noqa: E402
from fog.resnet import ResNet  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run")
p.add_argument("--rounds", nargs="+", default=[])
p.add_argument("--questions", nargs="+", default=QUESTIONS, choices=QUESTIONS)
p.add_argument("--take", type=int, default=0)
a = p.parse_args()

device = torch.device("cuda")
X = data("pictures")
N = len(X)
teach, judge = split(N, a.take, device)


def pictures(i):
    return torch.from_numpy(np.array(X[i])).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1


@torch.no_grad()
def features(see, question):
    """two views of every picture -> [2, N, D], answers [2, N] or None;  see: pictures [n, 3, H, W] -> [n, D]"""
    v, y = [], []
    for view in range(1 if question.pair else 2):
        torch.manual_seed(100 + view)
        for i in range(0, N, 500):
            x, answer = question.show(pictures(slice(i, i + 500)), torch.arange(i, min(i + 500, N), device=device))
            v.append(see(x))
            y.append(answer)
    if question.pair:  # the first halves of the batches are the first crops
        return torch.stack([torch.cat([h[: len(h) // 2] for h in v]), torch.cat([h[len(h) // 2 :] for h in v])]), None
    return torch.stack(torch.cat(v).split(N)), None if question.told else torch.stack(torch.cat(y).split(N))


def by_batches(v, question):
    """the head of "which picture?": batches of 256 pictures"""
    torch.manual_seed(0)
    m, d = v.mean((0, 1)), v.std((0, 1)).clamp_min(1e-6)
    v = (v - m) / d
    own, other = torch.nonzero(teach)[:, 0], torch.nonzero(judge)[:, 0]
    steps, penalty = (4000, 0.1) if question.told else (3000, 0.01)
    opt = torch.optim.AdamW(question.head.parameters(), 2e-3, weight_decay=penalty)
    seen = lambda i, view: (v[view, i], question.answers[i]) if question.told else (torch.cat([v[0, i], v[1, i]]), None)  # noqa: E731
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * k / steps))
        loss, _ = question.judge(*seen(own[torch.randint(0, len(own), (256,), device=device)], k % 2))
        opt.zero_grad()
        loss.backward()
        opt.step()
    question.eval()
    with torch.no_grad():
        r = [question.judge(*seen(i, view)) for view in range(2 if question.told else 1) for i in other[: len(other) // 256 * 256].split(256)]
    return float(np.mean([float(q[0]) for q in r])), math.log(256 if question.told else 511), float(np.mean([float(q[1]) for q in r]))


def ask(see, dim, tag):
    """all questions to one eye"""
    seen_before = {}
    for name in a.questions:
        question = Question(name, dim, device)
        own = question.answers is not None and not question.told and name not in STRIPES  # the same views serve all questions whose answers belong to the pictures
        if own or question.told:
            if "views" not in seen_before:
                seen_before["views"] = features(see, question)[0]
            v, y = seen_before["views"], None if question.told else question.answers.expand(2, N)
        else:
            v, y = features(see, question)
        r = by_batches(v, question) if question.pair or question.told else linear(v, y, question.count, teach, judge, bool(a.take))
        out[f"{tag}|{name}"] = np.array(r)
        print(f"{a.run} {tag} {name}: knows {r[1] - r[0]:.3f} of {r[1]:.3f} nats, {r[2]:.1%} right", flush=True)


out = {}
if a.run == "hand":
    for name, eye in EYES.items():
        ask(eye, eye(torch.zeros(1, 3, SIDE, SIDE, device=device)).shape[1], name)
for epoch in a.rounds:
    net = ResNet().to(device, memory_format=torch.channels_last)
    net.load_state_dict(torch.load(f"nets/{a.run}/{epoch}.pt", map_location="cpu")["net"])
    if float(epoch) == 0:  # the statistics of the batch normalization have to come from pictures
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = None
                m.reset_running_stats()
        with torch.no_grad():
            for _ in range(20):
                net(crop(pictures(np.random.RandomState(_).randint(0, N, 200)), 0.25))
    net.eval()

    def see(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return net(x.to(memory_format=torch.channels_last)).float().mean((2, 3))  # noqa: B023

    ask(see, net.dim, epoch)
os.makedirs("results/value", exist_ok=True)
np.savez(f"results/value/{a.run}{f'_take{a.take}' if a.take else ''}.npz", **out)
