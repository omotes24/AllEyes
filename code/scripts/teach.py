"""A ResNet-18 learns; it is saved on the way (Section 5.1, Appendix B.5).

    python scripts/teach.py names                                      1,000 classes, 100,000 pictures, 60 rounds
    python scripts/teach.py self --lr 0.12                             without labels
    python scripts/teach.py random                                     labels drawn at random
    python scripts/teach.py names --files 1 --take 1000 --rounds 20    1,000 pictures, as many pictures shown as in 20 rounds of 100,000
    python scripts/teach.py names --files 63 --rounds 204.8            all pictures of ImageNet, 20.48 million pictures shown

$LEARN: made by data_prep/imagenet.py.  A round: 100,000 pictures shown.   ->  nets/<run>/<round>.pt"""

import argparse
import math
import os
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from road.questions import Question  # noqa: E402
from road.resnet import ResNet  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("question", choices=["names", "self", "random"])
p.add_argument("--run", default="", help="name of the run")
p.add_argument("--files", type=int, default=5, help="files of 20,000 pictures")
p.add_argument("--take", type=int, default=0, help="only so many pictures of the files (they stay on the card)")
p.add_argument("--rounds", type=float, default=60)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--save", default="0,0.1,0.3,1,3,10,20,40", help="rounds")
a = p.parse_args()

device, folder, t0 = torch.device("cuda"), os.environ.get("LEARN", "learn"), time.time()
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
run = a.run or f"{a.question}_{a.take or a.files * 20000}"
os.makedirs(f"nets/{run}", exist_ok=True)
labels = [np.load(f"{folder}/y_{i:02d}.npy").astype(np.int64) for i in range(a.files)]
if a.question == "random":
    labels = [np.random.RandomState(i).randint(0, 1000, len(y)) for i, y in enumerate(labels)]


def onto(numbers, place):
    """the pictures of some files, written to the same place of the card every time"""
    at, y = 0, []
    for i in numbers:
        x = np.memmap(f"{folder}/x_{i:02d}.raw", np.uint8, "r").reshape(-1, 128, 128, 3)
        for j in range(0, len(x), 4000):
            place[at + j : at + min(j + 4000, len(x))] = torch.from_numpy(np.array(x[j : j + 4000])).to(device)
        at += len(x)
        y.append(labels[i])
    return place[:at], torch.from_numpy(np.concatenate(y)).to(device)


def groups():
    """all pictures at once if there are few of them; else one file after the other, in a new order in every round, the next one read ahead"""
    if a.files <= 5:
        x, y = onto(range(a.files), torch.empty((sum(map(len, labels)), 128, 128, 3), dtype=torch.uint8, device=device))
        if a.take:
            keep = torch.from_numpy(np.sort(np.random.RandomState(7).permutation(len(x))[: a.take])).to(device)
            x, y = x[keep].clone(), y[keep]
        while True:
            yield x, y
    order, ready, free, box = np.random.RandomState(11), threading.Semaphore(0), threading.Semaphore(1), []

    def ahead():
        while True:
            for i in order.permutation(a.files):
                with open(f"{folder}/x_{i:02d}.raw", "rb", buffering=0) as f:
                    while f.read(1 << 24):
                        pass
                free.acquire()
                box.append(i)
                ready.release()

    threading.Thread(target=ahead, daemon=True).start()
    place = torch.empty((max(map(len, labels)), 128, 128, 3), dtype=torch.uint8, device=device)
    while True:
        ready.acquire()
        i = box.pop()
        free.release()
        yield onto([i], place)


def batches():
    for x, y in groups():
        for i in torch.randperm(len(x), device=device).split(a.batch):
            if len(i) == a.batch:
                yield x[i].permute(0, 3, 1, 2).float() / 127.5 - 1, y[i]


net = ResNet().to(device, memory_format=torch.channels_last)
question = Question(a.question, net.dim).to(device)
weights = [q for m in (net, question) for q in m.parameters()]
opt = torch.optim.SGD([{"params": [q for q in weights if q.ndim > 1], "weight_decay": a.wd}, {"params": [q for q in weights if q.ndim <= 1], "weight_decay": 0}], lr=a.lr, momentum=0.9, nesterov=True)
scaler, steps = torch.amp.GradScaler("cuda"), int(a.rounds * 1e5 / a.batch)
marks = {int(float(r) * 1e5 / a.batch): float(r) for r in a.save.split(",") if float(r) < a.rounds} | {steps: a.rounds}


def save(k):
    torch.save({"net": net.state_dict(), "round": marks[k]}, f"nets/{run}/{marks[k]:.2f}.pt")


if 0 in marks:
    save(0)
net.train()
seen, losses = batches(), []
for k in range(1, steps + 1):
    x, y = next(seen)
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, k / (0.05 * steps + 1)) * 0.5 * (1 + math.cos(math.pi * k / steps))
    with torch.autocast("cuda", dtype=torch.float16):
        maps = net(question.show(x).to(memory_format=torch.channels_last))
        loss, right = question(maps, y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    if k % 500 == 0:
        print(f"{run} round {k * a.batch / 1e5:.1f} loss {float(loss):.3f} right {float(right):.3f} {k * a.batch / (time.time() - t0):.0f} pictures/s", flush=True)
    if k in marks:
        save(k)
print("done", run, f"{time.time() - t0:.0f}s", flush=True)
