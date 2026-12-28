"""A ResNet-18 learns with one question; it is saved on the way (Section 6, Appendix B.6).

    python scripts/learn.py names                                which of 1,000 names?   (60 rounds, as in Section 6.1)
    python scripts/learn.py self --lr 0.12                       do the two crops come from the same picture?
    python scripts/learn.py mixed_10 --rounds 20 --save 0        20 rounds, as in Section 6.2;  all questions: fog/questions.py
    python scripts/learn.py names --rounds 20 --take 1000        from 1,000 pictures, which are seen 100 times as often   (Section 6.3, Appendix C.11)
    python scripts/learn.py names --pixels 32                    from pictures reduced to 32 x 32   (Appendix C.11)

$LEARN: made by scripts/labels.py    ->  nets/<run>/<round>.pt, and the share of right answers"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.questions import QUESTIONS, SIDE, Question, data  # noqa: E402
from fog.resnet import ResNet, reduced  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("question", choices=QUESTIONS)
p.add_argument("--run", default="", help="name of the run")
p.add_argument("--pixels", type=int, default=0)
p.add_argument("--take", type=int, default=0)
p.add_argument("--rounds", type=float, default=60)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--save", default="0,0.1,0.3,1,3,10,20,40")
a = p.parse_args()

device = torch.device("cuda")
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
run = a.run or a.question + "".join(f"_{k}{v}" for k, v in (("pixels", a.pixels), ("take", a.take)) if v)
os.makedirs(f"nets/{run}", exist_ok=True)
X = data("pictures")
N = len(X)  # a round: as many pictures as there are in the array
used = torch.from_numpy(np.sort(np.random.RandomState(7).permutation(N)[: a.take or N])).to(device)
net = ResNet().to(device, memory_format=torch.channels_last)
question = Question(a.question, net.dim, device)


def pictures(i):
    x = torch.from_numpy(X[i.cpu().numpy()]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
    return reduced(x, a.pixels)


def seen(x):
    return net(x.to(memory_format=torch.channels_last))


@torch.no_grad()
def right():
    """share of right answers for 10,000 of the pictures;  where the answer belongs to the picture itself, the whole picture is shown"""
    net.eval(), question.eval()
    r = []
    for i in used[torch.randperm(len(used), device=device)[:10240]].split(256):
        i = i.sort()[0]
        x, answer = question.show(pictures(i), i)
        if question.answers is not None:
            x = F.interpolate(pictures(i), size=SIDE, mode="bilinear", align_corners=False)
        r.append(float(question.judge(seen(x), answer)[1]))
    return np.mean(r)


def save(k):
    net.eval()
    torch.save({"net": net.state_dict(), "pixels": a.pixels, "epoch": k * a.batch / N}, f"nets/{run}/{k * a.batch / N:.2f}.pt")
    net.train()


weights = [q for m in (net, question) for q in m.parameters()]
groups = [{"params": [q for q in weights if q.ndim > 1], "weight_decay": a.wd}, {"params": [q for q in weights if q.ndim <= 1], "weight_decay": 0}]
opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True)
scaler, steps, t0 = torch.amp.GradScaler("cuda"), int(a.rounds * N / a.batch), time.time()
marks = {int(float(e) * N / a.batch) for e in a.save.split(",") if float(e) <= a.rounds} | {steps}
if 0 in marks:
    save(0)
order, at = torch.randperm(len(used), device=device), 0
for k in range(1, steps + 1):
    if at + a.batch > len(used):
        order, at = torch.randperm(len(used), device=device), 0
    i = used[order[at : at + a.batch]].sort()[0]
    at += a.batch
    x, answer = question.show(pictures(i), i)
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, k / (0.05 * steps + 1)) * 0.5 * (1 + math.cos(math.pi * k / steps))
    with torch.autocast("cuda", dtype=torch.float16):
        loss, _ = question.judge(seen(x), answer)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    if k % 500 == 0:
        print(f"{run} round {k * a.batch / N:.1f} loss {float(loss):.3f} {k * a.batch / (time.time() - t0):.0f} pictures/s", flush=True)
    if k in marks:
        save(k)
print(f"{run} right answers: {right():.1%}")
