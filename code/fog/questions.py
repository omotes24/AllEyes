"""The questions that a network can be asked about 100,000 photographs (the learning tasks of Section 6, Appendix B.6).

    names                   which of 1,000 names?
    names_100, names_10     names of similar meaning joined into 100 or 10
    mixed_100, mixed_10     the same 1,000 names thrown into 100 or 10 groups at random
    noisy_30, _50, _80      names, 30, 50 or 80 per cent of the pictures get a name drawn at random
    random                  every picture gets a name drawn at random
    animal                  is it an animal?                                              (398 of the 1,000 names)
    meaning_2 ... _10000    which of 2, 10, 100, 1,000 or 10,000 groups of similar meaning?   (k-means of DINOv2)
    looks, looks_10         which of 1,000 or 10 groups that look alike?                 (k-means of the pixels)
    turned                  by which quarter was the picture turned?
    part                    which of its nine parts is shown?
    self                    do the two crops come from the same picture?
    near                    the same, the crops hardly differ
    other                   which of the pictures does another eye (DINOv2) see like this?
    tint, tint_weak         which of 1,000 tints was laid over the picture?               (weak: 0.3 times as strong)
    blur, blur_weak         which of eight blurs?                                         (weak: 0.3 times as wide)
    noise                   which of eight strengths of noise, 0 to 0.05?
    stripes                 which of 100 patterns of stripes was laid over the picture?   (amplitude 0.05)
    blurred                 was the picture blurred (0.5 pixels) or not?
    lighter                 were all values raised or lowered by 0.1?
    names_100_stripes       names_100, and every name brings its own stripes: a planted shortcut
    names_100_faint         the same, stripes of amplitude 0.02

    q = Question(name, dim, device)          dim: number of features that the head reads
    x, answer = q.show(pictures, index)      what the network sees, and what it should answer
    loss, right = q.judge(features, answer)  features [n, dim] or [n, dim, H, W]"""

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE, TAU = 112, 0.2
GREY = (0.299, 0.587, 0.114)
QUESTIONS = "names names_100 names_10 mixed_100 mixed_10 noisy_30 noisy_50 noisy_80 random animal meaning_2 meaning_10 meaning_100 meaning_1000 meaning_10000 looks looks_10 turned part self near other tint tint_weak blur blur_weak noise stripes blurred lighter names_100_stripes names_100_faint".split()
STRIPES = {"stripes": 0.05, "names_100_stripes": 0.05, "names_100_faint": 0.02}


def data(name):
    return np.load(f"{os.environ.get('LEARN', 'learn')}/{name}.npy", mmap_mode="r" if name.startswith("pictures") else None)


def crop(x, least, part=None, size=SIDE):
    """a random part of the pictures (share of the area: least to 1, sides 3/4 to 4/3), mirrored with probability 1/2;  part: one of the nine parts, not mirrored"""
    n, device = len(x), x.device
    u = lambda lo, hi: torch.empty(n, device=device).uniform_(lo, hi)  # noqa: E731
    area, ratio = u(least, 1), torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    cx, cy, side = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h), torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    if part is not None:
        w = h = torch.full((n,), 0.36, device=device)
        cx, cy, side = (part % 3 - 1) * 0.6 + u(-0.04, 0.04), (part // 3 - 1) * 0.6 + u(-0.04, 0.04), 1
    t = torch.zeros(n, 2, 3, device=device)
    t[:, 0, 0], t[:, 1, 1], t[:, 0, 2], t[:, 1, 2] = w * side, h, cx, cy
    return F.grid_sample(x, F.affine_grid(t, (n, 3, size, size), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)


def colours(x):
    """brightness, contrast and saturation change; one picture in five loses its colours"""
    u = lambda lo, hi: torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(lo, hi)  # noqa: E731
    x = (x + 1) / 2 * u(0.6, 1.4)
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * u(0.6, 1.4) + m
    grey = (x * torch.tensor(GREY, device=x.device)[None, :, None, None]).sum(1, keepdim=True)
    s = torch.where(u(0, 1) < 0.2, torch.zeros(1, device=x.device), u(0.6, 1.4))
    return ((x - grey) * s + grey).clamp(0, 1) * 2 - 1


def blurred(x, k, times=1):
    """k = 0: not at all;  k = 1 ... 7: width 0.35 * 1.4^k * times pixels"""
    out = x.clone()
    for j in range(1, 8):
        i = torch.nonzero(k == j)[:, 0]
        if len(i):
            s = 0.35 * 1.4**j * times
            r = int(3 * s + 1)
            w = torch.exp(-(torch.arange(-r, r + 1, device=x.device).float() ** 2) / 2 / s**2)
            w = (w / w.sum()).expand(3, 1, -1)
            out[i] = F.conv2d(F.conv2d(F.pad(x[i], (r, r, r, r), mode="reflect"), w[:, :, None], groups=3), w[..., None], groups=3)
    return out


def striped(x, k, amplitude):
    """one of 100 patterns of stripes (10 widths from 2.4 to 8.3 pixels, 10 directions), its phase drawn at random"""
    n, size, device = len(x), x.shape[-1], x.device
    f = 0.12 + (0.42 - 0.12) / 9 * (k // 10).float()  # cycles per pixel
    angle = math.pi / 10 * (k % 10).float()
    down, along = torch.meshgrid(torch.arange(size, device=device).float(), torch.arange(size, device=device).float(), indexing="ij")
    wave = (f * torch.cos(angle))[:, None, None] * along + (f * torch.sin(angle))[:, None, None] * down
    return x + amplitude * torch.cos(2 * math.pi * (wave + torch.rand(n, device=device)[:, None, None]))[:, None]


def turned(x, k):
    x = torch.where((k >= 2)[:, None, None, None], torch.rot90(x, 2, (2, 3)), x)
    return torch.where((k % 2 == 1)[:, None, None, None], torch.rot90(x, 1, (2, 3)), x)


class Question(nn.Module):
    def __init__(self, name, dim, device, hidden=None):
        super().__init__()
        assert name in QUESTIONS, name
        self.name, self.pair, self.told, self.device = name, name in ("self", "near"), name == "other", device
        fixed = lambda seed: torch.Generator(device).manual_seed(seed)  # noqa: E731
        self.answers, kind, _, number = None, *name.partition("_")
        self.count = {"turned": 4, "part": 9, "blur": 8, "blur_weak": 8, "noise": 8, "tint": 1000, "tint_weak": 1000, "stripes": 100, "blurred": 2, "lighter": 2}.get(name, 0)
        self.tints = torch.rand(1000, 6, device=device, generator=fixed(2)) * 0.6 - 0.3  # gain and offset of the three colours
        if self.told:
            f = torch.from_numpy(np.asarray(data("dino"))).to(device).float()
            self.answers = F.normalize(f - f.mean(0), dim=1)
            self.count = self.answers.shape[1]
        elif not self.count and not self.pair:
            own = data({"names": "names_100" if name in STRIPES else name, "meaning": name, "looks": name}.get(kind, "names"))
            y = torch.from_numpy(np.asarray(own)).long().to(device)
            chance = torch.randint(0, 1000, (len(y),), device=device, generator=fixed(1))
            if kind == "random":
                y = chance
            elif kind == "noisy":
                y = torch.where(torch.rand(len(y), device=device, generator=fixed(4)) < int(number) / 100, chance, y)
            elif kind == "animal":
                y = (y < 398).long()
            elif kind == "mixed":
                y = (torch.randperm(1000, device=device, generator=fixed(3)) % int(number))[y]
            self.answers, self.count = y, int(y.max()) + 1
        self.head = (nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, 128)) if self.pair else nn.Linear(dim, self.count)).to(device)

    def show(self, x, index):
        """x: pictures [n, 3, H, W] in [-1, 1]"""
        k = torch.randint(0, max(self.count, 1), (len(x),), device=self.device)
        if self.pair:
            two = [crop(x, 0.8) if self.name == "near" else colours(crop(x, 0.2)) for _ in range(2)]
            return torch.cat(two), None
        if self.name == "part":
            return crop(x, 0.25, k), k
        x = crop(x, 0.25)
        if self.name == "turned":
            return turned(x, k), k
        if self.name in ("blur", "blur_weak"):
            return blurred(x, k, 0.3 if self.name == "blur_weak" else 1), k
        if self.name == "blurred":
            return blurred(x, 7 * k, 0.5 / (0.35 * 1.4**7)), k
        if self.name == "lighter":
            return x + 0.1 * (2 * k - 1)[:, None, None, None], k
        if self.name == "noise":
            return x + 0.05 * (k / 7)[:, None, None, None] * torch.randn_like(x), k
        if self.name in ("tint", "tint_weak"):
            t = self.tints[k] * (0.3 if self.name == "tint_weak" else 1)
            return x * (1 + t[:, :3])[:, :, None, None] + t[:, 3:][:, :, None, None], k
        if self.name in STRIPES:
            k = k if self.answers is None else self.answers[index]
            return striped(x, k, STRIPES[self.name]), k
        return x, self.answers[index]

    def judge(self, h, answer):
        """loss in nats, share of right answers"""
        o = self.head(h.mean((2, 3)) if h.ndim == 4 else h).float()
        if self.pair:  # first all first crops, then all second crops
            z = F.normalize(o, dim=1)
            o = (z @ z.T / TAU).fill_diagonal_(-1e4)
            answer = torch.arange(len(z), device=o.device).roll(len(z) // 2)
        elif self.told:
            o = F.normalize(o, dim=1) @ answer.T / 0.1
            answer = torch.arange(len(o), device=o.device)
        return F.cross_entropy(o, answer), (o.argmax(1) == answer).float().mean()
