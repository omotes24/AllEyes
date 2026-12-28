"""What a network is taught (Section 5.1, Appendix B.5).

    names     which of the 1,000 classes of ImageNet?
    self      do the two crops come from the same picture?      no labels (Chen et al., 2020)
    random    every picture has a label drawn at random, the same during the whole training"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE, TAU = 112, 0.2
GREY = (0.299, 0.587, 0.114)


def crop(x, least, size=SIDE):
    """a random part of the pictures (share of the area: least to 1, sides 3/4 to 4/3), mirrored with probability 1/2"""
    n, device = len(x), x.device
    u = lambda lo, hi: torch.empty(n, device=device).uniform_(lo, hi)  # noqa: E731
    area, ratio = u(least, 1), torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    t = torch.zeros(n, 2, 3, device=device)
    t[:, 0, 2], t[:, 1, 2] = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h)
    t[:, 0, 0], t[:, 1, 1] = w * torch.where(u(0, 1) < 0.5, -1.0, 1.0), h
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


class Question(nn.Module):
    def __init__(self, name, dim, count=1000):
        super().__init__()
        self.pair = name == "self"
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, 128)) if self.pair else nn.Linear(dim, count)

    def show(self, x):
        """pictures [n, 3, H, W] in [-1, 1]  ->  what the network sees"""
        return torch.cat([colours(crop(x, 0.2)) for _ in range(2)]) if self.pair else crop(x, 0.25)

    def forward(self, maps, label):
        """loss in nats, share of right answers"""
        o = self.head(maps.mean((2, 3))).float()
        if self.pair:  # first all first crops, then all second crops
            z = F.normalize(o, dim=1)
            o = (z @ z.T / TAU).fill_diagonal_(-1e4)
            label = torch.arange(len(z), device=o.device).roll(len(z) // 2)
        return F.cross_entropy(o, label), (o.argmax(1) == label).float().mean()
