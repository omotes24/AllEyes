"""A small ResNet whose four stages can be read (He et al., 2016)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.a, self.b = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.n1, self.n2 = nn.BatchNorm2d(o), nn.BatchNorm2d(o)
        self.c = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o)) if stride > 1 or i != o else nn.Identity()
        nn.init.zeros_(self.n2.weight)

    def forward(self, x):
        return F.relu(self.n2(self.b(F.relu(self.n1(self.a(x))))) + self.c(x))


class ResNet(nn.Module):
    def __init__(self, width=64, blocks=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 7, 2, 3, bias=False), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(3, 2, 1))
        i, stages = width, []
        for k, b in enumerate(blocks):
            o = width * 2**k
            stages.append(nn.Sequential(*[Block(i if j == 0 else o, o, 2 if (j == 0 and k > 0) else 1) for j in range(b)]))
            i = o
        self.stages, self.dim = nn.ModuleList(stages), i
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def maps(self, x):
        h, out = self.stem(x), []
        for stage in self.stages:
            h = stage(h)
            out.append(h)
        return out

    def forward(self, x):
        return self.maps(x)[-1]


def own(file, device, photographs=None):
    """a network of ours, nets/<run>/<age>.pt  ->  f(x) -> features of the four stages [n, 960] and their sizes, side of the pictures"""
    net = ResNet().to(device, memory_format=torch.channels_last)
    net.load_state_dict(torch.load(file, map_location="cpu")["net"])
    if file.endswith(("/0.00.pt", "/0.pt")):  # before learning: the statistics of the batch normalization come from photographs
        for m in net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = None
                m.reset_running_stats()
        x = photographs(1000)
        net.train()
        with torch.no_grad():
            for i in range(0, len(x), 100):
                net(F.interpolate(torch.from_numpy(x[i : i + 100]).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1, size=128, mode="bicubic", antialias=True))
    net.eval()

    @torch.no_grad()
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16):
            h = [q.float().mean((2, 3)) for q in net.maps(x.to(memory_format=torch.channels_last))]
        return torch.cat(h, 1), [q.shape[1] for q in h]

    f.net = net
    return f, 128
