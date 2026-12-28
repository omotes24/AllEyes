"""Degraded pictures and damaged weights (Appendix B.6).  x: float [n, 3, H, W] in [-1, 1]"""

import torch
import torch.nn.functional as F


def blur(x, s):
    """Gaussian weights with a standard deviation of s pixels"""
    r = min(int(3 * s + 1), x.shape[-1] // 2 - 1)
    t = torch.arange(-r, r + 1, device=x.device).float()
    w = torch.exp(-t * t / (2 * s * s))
    w = w / w.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), w[None, None, None].expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), w[None, None, :, None].expand(c, 1, -1, 1), groups=c)


def noise(x, s, generator=None):
    return x + s * torch.randn(x.shape, device=x.device, generator=generator)


def contrast(x, c):
    return c * x


def grey(x, _=1):
    return x.mean(1, keepdim=True).expand(-1, 3, -1, -1)


def hidden(x, q, generator=None):
    """squares of 16 x 16 pixels are painted grey with probability q"""
    n = x.shape[-1] // 16
    keep = (torch.rand(len(x), 1, n, n, device=x.device, generator=generator) >= q).float()
    return x * F.interpolate(keep, scale_factor=16, mode="nearest")


def levels(x, n):
    """every colour is rounded to n values"""
    return ((x + 1) / 2 * (n - 1)).round().clamp(0, n - 1) / (n - 1) * 2 - 1


def window(x, q):
    """only the middle, a square with q times the side, not enlarged;  the rest is grey"""
    side = x.shape[-1]
    s = int(side * q) // 32 * 32
    o = (side - s) // 2
    y = torch.zeros_like(x)
    y[..., o : o + s, o : o + s] = x[..., o : o + s, o : o + s]
    return y


def shuffled(x, n, generator=None):
    """cut into n x n squares that change their places at random"""
    n = int(n)
    q = x.shape[-1] // n
    b = x.unfold(2, q, q).unfold(3, q, q).reshape(len(x), 3, n * n, q, q)
    o = torch.rand(len(x), n * n, device=x.device, generator=generator).argsort(1)
    b = torch.gather(b, 2, o[:, None, :, None, None].expand(-1, 3, -1, q, q))
    return b.view(len(x), 3, n, n, q, q).permute(0, 1, 2, 4, 3, 5).reshape(x.shape)


PICTURES = {"blur": blur, "noise": noise, "hidden": hidden, "levels": levels, "window": window, "contrast": contrast, "grey": grey, "shuffled": shuffled}


def degraded(x, damage, generator=None):
    """damage: "" or "<kind> <strength>", for example "hidden 0.75";  "weights <s>" leaves the pictures as they are"""
    if not damage or damage.startswith("weights"):
        return x
    kind, s = damage.split()
    f = PICTURES[kind]
    return f(x, float(s), generator) if kind in ("noise", "hidden", "shuffled") else f(x, float(s))


class damaged_weights:
    """with damaged_weights(weights, 0.4, generator): noise on every layer, in units of the standard deviation of its weights"""

    def __init__(self, weights, s, generator=None):
        self.weights, self.s, self.generator = list(weights), s, generator

    def __enter__(self):
        self.kept = [w.clone() for w in self.weights]
        for w, k in zip(self.weights, self.kept):
            w.copy_(k + self.s * k.float().std() * torch.randn(k.shape, device=k.device, generator=self.generator).to(k.dtype))

    def __exit__(self, *_):
        for w, k in zip(self.weights, self.kept):
            w.copy_(k)
