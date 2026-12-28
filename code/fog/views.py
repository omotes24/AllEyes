"""Ways of showing an image (Appendix B.3).  x: float [n, 3, H, W] in [-1, 1]"""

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


def window(x, q, unit=1, least=32):
    """only the middle, a square with q times the side, not enlarged"""
    side = x.shape[-1]
    s = max(int(side * q) // unit * unit, least)
    o = (side - s) // 2
    return x[..., o : o + s, o : o + s]


VIEWS = {
    "blur": (blur, (0.5, 1, 2, 4, 8, 16)),
    "noise": (noise, (0.05, 0.1, 0.2, 0.4, 0.8)),
    "contrast": (contrast, (0.5, 0.2, 0.1, 0.05, 0.02)),
    "grey": (grey, (1,)),
    "hidden": (hidden, (0.25, 0.5, 0.75, 0.9)),
    "levels": (levels, (8, 4, 3, 2)),
    "window": (window, (0.75, 0.5, 0.375, 0.25)),
}
WEIGHTS = (0.1, 0.2, 0.3, 0.4)  # noise on the weights, in units of the standard deviation of the weights of the layer
