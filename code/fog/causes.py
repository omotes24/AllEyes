"""Twelve single causes by which a collection of photographs can differ from another (Section 5.3, Appendix B.8).  x: float [n, 3, 256, 256] in [-1, 1], s: signed strength"""

import math

import torch
import torch.nn.functional as F

from .views import blur


def causes(device, seed=0):
    g = torch.Generator(device).manual_seed(seed)
    ramp = torch.linspace(-1, 1, 256, device=device)

    def pattern(width):
        p = blur(torch.randn(1, 3, 256, 256, device=device, generator=g), width).mean(1, keepdim=True)
        return p / p.std()

    wide, fine = pattern(24), pattern(2)
    colour = lambda *c: torch.tensor(c, device=device)[None, :, None, None]  # noqa: E731
    grey = lambda x: x.mean(1, keepdim=True)  # noqa: E731

    def moved(x, a, b, c, d):
        t = torch.tensor([[a, b, 0.0], [c, d, 0.0]], device=device)[None].expand(len(x), -1, -1)
        return F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)

    return {
        "red-green": lambda x, s: x + s * colour(1.0, -1.0, 0.0),
        "blue-yellow": lambda x, s: x + s * colour(-0.5, -0.5, 1.0),
        "light": lambda x, s: x + s,
        "contrast": lambda x, s: x * math.exp(s),
        "saturation": lambda x, s: grey(x) + (x - grey(x)) * math.exp(s),
        "sharpness": lambda x, s: x + s * (x - blur(x, 1.5)),
        "top to bottom": lambda x, s: x + s * ramp[:, None],
        "left to right": lambda x, s: x + s * ramp[None],
        "wide pattern": lambda x, s: x + s * wide,
        "fine pattern": lambda x, s: x + s * fine,
        "turned": lambda x, s: moved(x, math.cos(s), -math.sin(s), math.sin(s), math.cos(s)),
        "size": lambda x, s: moved(x, math.exp(s), 0.0, 0.0, math.exp(s)),
    }
