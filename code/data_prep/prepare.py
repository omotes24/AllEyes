"""Folders of pictures -> arrays (Appendix B.2).

    python data_prep/prepare.py world  <name> <folder> [--most 10000]      one world:             $IMAGES/<name>.npy, uint8 [N, 256, 256, 3]
    python data_prep/prepare.py family <name> <folder> [--most 100]        one folder per group:  $IMAGES/<name>.npy and <name>.json
    python data_prep/prepare.py artificial                                 photographs of $IMAGES/imagenet.npy, changed in 21 ways

The shorter side becomes 256 pixels, then the middle is cut out.  Pictures that are smaller are enlarged.  FGVC-Aircraft: --banner 20 cuts the line with the name of the photographer at the bottom."""

import argparse
import json
import os

import numpy as np
from PIL import Image

KINDS, SIDE = (".jpg", ".jpeg", ".png", ".webp", ".bmp"), 256


def read(file, banner=0):
    im = Image.open(file).convert("RGB")
    im = im.crop((0, 0, im.size[0], im.size[1] - banner))
    while min(im.size) >= 2 * SIDE:
        im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
    scale = SIDE / min(im.size)
    im = im.resize(tuple(round(x * scale) for x in im.size), resample=Image.BICUBIC)
    left, top = (im.size[0] - SIDE) // 2, (im.size[1] - SIDE) // 2
    return np.array(im.crop((left, top, left + SIDE, top + SIDE)))


def files(folder, most):
    found = sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs if f.lower().endswith(KINDS))
    return [found[i] for i in np.sort(np.random.RandomState(0).permutation(len(found))[:most])]


def save(name, pictures, groups=None):
    folder = os.environ.get("IMAGES", "images")
    os.makedirs(folder, exist_ok=True)
    np.save(f"{folder}/{name}.npy", np.stack(pictures).astype(np.uint8))
    if groups:
        json.dump(groups, open(f"{folder}/{name}.json", "w"))
    print(name, len(pictures), "pictures", len(groups or [0]), "groups")


def changes(rng):
    """single aspects of a photograph, changed by hand (Appendix C.8)"""
    from scipy.ndimage import gaussian_filter

    whole = lambda v: np.clip(v, 0, 255).round()  # noqa: E731
    blur = lambda v, s: gaussian_filter(v.astype(np.float32), (s, s, 0))  # noqa: E731

    def tiles(v, p):
        k = SIDE // p
        t = v.reshape(k, p, k, p, 3).transpose(0, 2, 1, 3, 4).reshape(k * k, p, p, 3)[rng.permutation(k * k)]
        return t.reshape(k, k, p, p, 3).transpose(0, 2, 1, 3, 4).reshape(SIDE, SIDE, 3)

    def phases(v):  # the same phases are added to the three colours, so that their relation stays
        f = np.fft.fft2(v.astype(np.float32), axes=(0, 1))
        r = np.angle(np.fft.fft2(rng.standard_normal((SIDE, SIDE))))[..., None]
        return whole(np.real(np.fft.ifft2(np.abs(f) * np.exp(1j * (r + np.angle(f) - np.angle(f[..., :1]))), axes=(0, 1))))

    ways = {
        "photographs": lambda v: v,
        "mirrored": lambda v: v[:, ::-1],
        "upside down": lambda v: v[::-1],
        "rows and columns exchanged": lambda v: v.transpose(1, 0, 2),
        "negative": lambda v: 255 - v,
        "without colour": lambda v: np.repeat(whole(v @ np.float32([0.299, 0.587, 0.114]))[..., None], 3, 2),
        "colours exchanged": lambda v: v[..., [2, 0, 1]],
        "random phases": phases,
        "edges": lambda v: whole(128 + 2 * (v - blur(v, 2))),
        "pixels in random order": lambda v: v.reshape(-1, 3)[rng.permutation(SIDE * SIDE)].reshape(SIDE, SIDE, 3),
    }
    ways |= {f"tiles of {p} pixels in random order": lambda v, p=p: tiles(v, p) for p in (4, 8, 16, 32, 64, 128)}
    ways |= {f"blurred {s}": lambda v, s=s: whole(blur(v, s)) for s in (1, 3, 8)}
    ways |= {f"noise {s}": lambda v, s=s: whole(v + s * rng.standard_normal(v.shape)) for s in (20, 60)}
    return ways


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["world", "family", "artificial"])
    p.add_argument("name", nargs="?", default="artificial")
    p.add_argument("folder", nargs="?")
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--banner", type=int, default=0)
    a = p.parse_args()
    if a.what == "world":
        save(a.name, [read(f, a.banner) for f in files(a.folder, a.most or 10000)])
    elif a.what == "family":
        groups = {g: files(os.path.join(a.folder, g), a.most or 100) for g in sorted(os.listdir(a.folder)) if os.path.isdir(os.path.join(a.folder, g))}
        save(a.name, [read(f) for fs in groups.values() for f in fs], [[g, len(fs)] for g, fs in groups.items()])
    else:  # every group gets other photographs of the same collection
        rng, n = np.random.default_rng(0), 300
        x = np.load(f"{os.environ.get('IMAGES', 'images')}/imagenet.npy", mmap_mode="r")
        order, ways, out = rng.permutation(len(x)), changes(rng), []
        for k, change in enumerate(ways.values()):
            out += [change(np.array(x[i])) for i in order[np.arange(k * 157, k * 157 + n) % len(x)]]
        save(a.name, out, [[w, n] for w in ways])
