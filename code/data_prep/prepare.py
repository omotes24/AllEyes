"""Folders of pictures -> arrays (Appendix B.1).

    python data_prep/prepare.py world  <name> <folder> [--most 10000]      one world:             $IMAGES/<name>.npy, uint8 [N, 256, 256, 3]
    python data_prep/prepare.py family <name> <folder> [--most 100]        one folder per group:  $IMAGES/<name>.npy and <name>.json
    python data_prep/prepare.py places <val_256> <places365_val.txt>      the validation photographs of Places365, 100 of each of the 365 kinds:  $IMAGES/places.npy and places.json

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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["places", "world", "family"])
    p.add_argument("name", help="places: the folder val_256")
    p.add_argument("folder", help="places: the file places365_val.txt")
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--banner", type=int, default=0)
    a = p.parse_args()
    if a.what == "world":
        save(a.name, [read(f, a.banner) for f in files(a.folder, a.most or 10000)])
    elif a.what == "family":
        groups = {g: files(os.path.join(a.folder, g), a.most or 100) for g in sorted(os.listdir(a.folder)) if os.path.isdir(os.path.join(a.folder, g))}
        save(a.name, [read(f) for fs in groups.values() for f in fs], [[g, len(fs)] for g, fs in groups.items()])
    else:
        rows = sorted((int(line.split()[1]), line.split()[0]) for line in open(a.folder) if line.strip())
        whole = lambda im: np.asarray(im if im.size == (SIDE, SIDE) else im.resize((SIDE, SIDE), Image.BICUBIC))  # noqa: E731
        save("places", [whole(Image.open(f"{a.name}/{f}").convert("RGB")) for _, f in rows], [[str(k), int(n)] for k, n in enumerate(np.bincount([k for k, _ in rows]))])
