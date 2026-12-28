"""The pictures (Appendix B.1).

$IMAGES/<name>.npy: uint8 [N, 256, 256, 3], with $IMAGES/<name>.json beside it: [[group, number of pictures], ...] in the order of the array; both are made by data_prep/prepare.py.

    places    365 kinds of places, 100 validation photographs of Places365 each       -> 66,430 pairs
    kinds     16 kinds of objects     breeds   37 breeds of cats and dogs     patterns   47 textures     dishes   101 dishes
    worlds    17 image sets of different origin (one array for every set)"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

FAMILIES = ["places", "kinds", "breeds", "patterns", "dishes", "worlds"]
WORLDS = ["imagenet", "inaturalist", "ninco", "openimage_o", "places365", "textures", "aircraft", "caltech101", "flowers102", "food101", "pets", "lsun_bedroom", "lsun_bridge", "lsun_church", "lsun_tower", "celeba", "ssb_hard"]


def folder():
    return os.environ.get("IMAGES", "images")


def drawn(n, most, seed):
    return np.sort(np.random.RandomState(seed).permutation(n)[:most]) if most < n else np.arange(n)


def family(name, images=1000, seed=21):
    """pictures of all groups in a row [N, 256, 256, 3], slices of the groups"""
    if name == "worlds":
        parts = [np.load(f"{folder()}/{w}.npy", mmap_mode="r") for w in WORLDS]
        parts = [np.array(p[drawn(len(p), images, seed)]) for p in parts]
        x, sizes = np.concatenate(parts), [len(p) for p in parts]
    else:
        x = np.load(f"{folder()}/{name}.npy", mmap_mode="r")
        sizes = [n for _, n in json.load(open(f"{folder()}/{name}.json"))]
    ends = np.cumsum([0, *sizes])
    return x, [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]


def to_tensor(pictures, device):
    return torch.from_numpy(np.array(pictures)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def resize(x, side):
    return F.interpolate(x, size=side, mode="bicubic", antialias=True) if x.shape[-1] != side else x


def photographs(n=1000, seed=2):
    """photographs for the statistics of the batch normalization of networks before learning"""
    x = np.load(f"{folder()}/imagenet_train.npy", mmap_mode="r")
    return x[drawn(len(x), n, seed)]
