"""The groups of images (Appendix B.2).

$IMAGES/<name>.npy: uint8 [N, 256, 256, 3], made by data_prep/prepare.py.  A family of groups is one array with $IMAGES/<name>.json beside it: [[group, number of images], ...] in the order of the array."""

import json
import os

import numpy as np
import torch

WORLDS = ["imagenet", "inaturalist", "ninco", "openimage_o", "places365", "textures", "aircraft", "caltech101", "flowers102", "food101", "pets", "lsun_bedroom", "lsun_bridge", "lsun_church", "lsun_tower", "celeba", "ssb_hard"]
NEW = ["sun", "imagenet_o", "imagenet_v2", "sketch", "text", "satellite", "signs", "stl10"]  # never used to find the law (Section 4.3)
FAMILIES = ["worlds", "kinds", "patterns", "breeds", "renditions", "dishes"]


def folder():
    return os.environ.get("IMAGES", "images")


def drawn(n, most, seed):
    return np.sort(np.random.RandomState(seed).permutation(n)[:most]) if most < n else np.arange(n)


def family(name, images=1000, seed=21):
    """(images of all groups [N, 256, 256, 3], the slices of the groups, may one covariance serve for all?)"""
    if name == "worlds":
        parts = [np.load(f"{folder()}/{w}.npy", mmap_mode="r") for w in WORLDS]
        parts = [np.array(p[drawn(len(p), images, seed)]) for p in parts]
        sizes, x = [len(p) for p in parts], np.concatenate(parts)
    else:
        x = np.load(f"{folder()}/{name}.npy", mmap_mode="r")
        sizes = [n for _, n in json.load(open(f"{folder()}/{name}.json"))]
    ends = np.cumsum([0, *sizes])
    return x, [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])], name in FAMILIES[1:]


def to_tensor(images, device):
    return torch.from_numpy(np.array(images)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
