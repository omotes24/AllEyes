"""The measured tables in results/ (see code/README.md).  A table: log d' of all pairs i < j of the groups, in the order of numpy.triu_indices."""

import os

import numpy as np

from .road import Road

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
KINDS = ("vgg", "inception", "dino", "clip")  # the networks that the road is made of
FAMILIES = ("places", "kinds", "breeds", "patterns", "dishes", "worlds")
FLOOR = 0.05  # smaller values of d'^2 cannot be told from 0


def load(name):
    """{key: array} of results/<name>.npz"""
    z = np.load(os.path.join(FOLDER, name + ".npz"))
    return {k: z[k].astype(np.float32) for k in z.files}


def log_d(d2):
    return 0.5 * np.log(np.maximum(d2.astype(float), FLOOR))


def kind(net):
    """vgg0 -> vgg"""
    return net.rstrip("0")


def before_learning(net):
    return net.endswith("0")


def networks(family="places"):
    """{(network, layer): table} of the four kinds of networks, before and after learning"""
    if family == "places":
        return {tuple(k.split("|")): v for k, v in load("places").items() if kind(k.split("|")[0]) in KINDS and k.count("|") == 1}
    return {tuple(k.split("|")[1:]): v for k, v in load("families").items() if k.startswith(family + "|")}


def shape(table):
    """which pairs are easy and which are hard: the table without its mean"""
    return table - table.mean(-1, keepdims=True)


def make_road(tables, without=None, only_shape=False, kinds=KINDS, last=2):
    """the road of the four kinds of networks, without the kind that is to be tested.  DINOv2 leaves the tokens as they are before it learns, so its path starts at the mean of the others"""
    if only_shape:
        tables = {k: shape(v) for k, v in tables.items()}
    others = [v for (n, _), v in sorted(tables.items()) if before_learning(n) and kind(n) != without]
    paths = {}
    for q in kinds:
        if q != without:
            paths[q] = [v for (n, _), v in sorted(tables.items()) if n == q + "0"] or others, [v for (n, _), v in sorted(tables.items()) if n == q]
    return Road(paths, last)
