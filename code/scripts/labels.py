"""What the small networks learn from (Appendix B.6): 100,000 photographs of ImageNet at 128 pixels.

    python scripts/labels.py <folder of the training images of ImageNet, one folder per class> [--large]

$LEARN/pictures.npy      uint8 [N, 128, 128, 3]
$LEARN/names.npy         1,000 names: the classes
$LEARN/looks.npy         1,000 groups that look alike: k-means of the pictures at 16 x 16 pixels;  looks_10.npy: 10 groups
$LEARN/names_<n>.npy     names of similar meaning joined into n = 100 and 10: k-means of the mean features of the names (DINOv2, last block)
$LEARN/meaning_<n>.npy   n = 2, 10, 100, 1,000 and 10,000 groups of similar meaning: k-means of the features of the pictures (DINOv2, last block)
$LEARN/dino.npy          these features
$LEARN/pictures_256.npy  with --large: the same pictures at 256 pixels (20 GB), for scripts/value_public.py"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [HERE, os.path.join(HERE, "data_prep")]
from fog.networks import network  # noqa: E402
from prepare import files, read  # noqa: E402

device, out = torch.device("cuda"), os.environ.get("LEARN", "learn")


def kmeans(z, n, steps=40):
    """the group of every row of z"""
    draw = torch.Generator(z.device).manual_seed(0)
    c = z[torch.randperm(len(z), device=z.device, generator=draw)[:n]].clone()
    for _ in range(steps):
        own = torch.cat([torch.cdist(q, c).argmin(1) for q in z.split(5000)])
        size = torch.bincount(own, minlength=n)
        c = torch.zeros_like(c).index_add_(0, own, z) / size.clamp_min(1)[:, None]
        empty = size == 0
        c[empty] = z[torch.randint(0, len(z), (int(empty.sum()),), device=z.device, generator=draw)]
    return own.cpu().numpy()


chosen = files(sys.argv[1], 100000)
classes = [os.path.basename(os.path.dirname(f)) for f in chosen]
names = np.unique(classes, return_inverse=True)[1]
os.makedirs(out, exist_ok=True)
np.save(f"{out}/names.npy", names)
f, side = network("dino", device)
pictures, small, features = np.empty((len(chosen), 128, 128, 3), np.uint8), [], []
large = np.lib.format.open_memmap(f"{out}/pictures_256.npy", "w+", np.uint8, (len(chosen), 256, 256, 3)) if "--large" in sys.argv else None
for i in range(0, len(chosen), 100):
    x = np.stack([read(q) for q in chosen[i : i + 100]])
    if large is not None:
        large[i : i + 100] = x
    x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float()
    pictures[i : i + 100] = F.avg_pool2d(x, 2).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    small.append(F.avg_pool2d(x, 16).flatten(1))
    h, sizes = f(F.interpolate(x / 127.5 - 1, size=side, mode="bilinear", antialias=True))
    features.append(F.normalize(h[:, -sizes[-1] :], dim=1))
np.save(f"{out}/pictures.npy", pictures)
small, features = torch.cat(small), torch.cat(features)
np.save(f"{out}/dino.npy", features.half().cpu().numpy())
for n in (1000, 10):
    np.save(f"{out}/looks{'' if n == 1000 else f'_{n}'}.npy", kmeans(small - small.mean(0), min(n, len(small))))
for n in (2, 10, 100, 1000, 10000):
    np.save(f"{out}/meaning_{n}.npy", kmeans(features, min(n, len(features))))
own = torch.from_numpy(names).to(device)
means = torch.zeros(int(own.max()) + 1, features.shape[1], device=device).index_add_(0, own, features) / torch.bincount(own)[:, None]
for n in (100, 10):
    np.save(f"{out}/names_{n}.npy", kmeans(means, min(n, len(means)))[names])
print(len(chosen), "pictures,", len(means), "names")
