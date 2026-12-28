"""The training images of ImageNet at 128 pixels, in random order, 20,000 in a file (Appendix B.5).

    python data_prep/imagenet.py <folder of the training images, one folder per class>      -> $LEARN/x_00.raw (uint8 [n, 128, 128, 3]), $LEARN/y_00.npy (class 0 ... 999), x_01.raw ...

The shorter side becomes 256 pixels, the middle is cut out and halved.  5 files: 100,000 pictures;  63 files: 1.26 million.  All 65 files take 63 GB."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare import files, read  # noqa: E402

EACH = 20000


def small(file):
    return np.asarray(Image.fromarray(read(file)).resize((128, 128), Image.BOX))


if __name__ == "__main__":
    out, found = os.environ.get("LEARN", "learn"), files(sys.argv[1], None)
    os.makedirs(out, exist_ok=True)
    classes = sorted({os.path.basename(os.path.dirname(f)) for f in found})
    number = {c: i for i, c in enumerate(classes)}
    order = np.random.RandomState(0).permutation(len(found))
    with ProcessPoolExecutor() as pool:
        for k, part in enumerate(np.split(order, range(EACH, len(order), EACH))):
            part = [found[i] for i in part]
            with open(f"{out}/x_{k:02d}.raw", "wb") as f:
                for x in pool.map(small, part, chunksize=64):
                    f.write(x.tobytes())
            np.save(f"{out}/y_{k:02d}.npy", np.array([number[os.path.basename(os.path.dirname(f))] for f in part], np.int64))
            print(k, len(part), flush=True)
