# Code

All Eyes Walk One Road. An eye is one layer of one network. Its table holds `log d'` of all pairs of groups of images; one number, its place on the road, gives the whole table: `d'(X, Y) = exp r_s(X, Y)`.

## The numbers of the paper, from the tables (no pictures, no GPU)

```bash
pip install numpy scipy
python scripts/recompute.py            # about two minutes
python scripts/recompute.py 4.2 5      # only some sections
```

## The place of a network of your own

```python
import numpy
from road.dprime import components, tied
from road.tables import log_d, make_road, networks

# x [N, D]: the mean of every channel over the places of a layer, for the 36,500 validation photographs of Places365, sorted by the 365 kinds of places
# groups: list of slices, one for every kind of place
d2 = tied(components(x), groups).cpu().numpy()                       # d'^2 of all pairs, free of the units of the features
table = log_d(d2[numpy.triu_indices(365, 1)])

road = make_road(networks("places"))                                # made of VGG16, Inception-v3, DINOv2 and CLIP; nothing to choose
place, error = road.locate(table)
```

`road.at(place)` is the table that the road foretells for a place. One pair is enough to find the place: `road.places[abs(road.curve[:, k] - table[k]).argmin()]` for any pair `k`.

How much of every cue the eye uses:

```python
from road.cues import amounts, evidence
(colour, texture, layout, outline), error = amounts(table, evidence())
```

## Names in the code

| In the code | In the paper |
|:--|:--|
| `places` | the 365 kinds of places |
| `kinds`, `breeds`, `patterns`, `dishes` | 16 kinds of objects, 37 breeds of cats and dogs, 47 textures, 101 dishes |
| `worlds` | 17 image sets of different origin |
| `vgg`, `inception`, `dino`, `clip` | the four kinds of networks that the road is made of; `vgg0`: before learning |
| `vae`, `iddpm64`, `edm2`, `church`, `dit` | networks that make pictures; `_out`: the half that leads back to the picture |
| `resnet`, `convnext`, `swin`, `vit`, `efficientnet`, `densenet`, `dinoresnet`, `mae`, `resnet18` | networks that were measured after the road had been fixed; `resnet18`: our own, taught with all pictures of ImageNet |
| `names`, `self`, `random` | what our ResNet-18 learns: 1,000 classes, pictures without labels, labels at random |
| `hidden`, `blur`, `noise`, `levels`, `weights`, `window`, `contrast`, `grey`, `shuffled` | damage: hidden squares, blur, noise, fewer colours, damaged weights, field of view, contrast, grey, squares that change their places |
| `colour`, `texture`, `layout`, `outline` | eyes made by hand that use one cue only |

## Everything from the start

Pictures: `python data_prep/prepare.py -h` makes `$IMAGES/<name>.npy` from the public datasets; `python data_prep/imagenet.py <folder>` makes the training pictures `$LEARN`. The pictures are not included. `road/networks.py` says where the weights come from.

| Section | Command | Result |
|:--|:--|:--|
| 4.1, 4.2 | `python scripts/see.py vgg inception dino clip vgg0 inception0 clip0` | tables of the networks that the road is made of |
| 4.2 | `python scripts/see.py resnet convnext swin vit efficientnet densenet dinoresnet mae` | networks that were measured afterwards |
| 4.2 | `python scripts/see.py vgg resnet --family breeds` | other pictures |
| 4.3 | `python scripts/see.py colour texture layout outline` | eyes made by hand |
| 4.4 | `python scripts/see.py iddpm64 iddpm64_out` | from the picture to the middle of the network, and back to the picture |
| 5.1 | `python scripts/teach.py names`, then `python scripts/see.py nets/names_100000/10.00.pt` | a network that learns, step by step; `teach.py -h` lists the other runs |
| 5.2, 5.3 | `python scripts/see.py vgg --damage "hidden 0.75" "blur 4" "weights 0.4" "grey 1" "shuffled 4"` | degraded pictures and damaged weights |
| 6 | `python scripts/tiles.py vgg` | only a part of the squares of a picture is shown |

`see.py` writes `d'^2` of the pairs `i < j`, in the order of `numpy.triu_indices`, to `results/tables/`.

## results/

Every table is `log d'` over the pairs `i < j`, in half precision (`d'^2` below 0.05 cannot be told from 0 and is set to 0.05).

| File | Keys |
|:--|:--|
| `places.npz` | `network\|layer`; `noise\|network\|layer`: error of the measurement itself |
| `measures.npz` | `k50\|network\|layer`, `k400\|...`: 50 and 400 principal components instead of 150; `plain\|...`: distance of the means without whitening |
| `families.npz` | `family\|network\|layer` for the networks that the road is made of |
| `families_new.npz` | the same for the networks that were measured afterwards |
| `learning.npz` | `run\|round\|stage` and `run\|round\|damage\|stage`; `take<n>`: n pictures; `f_names_1000_<n>`: n files of 20,000 pictures of ImageNet, `f_merged_10_63`: the classes joined into 10 by their meaning; for these the round is the share of the training |
| `damage.npz`, `families_damage.npz` | `network\|damage\|layer`, `family\|network\|damage\|layer` |
| `families_learning.npz` | `take<n>\|20\|stage\|family`, `f_names_1000_<n>\|last\|stage\|family` |
| `tiles.npz` | `network\|layer\|share of the squares`; `left\|network\|layer`: how much is left of the mean difference of the answers |
| `cues.npz`, `families_cues.npz` | the eyes made by hand; `names`: 1 - cosine of the sentence embeddings (all-MiniLM-L6-v2) of the names of the places |
