# Code

All Eyes See One World Through Fog. The law: `1/d'^2 = 1/(g delta)^2 + 1/c^2`, one number `g` for every observer.

## The numbers of the paper, from the tables (no pictures, no GPU)

```bash
pip install numpy scipy
python scripts/recompute.py
```

## Names in the code

| In the code | In the paper |
|:--|:--|
| `worlds` | the 17 image sets |
| `kinds`, `breeds`, `patterns`, `dishes` | 16 kinds of objects, 37 breeds, 47 textures, 101 dishes |
| aspect, eye | cue, an observer that uses a single cue |
| question | learning task: `names` 1,000 classes, `names_100` and `names_10` classes joined by meaning, `mixed_` joined at random, `noisy_` part of the labels at random, `random` all of them, `animal` animals or not, `meaning_` clusters of DINOv2 features, `other` distillation, `self` and `near` contrastive learning, `looks` clusters of pixels, `turned` rotation, `part` position of the crop, `blur` strength of the blur, `noise` of the noise, `tint` change of colour (`_weak`: weaker ones), `stripes` pattern of the stripes, `names_100_stripes` classes that bring their own stripes (`_faint`: hardly visible ones), `blurred`, `lighter` two answers |
| value, spread | value of a task `v = I / g^2`, disagreement of the four single-cue observers about it |
| evidence | `g^2`, the square of the acuity |

## Measure a network of your own

```python
import torch
from fog.dprime import components, separations

# x [N, D]: the mean of every channel over the places of a layer, for the images of all groups in a row
# groups: list of slices, one for every group (several hundred images each)
d2 = separations(components(x), groups)      # table of d'^2, free of the units of the features
```

One pair of groups is enough for the acuity: `g = d' / delta`, with `delta` from `results/` (`fog.analysis.differences`).

## Everything from the start

| Section | Command | Result |
|:--|:--|:--|
| 4.1, 7.1 | `python scripts/see.py vgg --family worlds` | tables of a network, for the pictures as they are and under all conditions |
| 4.2 | `python scripts/people.py <raw-data of bethgelab/model-vs-human>` | one table of distances for people |
| 4.3 | `python scripts/unseen.py iddpm64` | networks and photographs that were not used to find the distances |
| 5.2 | `python scripts/aspects.py` | observers that use a single cue: colour, layout, texture or outline |
| 5.3 | `python scripts/causes.py vgg` | image sets that differ by 1, 2, 4, 8 causes |
| 6.1 | `python scripts/labels.py <ImageNet training images>`, `python scripts/learn.py names`, `python scripts/checkpoints.py names` | a network that learns, step by step; `learn.py -h` lists the other tasks and conditions |
| 6.2 | `python scripts/value.py names --rounds 0.00`, `python scripts/value.py hand`, `python scripts/checkpoints.py hand`, then `python scripts/foretell.py` | what the untrained network and the four single-cue observers know about the answers of every task; whether the answer is about natural differences, and the acuity that the task will reach |
| 6.3 | `python scripts/scaling.py` | errors fall as a power of the number of pictures: the exponent of every pair |
| 7.2 | `python scripts/oneshot.py vgg` | an unknown image set, found after 1, 3, 10 examples |
| 7.3 | `python scripts/generate.py`, `python scripts/rank.py vgg` | FID and d' of generated pictures |
| C.8 | `python data_prep/prepare.py artificial`, then `see.py vgg --family artificial` | differences of a single cause |
| C.12 | `python scripts/value_public.py vgg0` | the same tasks, read from other untrained networks |

Networks: `vgg inception dino clip vae church adm`, with a `0` at the end before learning; `dit bedroom iddpm64 edm2` in Section 4.3 (`fog/networks.py` says where the weights come from).
Pictures: `$IMAGES/<name>.npy`, made from the public datasets with `data_prep/prepare.py`. The pictures themselves are not included.

## results/

Every table is the vector of `d'^2` over the pairs `i < j`, in the order of `numpy.triu_indices`.

| File | Keys |
|:--|:--|
| `normal.npz` | `family\|network\|layer` |
| `conditions.npz` | `family\|network\|condition\|layer`; `(2)`: second measurement, with two conditions at once |
| `even.npz` | the same after equal processing of all images |
| `learning.npz` | `question\|epoch\|stage\|family`; `take<n>`: n pictures, `hundred`, `ten`: joined names, `...32`, `px32`: pictures of 32 x 32, `names_see<n>`: reduced pictures shown to the network that learned names |
| `value.npz` | `run\|pictures\|epoch\|question`: loss of a head on a frozen network, loss without looking, share of right answers |
| `value_public.npz` | `network\|layer\|question`: the same for public networks |
| `hand.npz` | `cue\|question`: the same for the four single-cue observers; `cue\|family`: their tables |
| `taught.npz` | `question\|stage\|family` after 20 rounds, `question n` with n pictures |
| `unseen.npz` | `network\|layer` over 25 worlds (300 pairs); `even network\|layer`: after equal processing |
| `aspects.npz` | `family\|aspects`, joined by `+`; `\|full`: without principal components |
| `causes.npz` | `network\|k\|draw\|condition\|layer` |
| `components.npz` | `K\|network\|layer` for K = 50 and 500 |
| `fid.npz`, `generated.npz` | FID of the 17 worlds and of generated pictures |
| `people.npz`, `accuracy.json`, `oneshot.json`, `numbers.json` | people, tasks with names, detection, all numbers of the text |
