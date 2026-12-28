"""The numbers of the paper from the measured tables in results/ (no pictures, no GPU, about two minutes).

    python scripts/recompute.py            all sections
    python scripts/recompute.py 4.2 5      some of them"""

import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from road.compare import common, duels, halves, linear, nearest, principal  # noqa: E402
from road.cues import CUES, amounts, evidence, without  # noqa: E402
from road.tables import FAMILIES, KINDS, before_learning, kind, load, make_road, networks, shape  # noqa: E402

GENERATIVE = ("vae", "iddpm64", "edm2", "church", "dit")
NEW = {"resnet": "ResNet-50", "convnext": "ConvNeXt-T", "swin": "Swin-T", "vit": "ViT-B/16", "efficientnet": "EfficientNet-B0", "densenet": "DenseNet-121", "dinoresnet": "ResNet-50, DINO", "mae": "ViT-B/16, MAE", "resnet18": "ResNet-18, all of ImageNet"}
STRONG = ("blur 4", "noise 0.4", "hidden 0.75", "levels 2", "weights 0.4")
wanted = sys.argv[1:]


def section(name):
    if wanted and not any(name.split()[0].startswith(w) for w in wanted):
        return False
    print(f"\n== {name}")
    return True


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def described(tables, q, own, cuts):
    """errors in % (one row for every table of the list own) of everything that is made from the kinds other than q"""
    n, mean, (mu, axes), road = len(own[0]), common(tables, q), principal(tables, q, 3), make_road(tables, q)
    ways = (
        lambda v, a, b: linear(v, mean, [np.ones(n)], a, b),
        lambda v, a, b: linear(v, road.start.astype(float), [road.end - road.start], a, b),
        lambda v, a, b: linear(v, mu, axes[:1], a, b),
        lambda v, a, b: nearest(v, tables, q, a, b),
        road.test,
        lambda v, a, b: linear(v, mu, axes[:2], a, b),
        lambda v, a, b: linear(v, mu, axes, a, b),
    )
    return 100 * np.array([[rms(v - mean)] + [np.mean([f(v.astype(float), a, b) for a, b in cuts]) for f in ways] for v in own])


def line(e):
    return f"{e[0]:5.1f} | one number: {e[1]:.1f} {e[2]:.1f} {e[3]:.1f} {e[4]:.1f}  ROAD {e[5]:.1f} | two: {e[6]:.1f} | three: {e[7]:.1f}"


places, everything = networks("places"), load("places")
road, by_shape = make_road(places), make_road(places, only_shape=True)
pairs = 66430
cuts = list(halves(pairs, 2))
NEW = {q: name for q, name in NEW.items() if f"{q}|1" in everything}
layers = {q: [layer for n, layer in sorted(places) if n == q] for q in KINDS}


def at(name):
    return [everything[k] for k in sorted(k for k in everything if k.startswith(name + "|"))]


if section("4.2 one number is enough"):
    print("error (%): the mean table as it is | common table x factor, straight line, one component, nearest table, ROAD | two components | three components")
    for f in FAMILIES:
        t = networks(f)
        n = len(next(iter(t.values())))
        c = cuts if n == pairs else list(halves(n, 2 if n > 5000 else 5))
        e, order = [], 0
        for q in KINDS:
            own = [t[k] for k in sorted(t) if k[0] == q]
            e.append(described(t, q, own, c).mean(0))
            s = [make_road(t, q).locate(v)[0] for v in own]
            order += all(a <= b for a, b in zip(s, s[1:]))
        print(f"  {f:9s}{n:6d} pairs  " + line(np.mean(e, 0)) + f"   layers in order: {order} of 4")
    print("  networks that were measured after the road had been fixed:")
    e = []
    for q, name in NEW.items():
        e.append(described(places, None, at(q), cuts).mean(0))
        print(f"    {name:17s}" + line(e[-1]) + "   places " + " ".join(f"{road.locate(v)[0]:.2f}" for v in at(q)))
    print(f"    {'mean':17s}" + line(np.mean(e, 0)))
    fresh = load("families_new")
    for f in ("kinds", "breeds", "patterns", "dishes"):
        t = networks(f)
        n = len(next(iter(t.values())))
        c = list(halves(n, 2 if n > 5000 else 5))
        print(f"    {'mean, ' + f:17s}" + line(np.mean([described(t, None, [fresh[k] for k in sorted(fresh) if k.startswith(f"{f}|{q}|")], c).mean(0) for q in NEW], 0)))
    print("  error on these networks with other roads:")
    error = lambda own: 100 * np.mean([np.mean([own.test(v, a, b) for v in at(q) for a, b in cuts[:2]]) for q in NEW])  # noqa: E731
    print("    made of one kind of network alone:  " + "  ".join(f"{q} {error(make_road(places, kinds=(q,))):.1f}" for q in KINDS))
    print("    end of the road from the last 1, 2, 3, 4 layers:  " + "  ".join(f"{error(make_road(places, last=m)):.1f}" for m in (1, 2, 3, 4)))
    total = rest = 0
    for q in KINDS:
        own, mean = make_road(places, q), common(places, q)
        total += sum(np.mean((places[q, layer] - mean) ** 2) for layer in layers[q])
        rest += sum(np.mean([own.test(places[q, layer], a, b) ** 2 for a, b in cuts]) for layer in layers[q])
    print(f"  share of the variation that one number explains: {1 - rest / total:.3f}")
    print(f"  noise of the measurement: {100 * np.mean([np.mean([everything[f'noise|{q}|{layer}'] for layer in layers[q]]) for q in KINDS]):.1f} %")
    e = []
    for g in GENERATIVE:
        first, second = [k for k in sorted(everything) if k.startswith(g + "|")], [k for k in sorted(everything) if k.startswith(g + "_out|")]
        own = first + second[0 if g == "edm2" else 1 :]  # the middle block is read in both halves
        e.append((100 * np.mean([np.mean([road.test(everything[k], a, b) for a, b in cuts]) for k in own]), 100 * np.mean([everything["noise|" + k] for k in own])))
        print(f"    {g:9s} error {e[-1][0]:.1f}, noise {e[-1][1]:.1f}, places " + " ".join(f"{road.locate(everything[k])[0]:.2f}" for k in own))
    print("    mean      error %.1f, noise %.1f" % tuple(np.mean(e, 0)))

LAST = {q: layers[q][-2:] for q in KINDS}
mine, damaged = load("learning"), load("damage")


def seen(tables):
    """mean amounts of the four cues in some eyes"""
    return np.mean([amounts(v, evidence())[0] for v in tables], 0)


if section("4.3 why one is enough"):
    cues, e = load("cues"), evidence()
    eyes = [k for k in everything if k.count("|") == 1]
    stand = np.array([road.locate(everything[k])[0] for k in eyes])
    a, error = map(np.array, zip(*(amounts(everything[k], e) for k in eyes)))
    explained = 1 - error**2 / np.array([everything[k].astype(float).var() for k in eyes])
    print(f"  amounts of the cues {CUES} in {len(eyes)} eyes: rank correlation with the place " + " ".join(f"{spearmanr(x, stand)[0]:.2f}" for x in a.T))
    print("  share of the differences between the pairs that the sum of the cues explains: " + ", ".join(f"{name} {explained[m].mean():.2f}" for name, m in (("place < .5", stand < 0.5), (".5 to .8", (stand >= 0.5) & (stand < 0.8)), ("> .8", stand >= 0.8))))
    s = np.arange(0, 1.21, 0.02)
    along = np.array([amounts(road.at(x), e)[0] for x in s])
    new = [i for i, k in enumerate(eyes) if k.split("|")[0] in NEW]
    off = np.log(a[new] / np.array([[np.interp(stand[i], s, along[:, c]) for c in range(4)] for i in new]))
    print(f"  new networks, amounts foretold from the place alone: typical error {np.exp(rms(off)) - 1:.2f};  colour and texture at place 0: {along[0, :2].sum() / along[0].sum():.2f} of d'^2")
    first = {q: seen([v for (n, _), v in places.items() if (n == q + "0" if q != "dino" else before_learning(n))]) for q in KINDS}
    print("  after / before learning: " + "; ".join(f"{q} " + " ".join(f"{x:.1f}" for x in seen([places[q, layer] for layer in LAST[q]]) / first[q]) for q in KINDS))
    for run in ("names", "self"):
        whole = seen([mine[f"{run}|60.00|{x}"] for x in "34"])
        print(f"  ResNet-18, {run}: before {np.round(seen([mine[f'{run}|0.00|{x}'] for x in '34']), 1)}, after {np.round(whole, 1)};  what is left of it (%):")
        for damage in ("grey 1", "shuffled 4", "hidden 0.75", "blur 6", "noise 0.8", "weights 0.6"):
            print(f"    {damage:12s}" + " ".join(f"{100 * x:4.0f}" for x in seen([mine[f"{run}|60.00|{damage}|{x}"] for x in "34"]) / whole))
    for q in KINDS:
        for damage in ("grey 1", "shuffled 4"):
            if f"{q}|{damage}|{LAST[q][0]}" in damaged:
                print(f"  {q:10s}{damage:11s} left (%): " + " ".join(f"{100 * x:4.0f}" for x in seen([damaged[f"{q}|{damage}|{x}"] for x in LAST[q]]) / seen([places[q, x] for x in LAST[q]])))
    small = load("families_cues")
    for f in ("kinds", "breeds", "patterns", "dishes"):
        x = small[f"{f}|all|full"] - 0.5 * np.log(sum(np.exp(2 * small[f"{f}|{c}|full"].astype(float)) for c in CUES))
        print(f"  {f:9s} an eye made by hand that uses all four cues: d'^2 is {np.exp(2 * np.median(x)):.2f} times the sum over the four single eyes, the same for all pairs up to {100 * x.std():.0f} %")
    print("  names of the places and the table, the four cues taken out: " + " ".join(f"{x:.1f}: {without(road.at(x), cues['names'], cues):.2f}" for x in (0, 0.2, 0.4, 0.6, 0.8, 1.0)))
    gain = road.at(1) - road.at(0)
    print(f"  pairs that become easier from place 0 to place 1: {(gain > 0).sum()} of {pairs}")
    d = duels([everything[k] for k in eyes], stand, [kind(k.split("|")[0]).replace("_out", "") for k in eyes])
    print(f"  two eyes .25 or more apart ({len(d)} couples): the farther one tells {100 * d[:, 0].mean():.1f} % of the pairs apart better (least {100 * d[:, 0].min():.0f} %);  with shuffled pairs {100 * d[:, 1].mean():.0f} %")
    level, place = [], []
    for k, v in everything.items():
        if k.count("|") == 1:
            q = kind(k.split("|")[0])
            place.append((make_road(places, q, True) if q in KINDS else by_shape).locate(shape(v))[0])
            level.append(v.mean())
    print(f"  mean log d' and place from the shape alone: r {r(level, place):.3f} ({len(level)} tables)")

if section("4.4 depth"):
    for q in KINDS:
        own = make_road(places, q)
        print(f"  {q:10s}" + " ".join(f"{own.locate(places[q, layer])[0]:.2f}" for layer in layers[q]))
    s = [road.locate(v)[0] for (n, _), v in places.items() if before_learning(n)]
    print(f"  before learning: {min(s):.2f} to {max(s):.2f}")

if section("4.5 one pair is enough"):
    for m in (1, 3, 10):
        draw, e = np.random.default_rng(0), []
        for q in KINDS:
            own = make_road(places, q)
            e.append(np.mean([np.median([own.test(places[q, layer], o[:m], o[m:]) for o in (draw.choice(pairs, 6000 + m, replace=False) for _ in range(40))]) for layer in layers[q]]))
        print(f"  place from {m} pair{'s' if m > 1 else ''}: error on the others {100 * np.mean(e):.1f} %")
    draw = np.random.default_rng(1)
    e = [np.mean([np.median([road.test(v, o[:1], o[1:]) for o in (draw.choice(pairs, 6001, replace=False) for _ in range(40))]) for v in at(q)]) for q in NEW]
    print(f"  new networks, place from 1 pair: {100 * np.mean(e):.1f} %")

# from here on only which pairs are easy and which are hard: the means of the tables are taken off


def place(run, age, damage="", stages="34"):
    return np.mean([by_shape.locate(shape(mine["|".join([run, age] + ([damage] if damage else []) + [layer])]))[0] for layer in stages])


def ages(run):
    return sorted({k.split("|")[1] for k in mine if k.split("|")[0] == run and k.count("|") == 2}, key=lambda x: 1e9 if x == "last" else float(x))


def damages(run, age):
    found = {k.split("|")[2] for k in mine if k.split("|")[:2] == [run, age] and k.count("|") == 3}
    return sorted(found, key=lambda x: (x.split()[0], float(x.split()[1]) * (-1 if x.split()[0] in ("levels", "window", "contrast") else 1)))


def loss(before, after, own):
    """places and the correlation of the foretold and the true loss of log d'"""
    a, b = own.locate(shape(before))[0], own.locate(shape(after))[0]
    return a, b, r(own.at(a) - own.at(b), before - after) if a != b else np.nan


def ahead(before, after, own):
    """the same for the way from the place to the start of the road: foretold before any degraded picture is seen"""
    return r(own.at(own.locate(shape(before))[0]) - own.at(0.0), before - after)


if section("5.1 learning goes forward"):
    print("  place of ResNet-18 (mean of stages 3 and 4) by rounds; a round: 100,000 pictures shown")
    for run in sorted({k.split("|")[0] for k in mine}):
        print(f"    {run:18s}" + " ".join(f"{x}: {place(run, x):.2f}" for x in ages(run)))
    print("  1,000 classes, other pictures: place by the number of pictures that were learned (the first 60 dishes)")
    t = load("families_learning")
    runs = [(n, f"take{n}|20") for n in (1000, 3000, 10000, 30000, 100000)] + [(20000 * n, f"f_names_1000_{n}|last") for n in (10, 24, 63)]
    for f in ("kinds", "breeds", "patterns", "dishes"):
        line, few = make_road(networks(f), only_shape=True), len(t[f"take1000|20|3|{f}"])
        i, j = np.triu_indices(int(round((1 + (1 + 8 * line.curve.shape[1]) ** 0.5) / 2)), 1)
        first = (i < (size := int(round((1 + (1 + 8 * few) ** 0.5) / 2)))) & (j < size)
        line.curve = shape(line.curve[:, first])
        cut = lambda v: v[first] if len(v) == len(first) else v
        print(f"    {f:10s}" + " ".join(f"{n}: {np.mean([line.locate(shape(cut(t[f'{r}|{layer}|{f}'])))[0] for layer in '34']):.2f}" for n, r in runs if f"{r}|3|{f}" in t))

if section("5.2 damage goes back"):
    for run in ("names", "self"):
        whole = {x: [shape(mine[f"{run}|{x}|{layer}"]) for layer in "34"] for x in ages(run)}
        print(f"  {run}, 60 rounds, place {place(run, '60.00'):.2f};   damage: place, nearest age, difference from it and from the last age (%)")
        for damage in damages(run, "60.00"):
            v = [shape(mine[f"{run}|60.00|{damage}|{layer}"]) for layer in "34"]
            d = {x: 100 * np.mean([rms(a - b) for a, b in zip(v, w)]) for x, w in whole.items()}
            x = min(d, key=d.get)
            print(f"    {damage:14s}{place(run, '60.00', damage):.2f}  {x:>6s}  {d[x]:.1f}  {d['60.00']:.1f}")
    t, small = {k: v for k, v in damaged.items() if k.split("|")[1].split()[0] not in ("grey", "shuffled")}, load("families_damage")
    own = {q: make_road(places, q, True) for q in KINDS}
    print("  public networks, 365 kinds of places, last two layers: place, place under damage, r")
    back = []
    for k, v in sorted(t.items()):
        q, damage, layer = k.split("|")
        if layer in layers[q][-2:]:
            a, b, c = loss(places[q, layer], v, own[q])
            back.append(np.sign(b - a))
            print(f"    {q:10s}{damage:12s}{layer}   {a:.2f} -> {b:.2f}   {c:.2f}")
    print(f"    back {back.count(-1)}, still {back.count(0)}, forward {back.count(1)}")
    back = []
    for f in ("kinds", "breeds", "patterns"):
        own_f = {q: make_road(networks(f), q, True) for q in KINDS}
        for k, v in small.items():
            g, q, damage, layer = k.split("|")
            if g == f and damage in STRONG:
                a, b, _ = loss(small[f"{f}|{q}|normal|{layer}"], v, own_f[q])
                back.append(np.sign(b - a))
    print(f"  objects, breeds, textures, five strong kinds of damage: back {back.count(-1)}, still {back.count(0)}, forward {back.count(1)} of {len(back)}")

    print("  which way does an eye go when one cue is taken away?")
    for damage, what in (("grey 1", "grey pictures: no colour, the first cue"), ("shuffled 4", "squares at random places: no layout, no outline, the last cues")):
        way = [(place(run, "60.00", damage, x), place(run, "60.00", "", x)) for run in ("names", "self") for x in "34"]
        way += [(own[k.split("|")[0]].locate(shape(v))[0], own[k.split("|")[0]].locate(shape(places[k.split("|")[0], k.split("|")[2]]))[0]) for k, v in damaged.items() if k.split("|")[1] == damage]
        move = np.array([b - a for a, b in way])
        print(f"    {what}: forward {(move < 0).sum()}, still {(move == 0).sum()}, back {(move > 0).sum()} of {len(move)}, at most {max(move.max(), 0):.2f} back")

if section("5.3 which pairs become hard"):
    rows = [(f"{run} {damage}", *loss(mine[f"{run}|60.00|{layer}"], mine[f"{run}|60.00|{damage}|{layer}"], by_shape)) for run in ("names", "self") for damage in damages(run, "60.00") for layer in "34"]
    own = {q: make_road(places, q, True) for q in KINDS}
    rows += [(k, *loss(places[k.split("|")[0], k.split("|")[2]], v, own[k.split("|")[0]])) for k, v in damaged.items()]
    first = [ahead(mine[f"{run}|60.00|{layer}"], mine[f"{run}|60.00|{damage}|{layer}"], by_shape) for run in ("names", "self") for damage in damages(run, "60.00") for layer in "34"]
    first += [ahead(places[k.split("|")[0], k.split("|")[2]], v, own[k.split("|")[0]]) for k, v in damaged.items()]
    c = np.array([(a - b, x, y) for (_, a, b, x), y in zip(rows, first) if np.isfinite(x)])
    far = c[c[:, 0] >= 0.2, 1]
    print(f"  {len(c)} cases in which the place moved: correlation of the foretold and the true loss positive in {(c[:, 1] > 0).sum()};  {len(far)} cases that went back by .2 or more: {far.min():.2f} to {far.max():.2f}")
    early = c[c[:, 0] >= 0.2, 2]
    print(f"  the same {len(early)} cases, foretold without a degraded picture (the way to the start of the road): {early.min():.2f} to {early.max():.2f}")
    print(f"  stage 3, 75 % hidden: r {loss(mine['names|60.00|3'], mine['names|60.00|hidden 0.75|3'], by_shape)[2]:.2f}")

if section("6 only a part of the picture is shown"):
    t, both, speed = load("tiles"), [], []
    for q in KINDS:
        own = make_road(places, q, True)
        for layer in layers[q]:
            v = [t[f"{q}|{layer}|{x}"] for x in ("1.0", "0.9", "0.75", "0.5", "0.25", "0.1")]
            s = [own.locate(shape(x))[0] for x in v]
            n = np.log(t[f"left|{q}|{layer}"][1]) / np.log(0.9)
            print(f"    {q:10s}{layer}  N {n:.2f}   places with 100, 90, 75, 50, 25, 10 % of the squares: " + " ".join(f"{x:.2f}" for x in s))
            if s[0] > 0.3:
                speed.append((n, s[0] - s[3]))
            if layer in layers[q][-2:]:
                both.append((r(v[0], own.start), r(v[-1], own.start), r(v[0], own.end), r(v[-1], own.end)))
    x = np.mean(both, 0)
    print(f"  last two layers, all squares -> 10 %: correlation with the start {x[0]:.2f} -> {x[1]:.2f}, with the end {x[2]:.2f} -> {x[3]:.2f}")
    a, b = np.array(speed).T
    print(f"  N and the way back with half of the squares: rank correlation {spearmanr(a, b)[0]:.2f} ({len(speed)} layers)")

if section("7 the end of the road"):
    last = {n: f"{n}|{layer}" for n, layer in (("vgg", 5), ("inception", 5), ("resnet", 4), ("convnext", 4), ("swin", 4), ("vit", 4), ("efficientnet", 4), ("densenet", 4), ("dino", 4), ("clip", 4), ("dinoresnet", 4), ("mae", 4), ("resnet18", 4)) if f"{n}|{layer}" in everything}
    rest = {}
    for n, k in last.items():
        own = make_road(places, n) if n in KINDS else road
        rest[n] = everything[k] - own.at(own.locate(everything[k])[0])
    same = [n for n in last if n not in ("dino", "clip", "dinoresnet", "mae")]  # these learned the 1,000 classes of ImageNet
    print(f"  what the road leaves over in the last layer: r between networks that learned the 1,000 classes {np.mean([r(rest[a], rest[b]) for i, a in enumerate(same) for b in same[i + 1 :]]):.2f}, with the others {np.mean([r(rest[a], rest[b]) for a in same for b in last if b not in same]):.2f}")
