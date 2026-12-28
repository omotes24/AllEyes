"""The main numbers of the paper from the tables in results/ (numpy and scipy, no pictures, no network, about a minute).      python scripts/recompute.py"""

import os
import sys

import numpy as np
from scipy.stats import norm

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, HERE)
from fog.analysis import FAMILIES, Results, compared, conditions, differences, everyone, kind, left_out, log_d, normal, ranks, road, shares, typical  # noqa: E402
from fog.law import acuity, fit  # noqa: E402

R = Results(os.path.join(HERE, "results"))
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))  # noqa: E731
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731


def say(section, text):
    print(f"{section:5s} {text}", flush=True)


# 4.1  other ways of showing the pictures
C = [v for k, v in conditions(R).items() if k[2] != "channels"]
f, e, s, c = np.array(C).T
say("4.1", f"{len(C)} cases: correlation {np.median(c):.2f}, spread {np.median(e):.0%}, ratio of the spreads {np.median(s):.2f} ({np.percentile(s, 10):.2f}-{np.percentile(s, 90):.2f})")

# 4.1  other observers
E, N = everyone(R), normal(R)
o, w, rest = shares(E)
say("4.1", f"{len(E)} observers, {len(E) * 136} values: {o:.0%} by the observer, {w:.0%} by the pair, {rest:.0%} left")
learned = differences({k: v for k, v in N.items() if "0|" not in k})
say("4.1", f"networks before learning against the differences from learned ones: r {np.median([r(v, learned) for k, v in N.items() if '0|' in k and not k.startswith('dino0')]):.2f}")

# 4.1  other kinds of differences
L = left_out(R)
say("4.1", f"error of a family that was left out: {rms([x[3] for x in L if x[2] < 5]):.0%} for acuities below 5, {rms([x[3] for x in L if x[2] >= 5]):.0%} above")

# 4.2  people
P, upper = R.people, np.triu_indices(16, 1)
people, groups = np.log(P["delta"][upper]), {}
for k, v in normal(R, "kinds").items():
    if not k.endswith("|all"):
        groups.setdefault(k.split("|")[0], []).append(v - v.mean())
say("4.2", f"people and networks: r {r(people, np.mean([np.mean(v, 0) for v in groups.values()], 0)):.2f}, networks before learning {r(people, np.mean([np.mean(v, 0) for k, v in groups.items() if k.endswith('0')], 0)):.2f}")

# 4.3  observers and worlds that were never used: the differences from the networks of the paper, the acuity from the 17 old worlds
i, j = np.triu_indices(25, 1)
old, photos = (i < 17) & (j < 17), (j >= 17) & (j < 20)
used = ("vgg", "inception", "dino", "clip", "vae", "church", "adm", "vgg0", "inception0")
relative = lambda n: "small" if n.startswith("small") else "adm" if n == "bedroom" else n.rstrip("0")  # noqa: E731
U = {k: log_d(v) for k, v in R.unseen.items() if not k.startswith("even")}


def known(without):
    groups = {}
    for k, v in U.items():
        n = k.split("|")[0]
        if n in used and relative(n) != without:
            groups.setdefault(relative(n), []).append(v - v[old].mean())
    return np.mean([np.mean(v, 0) for v in groups.values()], 0)


tables = {q: known(q) for q in {relative(k.split("|")[0]) for k in U}}


def miss(k, pairs):
    d = U[k] - tables[relative(k.split("|")[0])]
    return rms((d - d[old].mean())[pairs])


single = [k for k in U if not k.endswith("|all")]
say("4.3", f"{len(single)} observers, {photos.sum()} pairs with photographs that were never used: error {np.median([miss(k, photos) for k in single]):.0%}, the 136 old pairs {np.median([miss(k, old) for k in single]):.0%}")
say("4.3", "networks that were never used, old pairs: " + ", ".join(f"{n} {miss(n + '|all', old):.0%}" for n in ("iddpm64", "edm2", "bedroom", "dit") if n + "|all" in U))

# 5.2  eyes that see one aspect only
for family in ("worlds", "kinds", "patterns", "breeds", "dishes"):
    groups = {}
    for k, v in normal(R, family).items():
        if not k.endswith("|all"):
            groups.setdefault(kind(k), []).append(v - v.mean())
    shared = np.mean([np.mean(v, 0) for v in groups.values()], 0)
    eyes = {q: r(log_d(R.aspects[f"{family}|{q}"]), shared) for q in ("colour", "layout", "texture", "outline", "colour+layout+texture+outline")}
    say("5.2", f"{family}: correlation with the networks " + ", ".join(f"{q} {v:.2f}" for q, v in eyes.items()))
q = ("colour", "layout", "texture")
union, added = R.aspects["worlds|" + "+".join(q) + "|full"], sum(np.clip(R.aspects[f"worlds|{a}|full"], 0, None) for a in q)
ratio = np.log(union / added)[(union > 0.2) & (added > 0.2)] / 2
say("5.2", f"three aspects read together against the sum of the evidence: {np.exp(ratio.mean()):.2f}, spread {ratio.std():.0%}")

# C.1, 5.2  what is lost adds up; the error grows with one constant
two = {}
for k, v in R.conditions.items():
    family, net, name, layer = k.split("|")
    if family.endswith("(2)") and layer != "all" and name.count(" + ") == 1:
        base = R.conditions[f"{family}|{net}|normal|{layer}"]
        one = np.prod([compared(base, R.conditions[f"{family}|{net}|{x}|{layer}"])[0] for x in name.split(" + ")])
        two.setdefault("contrast" in name and "noise" in name, []).append(compared(base, v)[0] / one)
say("C.1", f"two conditions at once: {np.median(two[False]):.2f} of the product ({len(two[False])} cases); contrast and noise: {np.median(two[True]):.2f}")
g, e = np.array([(x[0], x[1]) for x in C if x[0] < 0.98]).T
x = np.sqrt(1 / g**2 - 1)
kappa = np.exp(np.log(e / x).mean())
say("5.2", f"kappa {kappa:.2f}, as if every difference had {1 / (4 * kappa**2):.0f} independent causes, correlation {r(np.log(x), np.log(e)):.2f} ({len(g)} cases)")

# 5.3  worlds made of k causes: how many causes does the error correspond to?
def number(cases):
    """tables (seen normally, under a condition) -> number of independent causes, 1 / (4 kappa^2)"""
    v = []
    for a, b in cases:
        ok = (a > 1) & (b > 0.05)
        x = np.log(b[ok] / a[ok]) / 2
        if np.exp(x.mean()) < 0.98:
            v.append(np.log(x.std() / np.sqrt(np.exp(-2 * x.mean()) - 1)))
    return 1 / (4 * np.exp(np.mean(v)) ** 2)


made, nature = {}, []
for k, v in R.causes.items():
    net, number_of_causes, draw, name, layer = k.split("|")
    if name != "normal":
        made.setdefault(int(number_of_causes), []).append((R.causes[f"{net}|{number_of_causes}|{draw}|normal|{layer}"], v))
for net in sorted({k.split("|")[0] for k in R.causes}):
    family = "worlds (2)" if f"worlds (2)|{net}|normal|1" in R.conditions else "worlds"
    for name in ("grey 1", "blur 2", "contrast 0.1", "noise 0.2"):
        for layer in "12345":
            if f"{family}|{net}|{name}|{layer}" in R.conditions:
                nature.append((R.conditions[f"{family}|{net}|normal|{layer}"], R.conditions[f"{family}|{net}|{name}|{layer}"]))
say("5.3", "causes counted from the error: " + ", ".join(f"{number(v):.1f} for {k} laid over" for k, v in sorted(made.items())) + f"; natural worlds {number(nature):.1f}")

# 6  learning
runs = sorted({k.split("|")[0] for k in R.learning})
names, a = road(R)
_, d, ceiling = fit(a, FAMILIES.index("kinds"))
for run in runs:
    last = max(float(k.split("|")[1]) for k in R.learning if k.startswith(run + "|"))
    gain = {f: np.exp(typical(R.learning[f"{run}|{last:g}|3|{f}"]) - typical(R.learning[f"{run}|0|3|{f}"])) for f in ("worlds", "patterns", "dishes", "breeds", "kinds")}
    sight = [np.exp(acuity(np.array([typical(R.learning[f"{run}|{q}|3|{f}"]) if f in ("worlds", "patterns", "dishes") else np.nan for f in FAMILIES]), d, ceiling)[0]) for q in ("0", f"{last:g}")]
    say("6", f"{run:10s} d' after / before: " + ", ".join(f"{f} {v:.2f}" for f, v in gain.items()) + f"; acuity {sight[0]:.1f} -> {sight[1]:.1f}")

# 6.2  which question clears the fog best?  computed from the untrained network alone
sys.path.insert(0, os.path.join(HERE, "scripts"))
from foretell import acuities, table  # noqa: E402
from fog.agree import Agreement  # noqa: E402
from scaling import exponents  # noqa: E402

HIDDEN = "names_100_faint"  # stripes so faint that no eye sees them before learning
test = Agreement(R.hand, acuities(R))
for n in (100000, 30000, 10000):
    F_ = {q: v for q, v in table(R, n).items() if v[4]}
    A = np.array([(v[2], v[4]) for q, v in F_.items() if test.same(q) and q != HIDDEN])
    if len(A):
        off = A[:, 1] / A[:, 0] - 1
        say("6.2", f"{n} pictures, {len(A)} questions with the same value for all four eyes: reached / computed - 1 typically {np.median(np.abs(off)):.0%}, from {off.min():+.0%} to {off.max():+.0%}" + (f", correlation {r(A[:, 0], A[:, 1]):.2f}" if len(A) > 4 else ""))
    B = {q: v for q, v in F_.items() if not test.same(q)}
    if B:
        say("6.2", f"{n} pictures, {len(B)} questions with different values (upper bound -> reached): " + ", ".join(f"{q} {v[2]:.2f} -> {v[4]:.2f}" for q, v in B.items()))
    if HIDDEN in F_:
        say("6.2", f"a shortcut that no eye sees before learning ({HIDDEN}): {F_[HIDDEN][2]:.2f} -> {F_[HIDDEN][4]:.2f}")

# 6.3  why errors fall as a power of the number of pictures
for question in ("names", "names_10"):
    _, b, delta, measured, law = exponents(R, question)
    fifths = np.quantile(delta, np.linspace(0, 1, 6))
    ends = [np.median(v[k]) for k in (delta <= fifths[1], delta >= fifths[-2]) for v in (measured, law)]
    say("6.3", f"{question}: evidence grows by {b:.1f} log N; exponent of the nearest fifth of {len(delta)} pairs {ends[0]:.2f} (from delta {ends[1]:.2f}), of the farthest {ends[2]:.2f} ({ends[3]:.2f})")

# 7  one measured pair fixes the rest
D = {k0: differences(N, k0) for k0 in {kind(k) for k in E}}
error = [np.sqrt((((v - D[kind(k)]) - (v - D[kind(k)])[i]) ** 2).sum() / 135) for k, v in E.items() for i in range(136)]
say("7", f"error of the other 135 pairs after one measurement: {np.median(error):.0%}")

# 7.1  tasks with names
for task in ("dishes", "breeds", "patterns"):
    keys = [k for k in R.accuracy[task] if k in N and not k.endswith("|all")]
    say("7.1", f"{task}: rank correlation of the accuracy with the typical d' of the 17 worlds {r(ranks([N[k].mean() for k in keys]), ranks([R.accuracy[task][k] for k in keys])):.2f}")

# 7.2  an unknown world, after one example
pairs = list(zip(*np.triu_indices(17, 1)))
first, others = [pairs.index((0, j)) for j in range(1, 17)], [i for i, p in enumerate(pairs) if p[0] != 0]
auroc = lambda d: norm.cdf(d**2 / np.sqrt(2 * (d**2 + 150)))  # noqa: E731
own, one, plain = [], [], []
for k, worlds in R.oneshot.items():
    seen = np.array([v[0] for v in worlds.values()])
    own.append(np.abs(auroc(np.exp(log_d(R.normal[f"worlds|{k}"])[first])) - seen).mean())
    p = differences(N, kind(k))
    one.append([np.abs(auroc(np.exp((N[k] - p)[i] + p[first])) - seen).mean() for i in others])
    plain.append(np.mean([v[3] for v in worlds.values()]))
say("7.2", f"AUROC after one example: error {np.mean(own):.2f} from the d' of the pair itself, {np.median(np.mean(one, 0)):.2f} from one unrelated pair; without examples (Mahalanobis) AUROC {np.mean(plain):.2f}")


# 7.3  units
def agreement(tables):
    keys = list(tables)
    return np.median([r(ranks(tables[a]), ranks(tables[b])) for i, a in enumerate(keys) for b in keys[i + 1 :] if kind(a) != kind(b)])


say("7.3", f"order of the 136 pairs, two networks: rank correlation {agreement(R.fid):.2f} by the FID, {agreement({k: N[k] for k in R.fid}):.2f} by d'")
for m, name in (("fid", "FID"), ("d", "d'")):
    T = {k.split("|")[1]: v for k, v in R.generated.items() if k.startswith(m + "|")}
    nets, n = list(T), len(R.generated["settings"])
    turned = [np.sign(T[a][i] - T[a][j]) != np.sign(T[b][i] - T[b][j]) for x, a in enumerate(nets) for b in nets[x + 1 :] if kind(a) != kind(b) for i in range(n) for j in range(i + 1, n)]
    say("7.3", f"generated pictures, two settings and two networks: the order is reversed in {np.mean(turned):.0%} of {len(turned)} cases by {name}")
