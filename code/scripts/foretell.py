"""How far does every question clear the fog?  Computed from the untrained network alone, and compared with the networks after the training (Section 6.2, Appendix C.12).

    python scripts/foretell.py

Reads results/value.npz (what frozen eyes know about the answers, scripts/value.py), results/learning.npz (names taught from 3,000 to 100,000 pictures), results/taught.npz (the other questions after 20 rounds)
and results/hand.npz (the four eyes made by hand).  They show, before learning, whether the answer is about natural differences: only then is the acuity the computed one, otherwise it is an upper bound (fog/agree.py)."""

import os
import sys

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, HERE)
from fog.agree import Agreement  # noqa: E402
from fog.analysis import FAMILIES, Results, road, typical  # noqa: E402
from fog.law import acuity, fit  # noqa: E402
from fog.price import neutral, reached, slope  # noqa: E402

PICTURES = (3000, 10000, 30000, 100000)


def acuities(R):
    """a function: tables of the three families that were not taught -> acuity"""
    _, d, c = fit(road(R)[1], FAMILIES.index("kinds"))
    return lambda t: float(np.exp(acuity(np.array([typical(t(f)) if f in ("worlds", "patterns", "dishes") else np.nan for f in FAMILIES]), d, c)[0]))


def after(R, see, question, n=100000):
    """acuity after 20 rounds with n pictures;  None: not taught"""
    run = {"names": f"take{n}", "names_100": "hundred" if n == 100000 else "", "names_10": "ten" if n == 100000 else ""}.get(question)
    if run and f"{run}|20|3|worlds" in R.learning:
        return see(lambda f: R.learning[f"{run}|20|3|{f}"])
    key = question if n == 100000 else f"{question} {n}"
    return see(lambda f: R.taught[f"{key}|3|{f}"]) if f"{key}|3|worlds" in R.taught else None


def table(R, n=100000):
    """{question: (H, I_0, acuity computed from the untrained network alone, with the slope over several eyes or None, acuity reached or None)}"""
    see, known, whole, eyes = acuities(R), {}, {}, {}
    for k, v in R.value.items():
        run, pictures, epoch, question = k.split("|")
        known.setdefault((int(pictures), question), {})[run, epoch] = v[1] - v[0]
        whole[question] = v[1]
        if (run, epoch) not in eyes:
            eyes[run, epoch] = see(lambda f: R.learning[f"{run}|{float(epoch):g}|3|{f}"]) ** 2
    start = eyes["names", "0.00"]
    first = lambda q: float(np.mean([v for (_, epoch), v in known[100000, q].items() if float(epoch) == 0]))  # noqa: E731

    def value(question, pictures, at):
        q = known[pictures, question]
        runs = [r for r in neutral(question) if sum(k[0] == r for k in q) >= 3]
        return np.mean([slope(*zip(*sorted((eyes[k], v) for k, v in q.items() if k[0] == r)), at) for r in runs])

    g2 = {m: after(R, see, "names", m) ** 2 for m in PICTURES}
    alone, several = [(g2[m], m * first("names") / start) for m in PICTURES], [(g2[m], m * value("names", m, g2[m])) for m in PICTURES]
    out = {}
    for pictures, question in known:
        if pictures == n and question != "names":
            a = reached(lambda t: n * max(first(question), 0) / start, alone, start)  # noqa: B023
            if first(question) > 1e-3:
                a = min(a, start * whole[question] / first(question))  # nobody can know more than the answer:  v g^2 <= H
            s = reached(lambda t: n * value(question, n, t), several, start) ** 0.5 if len(known[pictures, question]) > 2 else None  # noqa: B023
            out[question] = (whole[question], first(question), a**0.5, s, after(R, see, question, n))
    return out


if __name__ == "__main__":
    R = Results(os.path.join(HERE, "results"))
    A = Agreement(R.hand, acuities(R))
    print("natural differences, share of every cue:", dict(zip(("colour", "layout", "texture", "outline"), (A.g2 / A.g2.sum()).round(2).tolist())))
    for n in (100000, 30000, 10000):
        print(f"{n} pictures\n   question             H     I_0   I_0/H   value: spread  limit         computed   reached   difference   (several eyes)")
        for q, (h, i, a, s, r) in sorted(table(R, n).items(), key=lambda t: (not A.same(t[0]), -(t[1][4] or 0))):
            if r:
                w = A.spread(q)
                print(f"   {q:18s} {h:5.2f}   {i:5.2f}   {max(i, 0) / h:5.0%}   {'  none' if w is None else f'{w:6.2f}'}         {A.limit(q):.2f}  {'same     ' if A.same(q) else 'different'}  {a:8.2f}   {r:7.2f}   {r / a - 1:+10.0%}   {f'({s:.2f}, {r / s - 1:+.0%})' if s else ''}")
