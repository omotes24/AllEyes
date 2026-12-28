"""One table of differences for all conditions, or one for each?  (Section 4.2, Appendix C.5)      python scripts/people.py <raw-data of bethgelab/model-vs-human>"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fog.choice import EXPERIMENTS, KINDS, answers, fit, held_out  # noqa: E402

conditions, n = answers(sys.argv[1])
right = np.array([np.trace(x) / x.sum() for x in n.sum(1)])
print(len(conditions), "conditions,", int(n.sum()), "answers, right:", right.min().round(2), "to", right.max().round(2))
one = np.zeros(len(conditions), int)
ways = {
    "all pairs alike": (one, True),
    "one table (the law)": (one, False),
    "one table per experiment": (np.array([EXPERIMENTS.index(e) for e, _ in conditions]), False),
    "one table per condition": (np.arange(len(conditions)), False),
}
for name, (table_of, alike) in ways.items():  # every way with the penalty that suits it best
    print(f"{name:26s} log-likelihood per answer {max(held_out(n, table_of, p, alike) for p in (0.3, 1, 3, 10, 30, 100)):.3f}", flush=True)
g, b, d = fit(n.sum(1), one, 1.0)
clear, poor = [fit(n[k].sum(1), one[k], 1.0)[2][0][np.triu_indices(16, 1)] for k in (right >= 0.75, (right >= 0.15) & (right < 0.65))]
print("differences from clear and from poor conditions, r of the logarithms:", np.corrcoef(np.log(clear), np.log(poor))[0, 1].round(2))
os.makedirs("results", exist_ok=True)
np.savez("results/people.npz", delta=d[0], g=g, b=b, kinds=np.array(KINDS), conditions=np.array(conditions), right=right, clear=clear, poor=poor)
