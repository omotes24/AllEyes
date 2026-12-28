"""Can the computation of Section 6.2 be trusted for a question?  Tested before learning (Appendix B.7).

Natural differences show in every cue in the same proportion.  Eyes that use one cue each (fog/eyes.py) must then find the same value for a question:

    v = I / g^2          I: nats that the eye knows about the answer,  g: its acuity

    spread               standard deviation of log v over the four eyes
    limit                95% point of the spread of natural questions with as many answers: which of C of the 17 worlds?  (C drawn at random; at most 17)

spread <= limit: the acuity after learning is the computed one.  spread > limit: the answer is not about natural differences only, and the computed acuity is an upper bound.
A shortcut that no eye sees before learning is not found in this way (names_100_faint)."""

import numpy as np

EYES = ("colour", "layout", "texture", "outline")
LEAST = 1e-3  # nats: less than this cannot be told from nothing
ANSWERS = {"animal": 2, "meaning_2": 2, "blurred": 2, "lighter": 2, "turned": 4, "blur": 8, "blur_weak": 8, "noise": 8, "part": 9, "looks_10": 10, "names_10": 10, "mixed_10": 10, "meaning_10": 10}  # all others: more than 17
WORLDS = 17


class Agreement:
    """hand: results/hand.npz, "<eye>|<question>": [loss, loss without looking, share of right answers] and "<eye>|<family>": d'^2 of its pairs;  acuities: a function, tables of the families -> acuity"""

    def __init__(self, hand, acuities):
        self.hand = hand
        self.g2 = np.array([acuities(lambda f: hand[f"{e}|{f}"]) ** 2 for e in EYES])  # noqa: B023
        self.worlds = np.zeros((len(EYES), WORLDS, WORLDS))
        i, j = np.triu_indices(WORLDS, 1)
        for k, e in enumerate(EYES):
            self.worlds[k, i, j] = self.worlds[k, j, i] = hand[f"{e}|worlds"]
        self.limits = {}

    def knows(self, question):
        """nats that every eye knows about the answer"""
        return np.array([float(self.hand[f"{e}|{question}"][1] - self.hand[f"{e}|{question}"][0]) for e in EYES])

    def shares(self, question):
        """the same as shares of their sum;  for natural questions about g2 / g2.sum()"""
        i = np.maximum(self.knows(question), 0)
        return i / i.sum()

    def values(self, question):
        return np.maximum(self.knows(question), LEAST) / self.g2

    def spread(self, question):
        """None: no eye knows anything, the value is zero for all of them"""
        return None if (self.knows(question) < LEAST).all() else float(np.std(np.log(self.values(question))))

    def limit(self, question, draws=20000):
        c = min(ANSWERS.get(question, WORLDS), WORLDS)
        if c not in self.limits:
            u, v = np.triu_indices(WORLDS if c == 2 else c, 1)
            if c in (2, WORLDS):  # all pairs, or all worlds at once
                d = self.worlds[:, u, v] if c == 2 else self.worlds[:, u, v].mean(1, keepdims=True)
            else:
                chosen = np.argsort(np.random.default_rng(0).random((draws, WORLDS)), axis=1)[:, :c]
                d = np.stack([t[chosen[:, u], chosen[:, v]].mean(1) for t in self.worlds])
            nats = d * (1 - 1 / c) / 4  # proposition 5 for equally frequent answers
            self.limits[c] = float(np.quantile(np.std(np.log(np.maximum(nats, LEAST) / self.g2[:, None]), axis=0), 0.95))
        return self.limits[c]

    def same(self, question):
        s = self.spread(question)
        return s is None or s <= self.limit(question)
