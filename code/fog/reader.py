"""The head that reads the answers from the features of a frozen eye (Section 6.2, Appendix B.7)"""

import numpy as np
import torch
import torch.nn.functional as F


def split(n, take, device):
    """masks over the n pictures: those that teach the head (nine tenths of `take`; 0: of all), those that judge it (a tenth of all)"""
    order = torch.randperm(n, device=device, generator=torch.Generator(device).manual_seed(5))
    judge = torch.zeros(n, dtype=torch.bool, device=device)
    judge[order[: n // 10]] = True
    teach = torch.zeros_like(judge)
    teach[torch.from_numpy(np.random.RandomState(7).permutation(n)[: take or n]).to(device)] = True
    return teach & ~judge, judge


def linear(v, y, count, teach, judge, few=False):
    """the best linear head: softmax regression with the penalty that does best for the pictures that judge;  v [views, n, dim], y [views, n] -> loss, loss without looking, share of right answers"""
    device = v.device
    x, t, u, s = v[:, teach].flatten(0, 1), y[:, teach].flatten(), v[:, judge].flatten(0, 1), y[:, judge].flatten()
    m, d = x.mean(0), x.std(0).clamp_min(1e-6)
    x, u = (x - m) / d, (u - m) / d
    prior = torch.log((torch.bincount(t, minlength=count).float() + 1) / (len(t) + count))
    w, b = torch.zeros(count, x.shape[1], device=device), prior.clone()
    blind, best, step = float(F.nll_loss(prior.expand(len(s), count), s)), (9e9, 0), max(2000, min(60000, 40000000 // count))
    w.requires_grad_(), b.requires_grad_()
    for penalty in ((3, 1, 0.3) if few else ()) + (0.1, 0.03, 0.01, 0.003, 0.001, 0.0003):
        opt = torch.optim.LBFGS([w, b], max_iter=25, history_size=8, line_search_fn="strong_wolfe", tolerance_change=1e-6)

        def loss():
            opt.zero_grad()
            total = 0
            for i in range(0, len(x), step):
                q = F.cross_entropy(x[i : i + step] @ w.T + b, t[i : i + step], reduction="sum") / len(x)
                q.backward()
                total += float(q)
            q = penalty / 2 * w.square().sum()
            q.backward()
            return torch.tensor(total + float(q))

        opt.step(loss)
        with torch.no_grad():
            o = u @ w.T + b
            now, right = float(F.cross_entropy(o, s)), float((o.argmax(1) == s).float().mean())
        if now < best[0] - 1e-4:
            best = (now, right)
        elif now > best[0] + 0.01:
            break
    return best[0], blind, best[1]
