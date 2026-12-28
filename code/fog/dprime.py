"""How well can two groups of images be told apart?  (Section 3.2, Appendix B.4)

    d'^2 = (m_X - m_Y)^T [(S_X + S_Y) / 2]^-1 (m_X - m_Y)

m and S are the mean and the covariance of the features of a group. No other quantity made of the difference of the means and of one covariance is
free of the units of the features (Proposition 1). The two factors of the difference come from different halves of the images, so the estimate has no bias."""

import torch


def components(x, k=150):
    """features x [N, D] -> the first k principal components [N, k], each with variance 1;  every channel is brought to mean 0 and variance 1 first"""
    x = x.double() - x.double().mean(0)
    s = x.std(0)
    x = x[:, s > 1e-6 * s.max()] / s[s > 1e-6 * s.max()]
    w, u = torch.linalg.eigh(x.T @ x / len(x))
    w, u = w.flip(0), u.flip(1)
    k = int(min(k, (w > 1e-8 * w[0]).sum()))
    return x @ u[:, :k] / w[:k].sqrt()


def halves(p, groups):
    """means [n, 2, k], covariances [n, k, k] and sizes [n] of the groups (slices of p); the mean of a half is taken off before its covariance"""
    means, covariances, sizes = [], [], []
    for g in groups:
        a, b = p[g][0::2], p[g][1::2]
        ra, rb = a - a.mean(0), b - b.mean(0)
        means.append(torch.stack([a.mean(0), b.mean(0)]))
        covariances.append((ra.T @ ra + rb.T @ rb) / (len(a) + len(b) - 2))
        sizes.append(len(a) + len(b))
    return torch.stack(means), torch.stack(covariances), torch.tensor(sizes, device=p.device, dtype=p.dtype)


def separations(p, groups):
    """table [n, n] of d'^2;  the covariance of a pair is the mean of the two (groups with several hundred images)"""
    n, k = len(groups), p.shape[1]
    means, covariances, sizes = halves(p, groups)
    table = torch.zeros(n, n, dtype=p.dtype, device=p.device)
    for i in range(n - 1):
        j = torch.arange(i + 1, n, device=p.device)
        d = means[i][None] - means[j]
        freedom = sizes[i] + sizes[j] - 4
        s = torch.linalg.solve((covariances[i] + covariances[j]) / 2, d[:, 1][..., None])[..., 0]
        table[i, j] = (d[:, 0] * s).sum(1) * (freedom - k - 1) / freedom
    return table + table.T


def tied(p, groups):
    """the same with one covariance for all groups (many groups with about 100 images each)"""
    k = p.shape[1]
    means, covariances, sizes = halves(p, groups)
    weight = sizes - 2
    freedom = weight.sum()
    pooled = (covariances * weight[:, None, None]).sum(0) / freedom
    a = torch.linalg.solve(pooled, means[:, 1].T)
    cross = means[:, 0] @ a
    q = cross.diagonal()
    return (q[:, None] + q[None] - cross - cross.T) * (freedom - k - 1) / freedom


def reader(p, groups):
    """accuracy of the plain linear reader of the names of the groups: class means and one covariance from one half, tested on the other"""
    y = torch.cat([torch.full((g.stop - g.start,), i, device=p.device) for i, g in enumerate(groups)])
    half = torch.cat([torch.arange(g.stop - g.start, device=p.device) % 2 for g in groups])
    p, right = p[groups[0].start : groups[-1].stop], []
    for h in (0, 1):
        fit, test = half == h, half != h
        m = torch.stack([p[fit & (y == i)].mean(0) for i in range(len(groups))])
        r = p[fit] - m[y[fit]]
        s = r.T @ r / (len(r) - len(groups))
        s = s + 1e-3 * s.diagonal().mean() * torch.eye(len(s), dtype=s.dtype, device=s.device)
        w = torch.linalg.solve(s, m.T)
        right.append(((p[test] @ w - 0.5 * (m.T * w).sum(0)).argmax(1) == y[test]).double().mean())
    return float(sum(right) / 2)
