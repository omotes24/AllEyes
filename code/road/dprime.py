"""How well can two groups of images be told apart?  (Section 3, Appendix B.3)

    d'^2 = (m_X - m_Y)^T [(S_X + S_Y) / 2]^-1 (m_X - m_Y)

m and S are the mean and the covariance of the features of a group.  A linear change of the features leaves d' as it is.
The two factors of the difference come from different halves of the images, so the estimate has no bias."""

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


def plain(x, groups):
    """squared distances of the means [n, n], without bias, in units of the mean variance within the groups;  every channel has variance 1, nothing is whitened (Appendix C.2)"""
    m = torch.stack([torch.stack([x[g][0::2].mean(0), x[g][1::2].mean(0)]) for g in groups])
    within = sum((x[g] - x[g].mean(0)).square().sum() for g in groups) / (sum(g.stop - g.start for g in groups) - len(groups))
    c = m[:, 0] @ m[:, 1].T
    q = c.diagonal()
    return (q[:, None] + q[None] - c - c.T) / within
