"""S15 metric core (framework "Metrics"): weighted ranking and area metrics that a catchment bootstrap can reuse, plus
Brier score, reliability bins, Moran's I of residuals and Holm's correction.

Scores are ranked once per model and unit into tie groups (highest score first); a bootstrap draw only changes the node
weights (how often each node's catchment was drawn), so every metric is a weighted sum over groups:
  AUC      sum_g pos_g (neg below g + neg_g / 2) / (W_pos W_neg)            (ties count one half)
  SR-AUC   area under the success-rate curve (Chung and Fabbri 2003): x = share of hill area ranked at or above,
           y = share of landslides (initiation points) captured; ties share their area evenly
  capture  share of landslides in the top k % of hill area, linear inside a tie group (expected value over orders)
"""
import numpy as np
import scipy.sparse as sp

CAPS = (0.01, 0.05, 0.10, 0.20)


class Ranked:
    """One model's scores on one unit's nodes, as tie groups in descending order."""

    def __init__(self, score):
        u, inv = np.unique(-np.asarray(score, np.float64), return_inverse=True)
        self.ng = len(u)
        self.G = sp.csr_matrix((np.ones(len(inv)), (np.arange(len(inv)), inv)), shape=(len(inv), self.ng))

    def sums(self, W, v):
        """Per-group sums of W * v; W is (B, n) or (n,)."""
        W = np.atleast_2d(W)
        return np.asarray((self.G.T @ (W * v).T).T)


def metrics(R, W, y, pts, area, caps=CAPS):
    """dict of (B,) arrays: auc, sr_auc, cap01 ... cap20 for weights W (B, n)."""
    W = np.atleast_2d(W).astype(np.float64)
    pos, neg = R.sums(W, y), R.sums(W, 1 - y)
    Wp, Wn = pos.sum(1), neg.sum(1)
    cneg = np.cumsum(neg, 1)
    auc = (pos * (Wn[:, None] - cneg + 0.5 * neg)).sum(1) / (Wp * Wn)
    A, P = R.sums(W, area), R.sums(W, pts)
    At, Pt = A.sum(1), P.sum(1)
    cA, cP = np.cumsum(A, 1), np.cumsum(P, 1)
    sr = (A * (cP - 0.5 * P)).sum(1) / (At * Pt)
    out = {"auc": auc, "sr_auc": sr}
    xs = np.c_[np.zeros(len(W)), cA / At[:, None]]
    ys = np.c_[np.zeros(len(W)), cP / Pt[:, None]]
    cap = np.stack([np.interp(caps, xs[b], ys[b]) for b in range(len(W))])
    for j, k in enumerate(caps):
        out[f"cap{round(k * 100):02d}"] = cap[:, j]
    return out


def cluster_weights(clusters, B, rng):
    """(B, n) node weights: each row resamples the unit's catchments with replacement (paired across models)."""
    cl, inv = np.unique(clusters, return_inverse=True)
    counts = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=B)
    return counts[:, inv].astype(np.float32)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def reliability(p, y, bins=10):
    """Equal-count bins of predicted probability: mean prediction, observed rate, count."""
    o = np.argsort(p, kind="stable")
    rows = []
    for k, idx in enumerate(np.array_split(o, bins)):
        rows.append({"bin": k, "p_mean": float(p[idx].mean()), "obs_rate": float(y[idx].mean()), "n": len(idx)})
    return rows


def morans_i(r, A, perms=999, rng=None):
    """Moran's I of residuals r over a symmetric binary adjacency A (csr, nodes in r's order); pseudo p from
    `perms` permutations (one-sided, positive autocorrelation)."""
    rng = rng or np.random.default_rng(0)
    z = r - r.mean()
    S0 = A.sum()
    if S0 == 0:
        return np.nan, np.nan
    n = len(z)
    I = n / S0 * (z @ (A @ z)) / (z @ z)
    Ip = []
    for k in range(0, perms, 100):  # chunks keep a 60k-node unit under ~50 MB
        Z = np.stack([rng.permutation(z) for _ in range(min(100, perms - k))], 1)
        Ip.append(n / S0 * np.einsum("ij,ij->j", Z, A @ Z) / (z @ z))
    return float(I), float((1 + (np.concatenate(Ip) >= I).sum()) / (perms + 1))


def holm(p):
    """Holm-adjusted p values (step-down, monotone)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


def boot_p(delta):
    """Two-sided bootstrap p value for a difference: twice the smaller tail share around zero."""
    B = len(delta)
    lo, hi = (delta <= 0).sum(), (delta >= 0).sum()
    return float(min(1, 2 * (min(lo, hi) + 1) / (B + 1)))
