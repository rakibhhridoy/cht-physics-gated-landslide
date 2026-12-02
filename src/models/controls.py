"""Generic graph controls and the node perceptron (ladder rungs G1-G4 and the MLP of B1/B2; S11, S13), on the same
problem as the physics-guided GNN (src/models/pgnn.py: node features, edges, physics-guided negatives, folds).

  mlp    two-to-four-layer perceptron, no edges ('full' = the screened stack, 'b16' = the 16 baseline covariates)
  gcn    GCNConv over adjacency (G1)            sage  SAGEConv over adjacency (G2)
  gat    GATConv (4 heads) over adjacency + flow (G3)
  rgcn   RGCNConv over adjacency, flow down, flow up and channel (4 relations; G4)
Searched (config/tuner.yaml, shared nn space): width, layers, dropout, learning rate, weight decay. Full-batch,
class-weighted BCE, a fixed EPOCHS for every fit (no early stopping, as for every tuned model). Inductive as the
physics GNN: edges crossing the held-out set are cut and nodes one hop from it neither train nor score.

  python -m src.models.controls --smoke
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch_geometric.nn import GATConv, GCNConv, RGCNConv, SAGEConv
from torch_geometric.utils import to_undirected

from src.models import data as D
from src.models.pgnn import DEV, Problem

EPOCHS = 200
KINDS = ("mlp", "gcn", "sage", "gat", "rgcn")


class Net(torch.nn.Module):
    def __init__(self, kind, nin, width, layers, dropout):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        mk = {"mlp": lambda a, b: torch.nn.Linear(a, b), "gcn": GCNConv, "sage": SAGEConv,
              "gat": lambda a, b: GATConv(a, b // 4, heads=4), "rgcn": lambda a, b: RGCNConv(a, b, 4)}[kind]
        w = 4 * max(1, width // 4) if kind == "gat" else width  # GAT: width split over 4 heads
        self.layers = torch.nn.ModuleList([mk(nin if i == 0 else w, w) for i in range(layers)])
        self.out = torch.nn.Linear(w, 1)

    def forward(self, x, ei, et):
        z = x
        for i, l in enumerate(self.layers):
            z = l(z) if self.kind == "mlp" else (l(z, ei, et) if self.kind == "rgcn" else l(z, ei))
            z = F.dropout(F.relu(z), self.dropout, self.training)
        return self.out(z).squeeze(-1)


def graph(P, kind, held):
    """Edge index (and relation types for R-GCN) with every edge across `held` cut; nodes next to a cut edge."""
    N = P.N
    keep, near = {}, np.zeros(N, bool)
    for n, (s, t, _) in P.E.items():
        cr = held[s] != held[t]
        keep[n] = ~cr
        near[s[cr]] = True
        near[t[cr]] = True
    if kind == "mlp":
        return torch.empty((2, 0), dtype=torch.long, device=DEV), None, near

    def ei(n, undirected):
        e = torch.tensor(np.vstack([P.E[n][0][keep[n]], P.E[n][1][keep[n]]]), dtype=torch.long)
        return to_undirected(e, num_nodes=N) if undirected else e
    if kind in ("gcn", "sage"):
        return ei("adj", True).to(DEV), None, near
    if kind == "gat":
        return to_undirected(torch.cat([ei("adj", False), ei("flow", False)], 1), num_nodes=N).to(DEV), None, near
    fl = ei("flow", False)
    rel = [(ei("adj", True), 0), (fl, 1), (fl.flip(0), 2), (ei("chan", True), 3)]
    e = torch.cat([r[0] for r in rel], 1)
    t = torch.cat([torch.full((r[0].shape[1],), r[1], dtype=torch.long) for r in rel])
    return e.to(DEV), t.to(DEV), near


def fit_predict(*a, **kw):
    """One fit; on CUDA out of memory (wide GAT/R-GCN fits coinciding on the shared GPU) wait and refit from scratch."""
    for t in range(30):
        try:
            return _fit_predict(*a, **kw)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  CUDA out of memory, refit in 30 s (try {t + 1})", flush=True)
            time.sleep(30)
    return _fit_predict(*a, **kw)


def _fit_predict(P, kind, params, held, train_ids, train_y, seed, inputs="full", epochs=EPOCHS):
    torch.manual_seed(seed)
    ei, et, near = graph(P, kind, held)
    label = np.full(P.N, -1.0, np.float32)
    label[train_ids] = train_y
    trn = np.flatnonzero((label >= 0) & ~held & ~near)
    Xr = P.X_b16 if inputs == "b16" else P.X_raw
    ti = torch.tensor(trn, device=DEV)
    mu, sd = Xr[ti].mean(0), Xr[ti].std(0) + 1e-6
    X = ((Xr - mu) / sd).clamp(-5, 5)
    y = torch.tensor(label, device=DEV)
    pw = torch.tensor(float((label[trn] == 0).sum() / max((label[trn] == 1).sum(), 1)), device=DEV)
    net = Net(kind, X.shape[1], int(params["width"]), int(params["layers"]), float(params["dropout"])).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(X, ei, et)[ti], y[ti], pos_weight=pw).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(X, ei, et).cpu().numpy()


def inner_objective(P, kind, inputs, outer, seed=0):
    d = P.d
    sets = [(D.training_set(P.key, d, tr, seed)[:2], held, va) for tr, va, held in D.inner_splits(d, outer)]

    def f(params):
        aucs, briers = [], []
        for (ids, y), held, va in sets:
            s = fit_predict(P, kind, params, held, ids, y, seed, inputs)[va]
            if not np.isfinite(s).all():  # diverged fit: scored as chance so the search goes on
                print(f"  diverged (non-finite logits): {params}", flush=True)
                return 0.5, 0.25
            yy = d.positive.to_numpy()[va]
            aucs.append(roc_auc_score(yy, s))
            briers.append(brier_score_loss(yy, 1 / (1 + np.exp(-s))))
        return float(np.mean(aucs)), float(np.mean(briers))
    return f


def final(P, kind, inputs, params, u, members=10):
    d = P.d
    tr, te, held = D.outer_split(d, u)
    out = []
    for m in range(members):
        ids, y, _ = D.training_set(P.key, d, tr, m)
        assert not held[ids].any(), "a held-out node is in the training set"
        s = fit_predict(P, kind, params, held, ids, y, m, inputs)
        out.append(pd.DataFrame({"node": np.flatnonzero(te), "part": "outer", "member": m, "score": s[te].astype(np.float32)}))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bundle", default=None)
    a = ap.parse_args()
    P = Problem.load(a.bundle) if a.bundle else Problem("r1")
    p = {"width": 32, "layers": 2, "dropout": 0.2, "lr": 3e-3, "weight_decay": 1e-5}
    for kind in KINDS:
        t0 = time.time()
        tr, va, held = D.inner_splits(P.d, "lodo0")[0]
        ids, y, _ = D.training_set(P.key, P.d, tr, 0)
        s = fit_predict(P, kind, p, held, ids, y, 0, "b16" if kind == "mlp" else "full", epochs=5 if a.smoke else EPOCHS)
        print(kind, f"AUC {roc_auc_score(P.d.positive.to_numpy()[va], s[va]):.3f}", f"{time.time() - t0:.1f} s on {DEV}")
