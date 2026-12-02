"""Physics-guided graph neural network (framework "Physics-guided GNN", module 6), ported from the earlier project's
52_gnn_v3.py (CPU / CUDA) with the framework's searched settings added: width, encoder layers, dropout, learning rate,
weight decay, lambda_F, lambda_M, lambda_P and the focal gamma (config/tuner.yaml).

  1 encoder        h = MLP(x), `layers` x `width`
  2 local recharge s0 = R_district softplus(g(h)) / softplus(0)  (design-storm recharge, m/day; non-negative)
  3 routing        s^(k) = s0 + sum_{j in U(i)} w_ji alpha_ji s_j^(k-1), alpha_ji = sigmoid(a^T [h_j || h_i]), K = 3 hops,
                   along hillslope-flow edges only
  4 transmissivity bounded Ks = K5 + (K95 - K5) sigmoid(.) (SoilKsatDB, node texture class); unbounded Ks = K50 e^(.)
                   z in the calibrated depth range; T = Ks z cos b
  5 wetness        m = tanh(s^(K) (a/b) / (T sin b))
  6 strength       GraphSAGE over adjacency -> bounded heads for c' + c_r and phi' within the calibrated ranges
  7 fixed FoS      infinite slope, no trainable weights
  8 output         p = sigmoid(softplus(a)(1 - F) + b0 + g_A(SAGE(human modification)) + g_V(vegetation))
Loss: focal(gamma) + lambda_F L_F (collocation hill nodes, pi_cal) + lambda_M L_mono (wetness, routed inflow) + lambda_P
L_prior (departure of c, phi, z from calibrated medians). Inductive: edges crossing the held-out set are cut; nodes one
hop from it neither train nor score. Mini-batches: seed nodes with their full 3-hop neighbourhood.

  python -m src.models.pgnn --smoke       one short fit on one inner fold (CPU)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import k_hop_subgraph, to_undirected

from src.common.runs import ROOT
from src.models import data as D
from src.physics.calibrate import KB, ST, design_recharge, node_table

GW = 9.81
HUMAN = ["dist_roads_mean", "road_cells_mean", "buildings_2016_mean", "hillcut_nf_mean", "hillcut_nf_p90", "camp_frac_mean"]
VEG = ["ndvi_annual_mean", "treecover2000_mean", "forest_loss_before_frac", "worldcover_10_frac", "canopy_mean"]
PHYS = ["fos_design", "fos_min", "pf_design", "pi_pub"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT = {"width": 64, "layers": 2, "dropout": 0.2, "lr": 3e-3, "weight_decay": 1e-4, "lambda_F": 0.3,
           "lambda_M": 0.1, "lambda_P": 0.1, "focal_gamma": 2.0}


class Problem:
    """Everything one delineation needs, on DEV: features, physics inputs, edges, labels."""

    def __init__(self, key="r1", likelihood="completeness", seed=0):
        self.key, self.lk = key, likelihood
        d = D.load(key, seed)
        phys_in = node_table(key)[["node", "sca_med", "tree_mean", "zP_med", "texture"] + [f"geo_{i}" for i in range(1, 11)]]
        d = d.merge(phys_in, on="node")
        st, at = D.full_stack_columns(key)
        X = D.features(key, d, st, at)
        X = X.merge(d[["node"] + PHYS], on="node")
        self.feats = [c for c in X.columns if c != "node"]
        Xv = X[self.feats].to_numpy(np.float32)
        Xv = np.where(np.isfinite(Xv), Xv, np.nan)
        Xv = np.where(np.isnan(Xv), np.nanmedian(Xv, 0), Xv)
        self.d = d.reset_index(drop=True)
        self.N = len(d)
        assert (self.d.node.to_numpy() == np.arange(self.N)).all()
        self.X_raw = torch.tensor(Xv, device=DEV)
        st16, at16 = D.baseline16_columns(key)  # node features of the 16 baseline covariates (MLP rung B1)
        Xb = D.features(key, d, st16, at16).drop(columns="node").to_numpy(np.float32)
        Xb = np.where(np.isfinite(Xb), Xb, np.nan)
        self.X_b16 = torch.tensor(np.where(np.isnan(Xb), np.nanmedian(Xb, 0), Xb), device=DEV)
        self.hum = [self.feats.index(c) for c in HUMAN if c in self.feats]
        self.veg = [self.feats.index(c) for c in VEG if c in self.feats]
        t = lambda a: torch.tensor(np.asarray(a, np.float32), device=DEV)
        self.beta = t(np.radians(np.clip(d.slope_p90.to_numpy(), 0.5, 60)))
        self.sca = t(np.clip(d.sca_med.to_numpy(), 30, None))
        rd, _ = design_recharge()
        self.R = t(d.district.map(rd).to_numpy() / 3 / 1000)
        W = d[[f"geo_{i}" for i in range(1, 11)]].to_numpy()
        self.W = np.where(W.sum(1, keepdims=True) > 0, W / np.maximum(W.sum(1, keepdims=True), 1e-9), 0.1)
        self.gam = t(self.W @ ((ST.gamma_min_kNm3 + ST.gamma_max_kNm3) / 2).to_numpy())
        tex = d.texture.fillna("clay")
        self.k05, self.k95, self.k50 = (t(KB.loc[tex, c].to_numpy() * 86400) for c in ("k05", "k95", "k50"))
        self.cr = np.where(d.tree_mean.to_numpy() > 50, 3.0, 1.0)
        self.zP = np.clip(d.zP_med.fillna(2).to_numpy(), 1, 5)
        E = D.edges(key)
        self.E = {n: (e.src.to_numpy(), e.dst.to_numpy(), e.w.to_numpy().astype(np.float32)) for n, e in E.items()}

    def calib(self, tag):
        g = ROOT / f"data/processed/graph_{self.key}/calib/{self.lk}"
        dr = np.load(g / f"draws_{tag}.npz")  # posterior draws of this likelihood and split
        q = {p: pd.DataFrame({"q05": np.quantile(dr[p], .05, 0), "q95": np.quantile(dr[p], .95, 0),
                              "median": np.median(dr[p], 0)}) for p in ("c", "phi", "lam")}
        W = self.W
        r = {"c_lo": W @ q["c"].q05.to_numpy() + self.cr, "c_hi": W @ q["c"].q95.to_numpy() + self.cr,
             "c_med": W @ q["c"]["median"].to_numpy() + self.cr,
             "phi_lo": W @ q["phi"].q05.to_numpy(), "phi_hi": W @ q["phi"].q95.to_numpy(), "phi_med": W @ q["phi"]["median"].to_numpy(),
             "z_lo": self.zP * (W @ q["lam"].q05.to_numpy()), "z_hi": self.zP * (W @ q["lam"].q95.to_numpy()),
             "z_med": self.zP * (W @ q["lam"]["median"].to_numpy())}
        for a in ("c", "phi", "z"):
            r[f"{a}_hi"] = np.maximum(r[f"{a}_hi"], r[f"{a}_lo"] * 1.05 + 1e-3)
        nodes = pd.read_parquet(g / f"nodes_{tag}.parquet")
        pi = self.d[["node"]].merge(nodes, on="node", how="left").pi_cal.fillna(0).to_numpy()
        return {k: torch.tensor(v.astype(np.float32), device=DEV) for k, v in r.items()}, torch.tensor(pi.astype(np.float32), device=DEV)


    ARR = ["beta", "sca", "R", "gam", "k05", "k95", "k50", "X_raw", "X_b16"]
    XS = {"X_raw": "X", "X_b16": "Xb"}  # feature matrices, stored as float16 after centring and scaling

    def save(self, path):
        """Compact bundle for a pod (no rasters, no yearly tables): arrays, node table, edges, 20 m exclusions."""
        arr = {k: getattr(self, k).cpu().numpy() for k in self.ARR}
        for k, p in self.XS.items():  # X is standardised again at fit time
            x = arr.pop(k).astype(np.float64)
            arr[f"{p}_c"], arr[f"{p}_s"] = x.mean(0), x.std(0) + 1e-12
            arr[f"{p}16"] = ((x - arr[f"{p}_c"]) / arr[f"{p}_s"]).astype(np.float16)
        arr |= {"W": self.W, "cr": self.cr, "zP": self.zP, "excl": np.array(sorted(D._excluded_20m(self.key)))}
        for n, (s, t, w) in self.E.items():
            arr |= {f"E_{n}_s": s.astype(np.int32), f"E_{n}_t": t.astype(np.int32), f"E_{n}_w": w.astype(np.float16)}
        np.savez_compressed(path, **arr)
        self.d[["node", "district", "positive", "hill", "slope_p90", "fos_design", "fold_catchment", "border_catchment",
                "fold_district", "border_district", "fold_block", "border_block"]].to_parquet(str(path) + ".nodes.parquet", index=False)
        json.dump({"key": self.key, "lk": self.lk, "feats": self.feats, "hum": self.hum, "veg": self.veg},
                  open(str(path) + ".json", "w"))

    @classmethod
    def load(cls, path):
        self = cls.__new__(cls)
        meta = json.load(open(str(path) + ".json"))
        self.key, self.lk, self.feats, self.hum, self.veg = meta["key"], meta["lk"], meta["feats"], meta["hum"], meta["veg"]
        z = np.load(path)
        for k in cls.ARR:
            if k in cls.XS:
                p = cls.XS[k]
                x = (z[f"{p}16"].astype(np.float64) * z[f"{p}_s"] + z[f"{p}_c"]).astype(np.float32)
                setattr(self, k, torch.tensor(x, device=DEV))
            else:
                setattr(self, k, torch.tensor(z[k].astype(np.float32), device=DEV))
        self.W, self.cr, self.zP = z["W"], z["cr"], z["zP"]
        self.E = {n: (z[f"E_{n}_s"].astype(np.int64), z[f"E_{n}_t"].astype(np.int64), z[f"E_{n}_w"].astype(np.float32))
                  for n in ("adj", "flow", "chan")}
        self.d = pd.read_parquet(str(path) + ".nodes.parquet")
        self.N = len(self.d)
        excl = frozenset(z["excl"].tolist())
        D._excluded_20m = lambda key: excl
        return self


class Net(torch.nn.Module):
    def __init__(self, P, nin, width, layers, dropout, unbounded=False, hops=3, route=True):
        super().__init__()
        enc, k = [], nin
        for _ in range(layers):
            enc += [torch.nn.Linear(k, width), torch.nn.ReLU()]
            k = width
        self.enc = torch.nn.Sequential(*enc)
        self.src = torch.nn.Linear(width, 1)
        self.att = torch.nn.Linear(2 * width, 1)
        self.s1, self.s2 = SAGEConv(width, width), SAGEConv(width, width)
        self.heads = torch.nn.Linear(width, 4)
        self.a1, self.a2 = SAGEConv(len(P.hum), 16), SAGEConv(16, 16)
        self.gA = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        self.gV = torch.nn.Sequential(torch.nn.Linear(len(P.veg), 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        self.a_raw = torch.nn.Parameter(torch.tensor(1.0))
        self.b0 = torch.nn.Parameter(torch.tensor(-3.0))
        self.P, self.dropout, self.unbounded, self.hops, self.route = P, dropout, unbounded, hops, route

    def forward(self, x, n_id, ei_adj, fe, fw, rg):
        P = self.P
        h = self.enc(x)
        s0 = P.R[n_id] * F.softplus(self.src(h).squeeze(-1)) / F.softplus(torch.tensor(0.0, device=x.device))
        s = s0
        if self.route and fe.shape[1]:
            alpha = torch.sigmoid(self.att(torch.cat([h[fe[0]], h[fe[1]]], 1)).squeeze(-1))
            for _ in range(self.hops):
                s = s0 + torch.zeros_like(s0).index_add(0, fe[1], fw * alpha * s[fe[0]])
        e = F.relu(self.s1(h, ei_adj))
        e = F.dropout(e, self.dropout, self.training)
        e = F.relu(self.s2(e, ei_adj)) + e
        u = torch.sigmoid(self.heads(e))
        c = rg["c_lo"] + (rg["c_hi"] - rg["c_lo"]) * u[:, 0]
        phi = torch.deg2rad(rg["phi_lo"] + (rg["phi_hi"] - rg["phi_lo"]) * u[:, 1])
        z = rg["z_lo"] + (rg["z_hi"] - rg["z_lo"]) * u[:, 2]
        Ks = P.k50[n_id] * torch.exp(8 * (u[:, 3] - 0.5)) if self.unbounded else P.k05[n_id] + (P.k95[n_id] - P.k05[n_id]) * u[:, 3]
        b = P.beta[n_id]
        T = Ks * z * torch.cos(b)
        m = torch.tanh(s * P.sca[n_id] / (T * torch.sin(b)))
        fs = (c + (P.gam[n_id] - m * GW) * z * torch.cos(b) ** 2 * torch.tan(phi)) / (P.gam[n_id] * z * torch.sin(b) * torch.cos(b))
        hA = F.relu(self.a2(F.relu(self.a1(x[:, P.hum], ei_adj)), ei_adj))
        logit = F.softplus(self.a_raw) * (1 - fs) + self.b0 + self.gA(hA).squeeze(-1) + self.gV(x[:, P.veg]).squeeze(-1)
        return logit, dict(fs=fs, m=m, s=s, c=c, phi=torch.rad2deg(phi), z=z, Ks=Ks, Rc=T * torch.sin(b) / P.sca[n_id])


def focal(logit, y, alpha, gamma):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = torch.where(y == 1, p, 1 - p)
    return (torch.where(y == 1, alpha, 1 - alpha) * (1 - pt) ** gamma * ce).mean()


def fit_predict(P, params, held, train_ids, train_y, calib_tag, seed, epochs=60, batch=1024, unbounded=False,
                route=True, hops=3, threads=4, enc_edges=("adj",)):
    """Train with `held` (bool over nodes) held out; return logits for all nodes and aux outputs.
    enc_edges: edge types of the GraphSAGE context (graph ablation: () none, ("adj",) main, ("adj", "chan"))."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rs = np.random.default_rng(seed)
    N = P.N
    keep, near = {}, np.zeros(N, bool)
    for n, (s, t, w) in P.E.items():
        cr = held[s] != held[t]
        keep[n] = ~cr
        near[s[cr]] = True
        near[t[cr]] = True
    label = np.full(N, -1.0, np.float32)
    label[train_ids] = train_y
    lab_ok = (label >= 0) & ~held & ~near
    col = P.d.hill.to_numpy() & (label < 0) & ~held & ~near
    rg, pic = P.calib(calib_tag)
    ctx = [np.vstack([P.E[n][0][keep[n]], P.E[n][1][keep[n]]]) for n in enc_edges]
    ei_adj = (to_undirected(torch.tensor(np.hstack(ctx), dtype=torch.long), num_nodes=N) if ctx
              else torch.empty((2, 0), dtype=torch.long)).to(DEV)
    fs_, ft_, fw_ = P.E["flow"]
    fk = keep["flow"]
    flow_ei = torch.tensor(np.vstack([fs_[fk], ft_[fk]]), dtype=torch.long, device=DEV)
    flow_w = torch.tensor(fw_[fk], device=DEV)
    union = torch.cat([ei_adj, flow_ei], 1)
    trn = np.flatnonzero(lab_ok)
    ti = torch.tensor(trn, device=DEV)
    mu, sd = P.X_raw[ti].mean(0), P.X_raw[ti].std(0) + 1e-6
    X = ((P.X_raw - mu) / sd).clamp(-5, 5)
    y = torch.tensor(label, device=DEV)
    alpha = float((label[trn] == 0).mean())
    net = Net(P, X.shape[1], int(params["width"]), int(params["layers"]), float(params["dropout"]), unbounded, hops, route).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    col_idx = np.flatnonzero(col)

    def sub(seeds):
        n_id, ei, _, _ = k_hop_subgraph(torch.tensor(seeds, device=DEV), max(2, hops), union, relabel_nodes=False, num_nodes=N)
        loc = torch.full((N,), -1, dtype=torch.long, device=DEV)
        loc[n_id] = torch.arange(len(n_id), device=DEV)
        am = (loc[ei_adj[0]] >= 0) & (loc[ei_adj[1]] >= 0)
        fm = (loc[flow_ei[0]] >= 0) & (loc[flow_ei[1]] >= 0)
        return n_id, loc, loc[ei_adj[:, am]], loc[flow_ei[:, fm]], flow_w[fm]

    L_M = torch.tensor(0.0)
    for _ in range(epochs):
        net.train()
        order = rs.permutation(trn)
        for b0 in range(0, len(order), batch // 2):
            lb = order[b0:b0 + batch // 2]
            cb = rs.choice(col_idx, min(len(col_idx), batch), replace=False)
            n_id, loc, ea, fe, fw = sub(np.concatenate([lb, cb]))
            rb = {k: v[n_id] for k, v in rg.items()}
            opt.zero_grad()
            logit, aux = net(X[n_id], n_id, ea, fe, fw, rb)
            lb_t, cb_t = torch.tensor(lb, device=DEV), torch.tensor(cb, device=DEV)
            loss = focal(logit[loc[lb_t]], y[lb_t], alpha, float(params["focal_gamma"]))
            p_c, pc = torch.sigmoid(logit[loc[cb_t]]), pic[cb_t]
            L_F = ((1 - pc) * F.relu(p_c - 0.7) ** 2 + pc * F.relu(0.3 - p_c) ** 2).mean()
            gm, gs = torch.autograd.grad(torch.sigmoid(logit).sum(), [aux["m"], aux["s"]], create_graph=True, allow_unused=True)
            L_M = sum(F.relu(-g_).pow(2).mean() for g_ in (gm, gs) if g_ is not None)
            L_P = sum((((aux[a] - rb[f"{a}_med"]) / (rb[f"{a}_hi"] - rb[f"{a}_lo"])) ** 2).mean() for a in ("c", "phi", "z"))
            (loss + params["lambda_F"] * L_F + params["lambda_M"] * L_M + params["lambda_P"] * L_P).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        logit, aux = net(X, torch.arange(N, device=DEV), ei_adj, flow_ei, flow_w, rg)
    return logit.cpu().numpy(), {k: v.cpu().numpy() for k, v in aux.items()}, float(L_M)


def inner_objective(P, outer, seed=0, epochs=60, **kw):
    """Tuner objective: mean inner-fold AUC / Brier; calibration fitted without the outer fold (cv<outer>)."""
    d = P.d
    sets = []
    for tr, va, held in D.inner_splits(d, outer):
        ids, y, _ = D.training_set(P.key, d, tr, seed)
        sets.append((ids, y, held, va))

    def f(params):
        aucs, briers = [], []
        for ids, y, held, va in sets:
            logit, aux, _ = fit_predict(P, params, held, ids, y, D.tag(outer), seed, epochs=epochs, **kw)
            if not np.isfinite(logit[va]).all():  # diverged fit: scored as chance so the search goes on
                print(f"  diverged (non-finite logits): {params}", flush=True)
                return 0.5, 0.25
            p = 1 / (1 + np.exp(-logit[va]))
            yy = d.positive.to_numpy()[va]
            aucs.append(roc_auc_score(yy, logit[va]))
            briers.append(brier_score_loss(yy, p))
        return float(np.mean(aucs)), float(np.mean(briers))
    return f


# graph ablation (S13) and the routing-off variant, all with the tuned settings of the bounded model
VARIANTS = {"no_edges": dict(enc_edges=(), route=False), "adj": dict(route=False),
            "adj_flow_chan": dict(enc_edges=("adj", "chan")), **{f"hops{k}": dict(hops=k) for k in (1, 2, 4, 5)}}


def final(P, params, u, members=10, inner_oof=False, epochs=60, parts="all", aux_out=None, **kw):
    """Tuned settings, `members` fits (seed = initialisation and fresh negative draw) on the outer training area.
    Returns logits on the outer test nodes and, with inner_oof, out-of-fold logits on the training area from the
    inner folds (for the hybrid gate); plus median wetness / critical recharge on the test nodes per member.
    parts='inner' skips the outer fits (S14: inner out-of-fold refit with the inner calibrations).
    aux_out (a list): gets the outer test nodes' learned c', phi', z per member with their calibrated ranges (S15, R10)."""
    d = P.d
    tr, te, held = D.outer_split(d, u)
    jobs = [("outer", tr, te, held, D.tag(u))] if parts in ("all", "outer") else []
    if inner_oof:  # inner parts use the inner calibration (without outer and inner unit), S14 strict out-of-fold
        jobs += [(f"inner{k}", itr, iva, ih, ct) for k, ((itr, iva, ih), ct) in
                 enumerate(zip(D.inner_splits(d, u), D.inner_tags(u)))]
    out, diag = [], []
    for part, trm, sm, hm, ctag in jobs:
        for m in range(members):
            ids, y, _ = D.training_set(P.key, d, trm, m)
            assert not (hm[ids]).any(), f"{part}: a held-out node is in the training set"
            logit, aux, lm = fit_predict(P, params, hm, ids, y, ctag, m, epochs=epochs, **kw)
            out.append(pd.DataFrame({"node": np.flatnonzero(sm), "part": part, "member": m,
                                     "score": logit[sm].astype(np.float32)}))
            if aux_out is not None and part == "outer":
                rg = {k: v.cpu().numpy()[sm] for k, v in P.calib(ctag)[0].items()}
                aux_out.append(pd.DataFrame({"node": np.flatnonzero(sm), "member": m,
                                             **{a: aux[a][sm].astype(np.float32) for a in ("c", "phi", "z")}, **rg}))
            diag.append({"part": part, "member": m, "finite": bool(np.isfinite(logit[sm]).all()),
                         "median_m": float(np.median(aux["m"][sm])), "median_Rc_mm_day": float(np.median(aux["Rc"][sm]) * 1000),
                         "L_mono": lm})
    return pd.concat(out, ignore_index=True), pd.DataFrame(diag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    P = Problem("r1")
    d = P.d
    tr, va, held = D.inner_splits(d, 0)[0]
    ids, y, _ = D.training_set("r1", d, tr, 0)
    print(f"problem {time.time() - t0:.0f} s; {len(P.feats)} features; train {len(ids)}", flush=True)
    t1 = time.time()
    logit, aux, lm = fit_predict(P, DEFAULT, held, ids, y, "cv0", 0, epochs=a.epochs)
    yy = d.positive.to_numpy()[va]
    print(f"fit {a.epochs} epochs {time.time() - t1:.0f} s on {DEV}; inner AUC {roc_auc_score(yy, logit[va]):.3f}; "
          f"median m {np.median(aux['m'][va]):.3f}; median Rc {np.median(aux['Rc'][va]) * 1000:.1f} mm/day; L_mono {lm:.2e}")
