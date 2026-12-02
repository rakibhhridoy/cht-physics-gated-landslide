"""S14 (R03, R04, R21): the physics-gated hybrid (framework "Physics-gated hybrid", module 7) and its ablations, ported
from the earlier project's 53_stack.py onto this project's outer units (cv0-4, lodo0-4) and stage-3 runs.

Experts per node (each mapped to log-odds by a Platt fit on the training nodes' out-of-fold values):
  G  physics-guided GNN, member-mean logit (outer: stage-3 S12 run; inner: S14 pgnn_oof run, inner calibrations)
  X  XGBoost on 30 m cells, P90 per node, member-mean logit (stage-3 S11 xgb full run, outer + inner parts)
  F  calibrated FoS, Phi((1 - FS)/sigma) posterior mean (completeness calibration; outer: split u, inner: u i v)
Out-of-fold (Wolpert 1992): the gate is fitted on the training area's inner validation nodes, each scored by models
and a calibration fitted without its own inner unit; assert_oof() checks this for every training node.
Gate (Jacobs et al. 1991): w_ik = softmax_k(a_ik), p_i = sigmoid(b + sum_k w_ik L_ik); q = (logit pi_cal, hill-cutting
index, -distance to roads, log building density), standardised on the training nodes. Sign constraints: a_G = u_G0 +
softplus(u_G1) q_pi (rises with pi_cal only); a_X = u_X0 + sum softplus(u_Xj) q_human,j (rises with human modification
only); a_F = 0 (reference: stable unmodified slopes). L2-penalised likelihood (lambda 1e-3), L-BFGS.
Ablations: each expert removed in turn (gate refitted on the other two; without F the two intercepts are kept and the
penalty fixes the level); unweighted average of the three log-odds; non-negative logistic stacking (bounded L-BFGS).
Training labels: all inner validation hill nodes (landslide or not), not the matched negatives (selected with the
prior FoS). Writes runs/<id>/predictions.parquet (outer test nodes, every variant, gate weights) and
results/tables/hybrid_outer_auc.csv; gate-weight map from the catchment-fold test nodes (each node once).

  python -m src.models.stack [--units cv0 ... lodo4] [--smoke]
  python -m src.models.stack --units blk0 ... blk9      (S15 comparability: 10 folds of 5 km blocks)
  python -m src.models.stack --units all                (S16: all-data hybrid for the forward, frozen and temporal tests)
"""
import argparse
import glob
import re

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.common.runs import ROOT, Run
from src.models import data as D

G_DIR = ROOT / "data/processed/graph_r1"
CAL = G_DIR / "calib/completeness"
EXPERTS = ("G", "X", "F")
LAM = 1e-3


def _one(pattern):
    fs = sorted(glob.glob(str(ROOT / "runs" / pattern)))
    assert len(fs) == 1, f"{pattern}: {len(fs)} runs"
    return fs[0]


def member_logit(pr, is_prob):
    s = pr.score.to_numpy(np.float64)
    pr = pr.assign(L=logit(np.clip(s, 1e-6, 1 - 1e-6)) if is_prob else s)
    # a diverged member (non-finite logits; 1-2 of 10 in a few lodo parts) is dropped from that part's mean
    ok = pr.groupby(["part", "member"]).L.transform(lambda v: np.isfinite(v).all())
    if not ok.all():
        print(f"  dropped diverged members: {sorted(pr[~ok].groupby(['part', 'member']).groups)}", flush=True)
    return pr[ok].groupby(["part", "node"]).L.mean()


def expert_logits(u, smoke=False):
    """{expert: Series indexed (part, node)} with parts 'outer' and 'inner0'-'inner3' (blk: 'inner0'-'inner8', both
    experts from the S15 comparability runs with fixed stage-3 settings)."""
    if D.scheme(u) == "all":  # S16: both experts from the all-data runs (inner parts = catchment folds)
        g = pd.read_parquet(_one("*_S16_tune_physics_gnn_full_all_woa") + "/predictions.parquet")
        x = pd.read_parquet(_one("*_S16_tune_xgb_full_all_woa") + "/predictions.parquet")
        return {"G": member_logit(g, False), "X": member_logit(x, True)}
    if D.scheme(u) == "blk":
        g = pd.read_parquet(_one(f"*_S15_tune_physics_gnn_full_{u}_woa_cmp") + "/predictions.parquet")
        x = pd.read_parquet(_one(f"*_S15_tune_xgb_full_{u}_woa_cmp") + "/predictions.parquet")
        return {"G": member_logit(g, False), "X": member_logit(x, True)}
    g_out = pd.read_parquet(_one(f"*_S12_tune_physics_gnn_full_{u}_woa") + "/predictions.parquet")
    g_in = pd.read_parquet(_one(f"*_S14_pgnn_inner_oof_{u}" + ("_smoke" if smoke else "")) + "/predictions.parquet")
    x = pd.read_parquet(_one(f"*_S11_tune_xgb_full_{u}_woa") + "/predictions.parquet")
    g = pd.concat([g_out[g_out.part == "outer"], g_in[g_in.part.str.startswith("inner")]])
    return {"G": member_logit(g, False), "X": member_logit(x, True)}


def calib_node(tag, col):
    return pd.read_parquet(CAL / f"nodes_{tag}.parquet").set_index("node")[col]


def assert_oof(d, u, parts):
    """Every training node is scored by expert models and a calibration fitted without its own inner unit."""
    fc, _, o = D.unit(u)
    fold = d[fc].to_numpy()
    for k, ((itr, iva, ih), ctag) in enumerate(zip(D.inner_splits(d, u), D.inner_tags(u))):
        v = int(re.fullmatch(r"cv(\d)" if D.scheme(u) == "all" else rf"{D.tag(u)}i(\d)", ctag).group(1))
        nodes = parts[k]
        assert (fold[nodes] == v).all() and v != o, f"inner{k}: nodes outside inner unit {v}"
        assert not itr[nodes].any(), f"inner{k}: a scored node was in the expert training area"
        assert ih[nodes].all(), f"inner{k}: scored node not cut from the expert graph"
        assert not ((fold != o) & (fold != v))[nodes].any(), f"inner{k}: calibration {ctag} saw a scored node"
    allv = np.concatenate(list(parts.values()))
    assert len(allv) == len(np.unique(allv)), "a training node has two out-of-fold predictions"


def gate_q(d, pi):
    return np.column_stack([logit(np.clip(pi, 1e-4, 1 - 1e-4)), d.hillcut_nf_mean.fillna(0).to_numpy(),
                            -d.dist_roads_mean.fillna(d.dist_roads_mean.max()).to_numpy(),
                            np.log1p(d.buildings_2016_mean.fillna(0).to_numpy())])


class Gate(torch.nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.ex = experts
        self.uG = torch.nn.Parameter(torch.zeros(2))  # intercept, pi_cal slope (>= 0)
        self.uX = torch.nn.Parameter(torch.zeros(4))  # intercept, three human-modification slopes (>= 0)
        self.b = torch.nn.Parameter(torch.zeros(1))

    def weights(self, q):
        sp = torch.nn.functional.softplus
        a = {"G": self.uG[0] + sp(self.uG[1]) * q[:, 0], "X": self.uX[0] + (sp(self.uX[1:]) * q[:, 1:]).sum(1),
             "F": torch.zeros(len(q))}
        return torch.softmax(torch.stack([a[k] for k in self.ex], 1), 1)

    def forward(self, q, L):
        return self.b + (self.weights(q) * L).sum(1)


def fit_gate(q, L, y, experts):
    torch.manual_seed(0)
    gm = Gate(experts)
    opt = torch.optim.LBFGS(gm.parameters(), max_iter=500, line_search_fn="strong_wolfe")
    qt, Lt, yt = (torch.tensor(a, dtype=torch.float32) for a in (q, L, y))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(gm(qt, Lt), yt) + \
            LAM * sum((p ** 2).sum() for p in gm.parameters())
        loss.backward()
        return loss
    opt.step(closure)
    return gm


def nn_logistic(L, y):
    """Logistic stacking with non-negative expert weights (free intercept), L2 penalty LAM."""
    def f(w):
        z = w[0] + L @ w[1:]
        p = expit(z)
        loss = np.mean(np.logaddexp(0, z) - y * z) + LAM * (w ** 2).sum()
        g = np.r_[np.mean(p - y), L.T @ (p - y) / len(y)] + 2 * LAM * w
        return loss, g
    r = minimize(f, np.zeros(L.shape[1] + 1), jac=True, method="L-BFGS-B",
                 bounds=[(None, None)] + [(0, None)] * L.shape[1])
    return r.x


def unit_stack(d, u, run, smoke=False, ex=None):
    fc, _, o = D.unit(u)
    y_all = d.positive.to_numpy().astype(float)
    tr, te, _ = D.outer_split(d, u)
    ex = expert_logits(u, smoke) if ex is None else ex  # ex: S17 check 10 passes its own tuner / seed experts
    n_in = len(D.inner_tags(u))
    parts = {k: np.sort(ex["G"].loc[f"inner{k}"].index.to_numpy()) for k in range(n_in)}
    for k in range(n_in):
        xk = np.sort(ex["X"].loc[f"inner{k}"].index.to_numpy())
        assert np.array_equal(parts[k], xk), f"{u} inner{k}: G and X score different nodes"
    assert_oof(d, u, parts)
    ntr = np.concatenate([parts[k] for k in range(n_in)])
    nte = np.flatnonzero(te)
    for e in ("G", "X"):
        assert np.array_equal(np.sort(ex[e].loc["outer"].index.to_numpy()), nte), f"{u} {e}: outer nodes != test nodes"
    # raw log-odds and pi_cal: out-of-fold for training nodes (inner part / inner calibration), outer for test nodes
    raw = {e: np.full(len(d), np.nan) for e in EXPERTS}
    pi = np.full(len(d), np.nan)
    for k, ctag in enumerate(D.inner_tags(u)):
        nk = parts[k]
        for e in ("G", "X"):
            raw[e][nk] = ex[e].loc[f"inner{k}"].reindex(nk).to_numpy()
        raw["F"][nk] = logit(np.clip(calib_node(ctag, "p_like").reindex(nk).to_numpy(), 1e-6, 1 - 1e-6))
        pi[nk] = calib_node(ctag, "pi_cal").reindex(nk).to_numpy()
    for e in ("G", "X"):
        raw[e][nte] = ex[e].loc["outer"].reindex(nte).to_numpy()
    raw["F"][nte] = logit(np.clip(calib_node(D.tag(u), "p_like").reindex(nte).to_numpy(), 1e-6, 1 - 1e-6))
    pi[nte] = calib_node(D.tag(u), "pi_cal").reindex(nte).to_numpy()
    idx = np.r_[ntr, nte]
    for e in EXPERTS:
        assert np.isfinite(raw[e][idx]).all(), f"{u} {e}: missing expert values"
    ytr, yte = y_all[ntr], y_all[nte].astype(int)
    # Platt maps fitted on the training nodes only
    L = np.zeros((len(d), 3))
    for j, e in enumerate(EXPERTS):
        lr = LogisticRegression(C=1e6).fit(raw[e][ntr, None], ytr)
        L[idx, j] = lr.decision_function(raw[e][idx, None])
    q = gate_q(d, pi)
    mu, sd = q[ntr].mean(0), q[ntr].std(0) + 1e-9
    q = (q - mu) / sd
    scores, gates = {}, {}
    for name, exs in (("hybrid", EXPERTS), ("ablate_noG", ("X", "F")), ("ablate_noX", ("G", "F")), ("ablate_noF", ("G", "X"))):
        cols = [EXPERTS.index(e) for e in exs]
        gm = fit_gate(q[ntr], L[ntr][:, cols], ytr, exs)
        with torch.no_grad():
            qt = torch.tensor(q[nte], dtype=torch.float32)
            scores[name] = gm(qt, torch.tensor(L[nte][:, cols], dtype=torch.float32)).numpy()
            if name == "hybrid":
                w = gm.weights(qt).numpy()
        sp = torch.nn.functional.softplus
        gates[name] = {"b": float(gm.b), "uG0": float(gm.uG[0]), "uG_pi": float(sp(gm.uG[1])), "uX0": float(gm.uX[0]),
                       "uX_hillcut": float(sp(gm.uX[1])), "uX_roads": float(sp(gm.uX[2])), "uX_bldg": float(sp(gm.uX[3]))}
    scores["mean"] = L[nte].mean(1)
    wnn = nn_logistic(L[ntr], ytr)
    scores["nn_logistic"] = wnn[0] + L[nte] @ wnn[1:]
    for j, e in enumerate(EXPERTS):
        scores[f"expert_{e}"] = L[nte, j]
    pr = pd.DataFrame({"node": nte, "unit": u, "positive": yte, **scores, "wG": w[:, 0], "wX": w[:, 1], "wF": w[:, 2]})
    pr.to_parquet(run.dir / f"predictions_{u}.parquet", index=False)
    rows = [{"unit": u, "variant": k, "auc": roc_auc_score(yte, s), "n_test": len(nte), "pos_test": int(yte.sum()),
             "n_train": len(ntr), "pos_train": int(ytr.sum())} for k, s in scores.items()]
    rows[0].update({**gates["hybrid"], "nn_w": ",".join(f"{c:.3f}" for c in wnn[1:]), "nn_b": round(float(wnn[0]), 3),
                    "mean_wG": float(w[:, 0].mean()), "mean_wX": float(w[:, 1].mean()), "mean_wF": float(w[:, 2].mean())})
    return pd.DataFrame(rows), pr


def gate_map(d, pr, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from src.clean.common import E
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
        nid = s.read(1)
    cv = pr[pr.unit.str.startswith("cv")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 6), constrained_layout=True)
    for a, (c, t) in zip(ax, (("wG", "physics GNN"), ("wX", "XGBoost"), ("wF", "calibrated FoS"))):
        v = np.full(len(d) + 1, np.nan, np.float32)
        v[cv.node.to_numpy()] = cv[c].to_numpy()
        img = np.where(nid >= 0, v[np.clip(nid, 0, len(d))], np.nan)
        im = a.imshow(img, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        a.set_title(f"Gate weight: {t}")
        a.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.6, label="weight (catchment-fold test nodes)")
    out = ROOT / "results/figures/gate_weights_cv.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    fig.savefig(run.dir / "gate_weights_cv.png", dpi=150)


def main(units, smoke):
    blk = all(D.scheme(u) == "blk" for u in units)
    alld = units == ["all"]
    sfx = "_blk" if blk else "_all" if alld else ""
    run = Run("S15" if blk else "S16" if alld else "S14", f"hybrid_stack{sfx}", smoke=smoke)
    d = D.load("r1")
    f = pd.read_parquet(G_DIR / "features.parquet", columns=["node", "hillcut_nf_mean", "dist_roads_mean", "buildings_2016_mean"])
    d = d.merge(f, on="node", how="left")
    res, prs = [], []
    for u in units[:1] if smoke else units:
        r, pr = unit_stack(d, u, run, smoke)
        print(r[["unit", "variant", "auc"]].round(3).to_string(index=False), flush=True)
        res.append(r)
        prs.append(pr)
    res = pd.concat(res, ignore_index=True)
    pr = pd.concat(prs, ignore_index=True)
    pr.to_parquet(run.dir / "predictions.parquet", index=False)
    res.to_csv(run.dir / "hybrid_outer_auc.csv", index=False)
    if smoke:
        print("smoke ok")
        return
    res.to_csv(ROOT / f"results/tables/hybrid_outer_auc{sfx}.csv", index=False)  # all: in-sample AUC, not a test
    if not blk and not alld:
        gate_map(d, pr, run)
    res["scheme"] = res.unit.str.rstrip("0123456789")
    m = res.pivot_table(index="variant", columns="scheme", values="auc", aggfunc="mean")
    print(m.round(3).to_string())
    head = "; ".join(f"{s}: hybrid {m.loc['hybrid', s]:.3f}, G {m.loc['expert_G', s]:.3f}, X {m.loc['expert_X', s]:.3f}, "
                     f"F {m.loc['expert_F', s]:.3f}, mean {m.loc['mean', s]:.3f}, nn {m.loc['nn_logistic', s]:.3f}"
                     for s in m.columns)
    run.finish({"mean_auc": m.round(4).to_dict()}, f"hybrid outer AUC (leakage assertion passed) {head}", "R12" if blk else "R03 R04 R21")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", default=[f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.units, a.smoke)
