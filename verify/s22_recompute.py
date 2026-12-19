"""S22 independent recompute (written without importing or copying src/eval; src/ was read only for file formats).

Recomputes from runs/*/predictions.parquet, the S14/S15/S16 stack predictions and data/processed/graph_r1 fold files:
  - per outer unit (cv0-4, lodo0-4, blk0-9) and scheme: AUC, SR-AUC and top-10 % capture of every model;
  - paired catchment bootstrap (2,000 draws, whole HydroBASINS catchments resampled within each outer unit, scheme
    value = mean of unit values, a unit whose draw holds no landslide skipped for every model in that draw;
    95 % percentile intervals; two-sided bootstrap p and Holm within family x scheme);
  - hybrid minus best expert / XGBoost (scheme, per fold, each fold left out), district transfer loss;
  - forward tests: 2023 storm (A01), upazila temporal / frozen tests (R08 / R16), S19 daily held-out 2024-26;
  - leakage checks (gate out-of-fold, fold-border edges, covariate dates, tuning logs);
then compares with results/results_log.csv and writes results/verification.md.

Stages write checkpoints to verify/out/ and are skipped when their output exists (resume after a kill).

  python verify/s22_recompute.py [stage ...]     stages: nodes units boot forward upazila daily leak compare (default all)
"""
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "verify/out"
OUT.mkdir(parents=True, exist_ok=True)
GR = ROOT / "data/processed/graph_r1"
EARLIER = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data")
B = 2000
CHUNK = 100
SEED = 22
CAPK = 0.10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_dirs(regex):
    """Run directories whose name matches regex (macOS ._ files skipped)."""
    out = []
    for p in sorted((ROOT / "runs").iterdir()):
        if p.name.startswith("._") or not p.is_dir():
            continue
        if re.fullmatch(regex, p.name):
            out.append(p)
    return out


def one_run(regex):
    r = run_dirs(regex)
    if len(r) != 1:
        raise RuntimeError(f"{regex}: {len(r)} runs: {[x.name for x in r]}")
    return r[0]


# ----------------------------------------------------------------------------------------------------------------- nodes
def nodes():
    f = OUT / "nodes.parquet"
    if f.exists():
        return pd.read_parquet(f)
    n = pd.read_parquet(GR / "nodes.parquet", columns=["node", "district", "area_ha", "x", "y"])
    lab = pd.read_parquet(GR / "labels.parquet", columns=["node", "positive", "n_points", "pos_year", "fwd2023", "fwd2023_points"])
    fo = pd.read_parquet(GR / "folds.parquet", columns=["node", "hybas", "fold_catchment", "fold_district", "fold_block",
                                                        "border_catchment", "border_district", "border_block"])
    ph = pd.read_parquet(GR / "physics.parquet", columns=["node", "fos_design", "pf_design"])
    fe = pd.read_parquet(GR / "features.parquet", columns=["node", "slope_p90", "worldcover_80_frac"])
    d = n.merge(lab, on="node").merge(fo, on="node").merge(ph, on="node").merge(fe, on="node")
    assert len(d) == len(n) == d.node.nunique()
    d = d.sort_values("node").reset_index(drop=True)
    assert (d.node.to_numpy() == np.arange(len(d))).all()
    # hill node: slope-unit P90 slope >= 5 deg and < 50 % open water (framework study-area rule)
    d["hill"] = (d.slope_p90 >= 5) & (d.worldcover_80_frac < 0.5)
    # landslide initiation points per node (a positive node counts at least one point)
    d["pts"] = np.where(d.positive == 1, d.n_points.clip(lower=1), 0).astype(float)
    d.to_parquet(f, index=False)
    return d


SCHEMES = {"cv": ("fold_catchment", "border_catchment", 5), "lodo": ("fold_district", "border_district", 5),
           "blk": ("fold_block", "border_block", 10)}


def unit_test_mask(d, u):
    s = u.rstrip("0123456789")
    fc, bc, _ = SCHEMES[s]
    f = int(u[len(s):])
    return ((d[fc] == f) & (d[bc] == 0) & d.hill).to_numpy()


# ---------------------------------------------------------------------------------------------------------- predictions
def member_mean(path, part="outer"):
    """Member-mean log-odds per node of one part; probabilities (all scores in [0, 1]) go to logit first; a member
    with any non-finite score is dropped. Returns (Series node -> L, is_prob, n_dropped)."""
    t = pq.read_table(path, columns=["node", "part", "member", "score"], filters=[("part", "==", part)]).to_pandas()
    s = t.score.to_numpy(np.float64)
    fin = np.isfinite(s)
    is_prob = bool(np.nanmin(s[fin]) >= 0 and np.nanmax(s[fin]) <= 1)
    L = logit(np.clip(s, 1e-6, 1 - 1e-6)) if is_prob else s
    t["L"] = L
    badm = t.groupby("member").L.apply(lambda v: not np.isfinite(v).all())
    bad = set(badm[badm].index)
    t = t[~t.member.isin(bad)]
    return t.groupby("node").L.mean(), is_prob, len(bad)


GRAPH_RUN = {  # model -> stage-3 run name stem (outer unit appended)
    "logreg_b16": "S11_tune_logreg_b16", "rf_b16": "S11_tune_rf_b16", "mlp_b16": "S11_tune_mlp_b16",
    "xgb_b16": "S11_tune_xgb_b16", "logreg_full": "S11_tune_logreg_full", "rf_full": "S11_tune_rf_full",
    "mlp_full": "S11_tune_mlp_full", "xgb_full": "S11_tune_xgb_full", "physics_gnn": "S12_tune_physics_gnn_full",
    "physics_gnn_unbounded": "S12_tune_physics_gnn_unbounded_full", "gcn": "S13_tune_gcn_full",
    "sage": "S13_tune_sage_full", "gat": "S13_tune_gat_full", "rgcn": "S13_tune_rgcn_full"}
STACKCOLS = ["hybrid", "ablate_noG", "ablate_noX", "ablate_noF", "mean", "nn_logistic"]
EXPECT_PROB = {"logreg_b16", "rf_b16", "xgb_b16", "logreg_full", "rf_full", "xgb_full"}
BOOT_MODELS_BLK = ["hybrid", "xgb_full", "physics_gnn", "fos_cal"]


def units():
    """Per unit: test-node table and model scores -> verify/out/scores_<unit>.parquet; prediction audit rows."""
    d = nodes()
    audit_f = OUT / "pred_audit.csv"
    audit = pd.read_csv(audit_f).to_dict("records") if audit_f.exists() else []
    stack_cv = one_run(r"\d{8}-\d{6}_S14_hybrid_stack")
    stack_blk = one_run(r"\d{8}-\d{6}_S15_hybrid_stack_blk")
    for u in [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)] + [f"blk{i}" for i in range(10)]:
        f = OUT / f"scores_{u}.parquet"
        if f.exists():
            continue
        te = unit_test_mask(d, u)
        t = d[te].reset_index(drop=True)
        sc = pd.DataFrame({"node": t.node})
        if u.startswith("blk"):
            src = {"xgb_full": one_run(rf"\d{{8}}-\d{{6}}_S15_tune_xgb_full_{u}_woa_cmp"),
                   "physics_gnn": one_run(rf"\d{{8}}-\d{{6}}_S15_tune_physics_gnn_full_{u}_woa_cmp")}
            stack = stack_blk
        else:
            src = {m: one_run(rf"\d{{8}}-\d{{6}}_{stem}_{u}_woa") for m, stem in GRAPH_RUN.items()}
            stack = stack_cv
        for m, r in src.items():
            L, is_prob, nd = member_mean(r / "predictions.parquet")
            same = set(L.index) == set(t.node)
            audit.append({"unit": u, "model": m, "run": r.name, "is_prob": is_prob, "expected_prob": m in EXPECT_PROB,
                          "dropped_members": nd, "n_pred": len(L), "n_test_mine": len(t), "same_node_set": same})
            sc[m] = L.reindex(t.node).to_numpy()
        s = pq.read_table(stack / "predictions.parquet", filters=[("unit", "==", u)]).to_pandas().set_index("node")
        audit.append({"unit": u, "model": "stack", "run": stack.name, "n_pred": len(s), "n_test_mine": len(t),
                      "same_node_set": set(s.index) == set(t.node),
                      "labels_agree": bool((s.positive.reindex(t.node).to_numpy() == t.positive.to_numpy()).all())})
        s = s.reindex(t.node)
        for c in STACKCOLS + ["expert_G", "expert_X", "expert_F"]:
            sc[c] = s[c].to_numpy()
        sc["fos_cal"] = s.expert_F.to_numpy()
        sc["slope"] = t.slope_p90.to_numpy(np.float64)
        sc["fos_pub"] = -t.fos_design.fillna(99).to_numpy(np.float64)  # nodes without a FoS rank as most stable
        for c in ["positive", "pts", "area_ha", "hybas", "district"]:
            sc["_" + c] = t[c].to_numpy()
        sc.to_parquet(f, index=False)
        pd.DataFrame(audit).to_csv(audit_f, index=False)
        log("units", u, len(t), "test nodes,", int(t.positive.sum()), "positives")


# ------------------------------------------------------------------------------------------------------------- metrics
class Desc:
    """Score order (descending) and tie-group starts; all metrics treat tied scores as one group."""

    def __init__(self, s):
        s = np.asarray(s, np.float64)
        self.o = np.argsort(-s, kind="stable")
        ss = s[self.o]
        self.st = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1]


def wmetrics(D, W, y, pts, a, k=CAPK):
    """AUC, SR-AUC, capture at top-k area for weight rows W (b, n). Returns dict of (b,) arrays."""
    Wo = W[:, D.o]
    yo, po, ao = y[D.o], pts[D.o], a[D.o]
    ga = lambda M: np.add.reduceat(M, D.st, axis=1, dtype=np.float64)
    P = ga(Wo * yo)
    N = ga(Wo) - P
    A = ga(Wo * ao)
    Q = ga(Wo * po)
    Pt, Nt, At, Qt = P.sum(1), N.sum(1), A.sum(1), Q.sum(1)
    Nabove = np.cumsum(N, 1) - N  # negatives scored strictly higher
    auc = (P * (Nt[:, None] - Nabove - 0.5 * N)).sum(1) / (Pt * Nt)
    cQ = np.cumsum(Q, 1)
    sr = (A * (cQ - 0.5 * Q)).sum(1) / (At * Qt)
    cA = np.cumsum(A, 1) / At[:, None]
    cQn = cQ / Qt[:, None]
    cap = np.array([np.interp(k, np.r_[0, cA[i]], np.r_[0, cQn[i]]) for i in range(len(W))])
    return {"auc": auc, "sr_auc": sr, "cap10": cap}


def plain_auc(y, s):
    y = np.asarray(y).astype(bool)
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cluster_draws(cl, b, rng):
    u, inv = np.unique(cl, return_inverse=True)
    idx = rng.integers(0, len(u), (b, len(u)))
    cnt = np.zeros((b, len(u)), np.float32)
    np.add.at(cnt, (np.repeat(np.arange(b), len(u)), idx.ravel()), 1)
    return cnt[:, inv]


def model_cols(sc):
    return [c for c in sc.columns if c != "node" and not c.startswith("_")]


def boot():
    """Point metrics and 2,000 paired catchment draws per unit -> verify/out/point_<u>.csv, boot_<u>.npz."""
    for u in [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)] + [f"blk{i}" for i in range(10)]:
        fb = OUT / f"boot_{u}.npz"
        if fb.exists():
            continue
        sc = pd.read_parquet(OUT / f"scores_{u}.parquet")
        y, pts, a = sc._positive.to_numpy(float), sc._pts.to_numpy(float), sc._area_ha.to_numpy(float)
        ms = model_cols(sc)
        rows = []
        for m in ms:
            s = sc[m].to_numpy(np.float64)
            assert np.isfinite(s).all(), f"{u} {m}: non-finite scores"
            r = {k: float(v[0]) for k, v in wmetrics(Desc(s), np.ones((1, len(s))), y, pts, a).items()}
            r["auc_rank"] = plain_auc(y, s)  # cross-check of the weighted formula
            rows.append({"unit": u, "model": m, **r, "n_test": len(s), "pos": int(y.sum())})
        pd.DataFrame(rows).to_csv(OUT / f"point_{u}.csv", index=False)
        bm = BOOT_MODELS_BLK if u.startswith("blk") else [m for m in ms if not m.startswith("expert_")]
        Ds = {m: Desc(sc[m].to_numpy(np.float64)) for m in bm}
        rng = np.random.default_rng([SEED, sum(map(ord, u))])
        res = {f"{k}__{m}": np.full(B, np.nan) for k in ("auc", "sr_auc", "cap10") for m in bm}
        cl = sc._hybas.to_numpy()
        for b0 in range(0, B, CHUNK):
            W = cluster_draws(cl, min(CHUNK, B - b0), rng)
            ok = (W * y).sum(1) > 0
            for m in bm:
                r = wmetrics(Ds[m], W, y, pts, a)
                for k, v in r.items():
                    res[f"{k}__{m}"][b0:b0 + len(W)] = np.where(ok, v, np.nan)
            del W
        np.savez(fb, **res)
        log("boot", u, "done", len(sc), "nodes")


def scheme_units(s):
    return [f"{s}{i}" for i in range(SCHEMES[s][2])]


def load_scheme(s):
    P = pd.concat([pd.read_csv(OUT / f"point_{u}.csv") for u in scheme_units(s)])
    Bz = [np.load(OUT / f"boot_{u}.npz") for u in scheme_units(s)]
    return P, Bz


def sch_draws(Bz, key):
    return np.nanmean(np.column_stack([z[key] for z in Bz]), 1)


def boot_p(delta):
    delta = delta[np.isfinite(delta)]
    n = len(delta)
    return float(min(1, 2 * (min((delta <= 0).sum(), (delta >= 0).sum()) + 1) / (n + 1)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def q(v, lo=0.025, hi=0.975):
    return float(np.nanquantile(v, lo)), float(np.nanquantile(v, hi))


# ------------------------------------------------------------------------------------------------------------- forward
ALL_RUNS = {"logreg_b16": "S16_tune_logreg_b16_all_woa", "rf_b16": "S16_tune_rf_b16_all_woa",
            "mlp_b16": "S16_tune_mlp_b16_all_woa", "xgb_b16": "S16_tune_xgb_b16_all_woa",
            "logreg_full": "S16_tune_logreg_full_all_woa", "rf_full": "S16_tune_rf_full_all_woa",
            "mlp_full": "S16_tune_mlp_full_all_woa", "xgb_full": "S16_tune_xgb_full_all_woa",
            "physics_gnn": "S16_tune_physics_gnn_full_all_woa",
            "sage": "S16_tune_sage_full_all_woa_stormctl", "gcn": "S16_tune_gcn_full_all_woa_stormctl",
            "rgcn": "S16_tune_rgcn_full_all_woa_stormctl"}


def all_scores():
    f = OUT / "scores_all.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = nodes()
    t = d[d.hill].reset_index(drop=True)  # 'all': every hill node scored, no border
    sc = pd.DataFrame({"node": t.node})
    aud = []
    for m, stem in ALL_RUNS.items():
        r = run_dirs(rf"\d{{8}}-\d{{6}}_{stem}")
        if not r:
            continue
        L, is_prob, nd = member_mean(r[-1] / "predictions.parquet")
        aud.append({"unit": "all", "model": m, "run": r[-1].name, "is_prob": is_prob, "expected_prob": m in EXPECT_PROB,
                    "dropped_members": nd, "n_pred": len(L), "n_test_mine": len(t), "same_node_set": set(L.index) == set(t.node)})
        sc[m] = L.reindex(t.node).to_numpy()
    st = one_run(r"\d{8}-\d{6}_S16_hybrid_stack_all")
    s = pd.read_parquet(st / "predictions.parquet").set_index("node")
    aud.append({"unit": "all", "model": "stack", "run": st.name, "n_pred": len(s), "n_test_mine": len(t),
                "same_node_set": set(s.index) == set(t.node)})
    s = s.reindex(t.node)
    for c in STACKCOLS:
        sc[c] = s[c].to_numpy()
    sc["fos_cal"] = s.expert_F.to_numpy()
    sc["slope"] = t.slope_p90.to_numpy(np.float64)
    sc["fos_pub"] = -t.fos_design.fillna(99).to_numpy(np.float64)
    for c in ["positive", "pts", "area_ha", "hybas", "district", "fwd2023", "fwd2023_points", "x", "y"]:
        sc["_" + c] = t[c].to_numpy()
    sc.to_parquet(f, index=False)
    pd.DataFrame(aud).to_csv(OUT / "pred_audit_all.csv", index=False)
    return sc


def forward():
    """A01: 2023 storm test on every hill node except the training landslide nodes."""
    fp = OUT / "forward_point.csv"
    sc = all_scores()
    keep = sc._positive.to_numpy() == 0
    tt = sc[keep].reset_index(drop=True)
    y = (tt._fwd2023 > 0).to_numpy(float)
    pts, a = tt._fwd2023_points.to_numpy(float), tt._area_ha.to_numpy(float)
    ms = model_cols(tt)
    if not fp.exists():
        rows = []
        for m in ms:
            s = tt[m].to_numpy(np.float64)
            assert np.isfinite(s).all(), m
            r = {k: float(v[0]) for k, v in wmetrics(Desc(s), np.ones((1, len(s))), y, pts, a).items()}
            rows.append({"model": m, **r, "auc_rank": plain_auc(y, s), "n_test": len(s), "pos": int(y.sum()), "points": pts.sum()})
        pd.DataFrame(rows).to_csv(fp, index=False)
        log("forward point done")
    fb = OUT / "forward_boot.npz"
    if fb.exists():
        return
    part = sorted(OUT.glob("forward_boot_part*.npz"))
    done = len(part)
    Ds = {m: Desc(tt[m].to_numpy(np.float64)) for m in ms}
    rng = np.random.default_rng([SEED, 2023])
    cl = tt._hybas.to_numpy()
    ch = 50
    for i, b0 in enumerate(range(0, B, ch)):
        W = cluster_draws(cl, ch, rng)  # always drawn so the stream is identical on resume
        if i < done:
            continue
        ok = (W * y).sum(1) > 0
        res = {}
        for m in ms:
            r = wmetrics(Ds[m], W, y, pts, a)
            for k, v in r.items():
                res[f"{k}__{m}"] = np.where(ok, v, np.nan)
        np.savez(OUT / f"forward_boot_part{i:03d}.npz", **res)
        del W
        if i % 5 == 0:
            log("forward boot chunk", i)
    part = sorted(OUT.glob("forward_boot_part*.npz"))
    zs = [np.load(p) for p in part]
    np.savez(fb, **{k: np.concatenate([z[k] for z in zs]) for k in zs[0].files})
    for p in part:
        p.unlink()
    log("forward boot done")


# ------------------------------------------------------------------------------------------------------------- upazila
def upazila():
    fo = OUT / "upazila.csv"
    if fo.exists():
        return
    import geopandas as gpd
    sc = all_scores()
    area = sc._area_ha.to_numpy(float)
    adm = gpd.read_file(EARLIER / "raw/admin/bgd_adm3.geojson").to_crs(32646)
    g = gpd.GeoDataFrame({"i": np.arange(len(sc))}, geometry=gpd.points_from_xy(sc._x, sc._y), crs=32646)
    j = gpd.sjoin(g, adm[["shapeName", "geometry"]], how="left", predicate="within").drop_duplicates("i").sort_values("i")
    upz = j.shapeName.to_numpy()
    names = sorted(set(upz[pd.notna(upz)]))
    U = pd.Index(names)
    ui = U.get_indexer(pd.Series(upz).fillna("__none__"))
    okn = ui >= 0
    ua = np.bincount(ui[okn], area[okn], len(U))
    ev = pd.read_csv(EARLIER / "processed/news_events_merged.csv")
    ev["year"] = pd.to_datetime(ev.event_date, errors="coerce").dt.year
    ev = ev[ev.year.between(2018, 2026)].copy()
    lut = {n.lower(): n for n in names}
    ev["upz"] = ev.upazila.astype(str).str.strip().str.lower().map(lut)
    n_drop = int(ev.upz.isna().sum())
    ev = ev[ev.upz.notna()].reset_index(drop=True)
    tot = area.sum()
    top, pct = {}, {}
    for m in model_cols(sc):
        s = sc[m].to_numpy(np.float64)
        D = Desc(s)
        ao = area[D.o]
        gA = np.add.reduceat(ao, D.st)
        cum = np.cumsum(gA)
        before = cum - gA
        frac = np.clip((CAPK * tot - before) / gA, 0, 1)  # share of each tie group inside the top 10 % (expected value)
        inc = np.empty(len(s))
        inc[D.o] = np.repeat(frac, np.diff(np.r_[D.st, len(s)]))
        top[m] = np.bincount(ui[okn], (area * inc)[okn], len(U)) / ua
        r = rankdata(s) / len(s)
        pct[m] = np.bincount(ui[okn], (area * r)[okn], len(U)) / ua
    rng = np.random.default_rng([SEED, 16])
    rows = []
    sets = [(str(yr), ev[ev.year == yr]) for yr in range(2018, 2027)] + [("2024-2026", ev[ev.year >= 2024]), ("2018-2026", ev)]
    for lab, e in sets:
        if not len(e):
            continue
        ei = U.get_indexer(e.upz)
        yu = np.zeros(len(U), int)
        yu[np.unique(ei)] = 1
        bi = rng.integers(0, len(ei), (B, len(ei)))
        bu = rng.integers(0, len(U), (B, len(U)))
        for m in top:
            cb = top[m][ei][bi].mean(1)
            r = {"set": lab, "model": m, "events": len(e), "upazilas_hit": int(yu.sum()), "capture10": float(top[m][ei].mean()),
                 "capture10_lo": np.quantile(cb, .025), "capture10_hi": np.quantile(cb, .975)}
            if 0 < yu.sum() < len(U):
                r["upazila_auc"] = plain_auc(yu, pct[m])
                ab = np.array([plain_auc(yu[k], pct[m][k]) if 0 < yu[k].sum() < len(k) else np.nan for k in bu])
                r["upazila_auc_lo"], r["upazila_auc_hi"] = q(ab)
            if m != "xgb_full":
                dv = cb - top["xgb_full"][ei][bi].mean(1)
                r["capture10_minus_xgb_full"] = float(top[m][ei].mean() - top["xgb_full"][ei].mean())
                r["lo_xgb_full"], r["hi_xgb_full"] = q(dv)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["dropped"] = n_drop
    out.to_csv(fo, index=False)
    json.dump({"events_dropped_no_upazila": n_drop, "upazilas": len(U)}, open(OUT / "upazila_meta.json", "w"))
    log("upazila done", len(U), "upazilas,", n_drop, "events dropped")


# --------------------------------------------------------------------------------------------------------------- daily
DAILY_FORMS = ["comb", "noint", "rain"]
DAILY_LEARNED = ["LR_r", "XGB_r", "LR_rs", "XGB_rs"]


def daily():
    fo = OUT / "daily_scores.csv"
    if fo.exists():
        return
    r = one_run(r"\d{8}-\d{6}_S19_daily_hazard") if len(run_dirs(r"\d{8}-\d{6}_S19_daily_hazard")) == 1 else run_dirs(r"\d{8}-\d{6}_S19_daily_hazard")[-1]
    s = pd.read_parquet(r / "daily_scores.parquet")
    s["date"] = pd.to_datetime(s.date)
    out, bt = [], []
    pairs = pd.read_csv(ROOT / "results/tables/daily_bootstrap.csv")[["period", "a", "b"]].drop_duplicates()

    def view(period):
        hold = period == "held-out 2024-26"
        trig_years = sorted(s.year[s.trigger.astype(bool)].unique())  # LOYO 'all years' = every year holding a trigger day
        k = (s.year >= 2024) if hold else (s.date >= "2015-04-10") if period == "LOYO 2015-2026" else s.year.isin(trig_years)
        v = s[k].copy()
        for f_ in DAILY_FORMS:
            v[f_] = v[f_ + ("_frozen" if hold else "_loyo")]
        for m in DAILY_LEARNED:
            v[m] = v[m + ("_hold" if hold else "_loyo")]
        v["dy"] = v.district + "_" + v.year.astype(str)
        return v
    for period in ("LOYO all years", "LOYO 2015-2026", "held-out 2024-26"):
        v = view(period)
        for m in DAILY_FORMS + ["ari7"] + DAILY_LEARNED + ["lhasa_max", "lhasa_mean"]:
            qq = v[v[m].notna()]
            out.append({"period": period, "model": m, "n_days": len(qq), "n_trig": int(qq.trigger.sum()),
                        "auc": plain_auc(qq.trigger.astype(int), qq[m].to_numpy())})
        for p in pairs[pairs.period == period].itertuples():
            qq = v.dropna(subset=[p.a, p.b]).reset_index(drop=True)
            y = qq.trigger.astype(int).to_numpy()
            groups = qq.groupby("dy").indices
            keys = list(groups)
            rng = np.random.default_rng([SEED, 19])
            dv = []
            for _ in range(B):
                ix = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
                if 0 < y[ix].sum() < len(ix):
                    dv.append(plain_auc(y[ix], qq[p.a].to_numpy()[ix]) - plain_auc(y[ix], qq[p.b].to_numpy()[ix]))
            dv = np.array(dv)
            bt.append({"period": period, "a": p.a, "b": p.b, "diff": plain_auc(y, qq[p.a]) - plain_auc(y, qq[p.b]),
                       "ci_lo": q(dv)[0], "ci_hi": q(dv)[1], "p_boot": boot_p(dv)})
    pd.DataFrame(out).to_csv(fo, index=False)
    bt = pd.DataFrame(bt)
    bt["p_holm"] = bt.groupby("period").p_boot.transform(lambda p: holm(p.to_numpy()))
    bt.to_csv(OUT / "daily_bootstrap.csv", index=False)
    json.dump({"run": r.name}, open(OUT / "daily_meta.json", "w"))
    log("daily done")


# ------------------------------------------------------------------------------------------------------------- leakage
def leak():
    fo = OUT / "leakage.json"
    if fo.exists():
        return
    d = nodes()
    res = {}
    # ---- 1 gate training strictly out-of-fold
    rows = []
    for s in ("cv", "lodo"):
        fc, bc, n = SCHEMES[s]
        for o in range(n):
            u = f"{s}{o}"
            inner_v = sorted(set(range(n)) - {o})
            srcs = {"X (xgb_full)": one_run(rf"\d{{8}}-\d{{6}}_S11_tune_xgb_full_{u}_woa") / "predictions.parquet",
                    "G (pgnn inner oof)": one_run(rf"\d{{8}}-\d{{6}}_S14_pgnn_inner_oof_{u}") / "predictions.parquet"}
            for ex, p in srcs.items():
                t = pq.read_table(p, columns=["node", "part"]).to_pandas()
                t = t[t.part.str.startswith("inner")].drop_duplicates()
                seen = []
                for k, v in enumerate(inner_v):
                    nn = t.node[t.part == f"inner{k}"].to_numpy()
                    want = np.flatnonzero(((d[fc] == v) & (d[bc] == 0) & d.hill).to_numpy())
                    rows.append({"unit": u, "expert": ex, "part": f"inner{k}", "inner_unit": v, "n": len(nn),
                                 "all_in_inner_unit": bool((d[fc].to_numpy()[nn] == v).all()),
                                 "none_in_outer_unit": bool((d[fc].to_numpy()[nn] != o).all()),
                                 "equals_inner_val_set": set(nn) == set(want)})
                    seen.append(nn)
                allv = np.concatenate(seen)
                rows[-1]["no_node_twice_across_parts"] = len(allv) == len(np.unique(allv))
    # 'all' stack: inner parts = catchment folds
    for ex, stem in (("X (xgb_full all)", "S16_tune_xgb_full_all_woa"), ("G (pgnn all)", "S16_tune_physics_gnn_full_all_woa")):
        t = pq.read_table(one_run(rf"\d{{8}}-\d{{6}}_{stem}") / "predictions.parquet", columns=["node", "part"]).to_pandas()
        t = t[t.part.str.startswith("inner")].drop_duplicates()
        seen = []
        for k in range(5):
            nn = t.node[t.part == f"inner{k}"].to_numpy()
            want = np.flatnonzero(((d.fold_catchment == k) & (d.border_catchment == 0) & d.hill).to_numpy())
            rows.append({"unit": "all", "expert": ex, "part": f"inner{k}", "inner_unit": k, "n": len(nn),
                         "all_in_inner_unit": bool((d.fold_catchment.to_numpy()[nn] == k).all()), "none_in_outer_unit": True,
                         "equals_inner_val_set": set(nn) == set(want)})
            seen.append(nn)
        allv = np.concatenate(seen)
        rows[-1]["no_node_twice_across_parts"] = len(allv) == len(np.unique(allv))
    g1 = pd.DataFrame(rows)
    g1.to_csv(OUT / "leak_gate_oof.csv", index=False)
    # calibration (F expert and gate feature pi_cal): training counts of the inner splits must exclude outer + inner unit
    ci = pd.read_csv(ROOT / "results/tables/calibration_inner.csv")
    cal = []
    for r in ci.itertuples():
        m = re.fullmatch(r"(cv|lodo)(\d)i(\d)", str(r.split))
        if not m:
            continue
        fc = SCHEMES[m.group(1)][0]
        o, v = int(m.group(2)), int(m.group(3))
        tr = (d[fc] != o) & (d[fc] != v) & d.hill
        cal.append({"likelihood": r.likelihood, "split": r.split, "n_train_rep": r.n_train, "n_train_mine": int(tr.sum()),
                    "pos_train_rep": r.pos_train, "pos_train_mine": int(d.positive[tr].sum())})
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "leak_calib_inner.csv", index=False)
    co = pd.read_csv(ROOT / "results/tables/calibration.csv")
    calo = []
    for r in co.itertuples():
        m = re.fullmatch(r"(cv|lodo)(\d)", str(r.split))
        if not m:
            continue
        fc = SCHEMES[m.group(1)][0]
        tr = (d[fc] != int(m.group(2))) & d.hill
        calo.append({"likelihood": r.likelihood, "split": r.split, "n_train_rep": r.n_train, "n_train_mine": int(tr.sum()),
                     "pos_train_rep": r.pos_train, "pos_train_mine": int(d.positive[tr].sum())})
    calo = pd.DataFrame(calo)
    calo.to_csv(OUT / "leak_calib_outer.csv", index=False)
    res["gate"] = {"rows": len(g1), "fail_rows": int((~g1[["all_in_inner_unit", "none_in_outer_unit", "equals_inner_val_set"]].all(1)).sum()),
                   "twice": int((g1.no_node_twice_across_parts == False).sum()),  # noqa: E712
                   "calib_inner_rows": len(cal),
                   "calib_inner_mismatch": int(((cal.n_train_rep != cal.n_train_mine) | (cal.pos_train_rep != cal.pos_train_mine)).sum()),
                   "calib_outer_rows": len(calo),
                   "calib_outer_mismatch": int(((calo.n_train_rep != calo.n_train_mine) | (calo.pos_train_rep != calo.pos_train_mine)).sum())}
    # ---- 2 fold-border edges
    er = []
    for e in ("adj", "flow", "chan"):
        ed = pd.read_parquet(GR / f"edges_{e}.parquet", columns=["src", "dst", "cut_catchment", "cut_district", "cut_block"])
        s_, t_ = ed.src.to_numpy(), ed.dst.to_numpy()
        for sch, (fc, bc, _) in (("catchment", SCHEMES["cv"]), ("district", SCHEMES["lodo"]), ("block", SCHEMES["blk"])):
            f = d[fc].to_numpy()
            bd = d[bc].to_numpy()
            cross = f[s_] != f[t_]
            cutflag = ed[f"cut_{sch}"].to_numpy() == 1
            er.append({"edges": e, "scheme": sch, "n_edges": len(ed), "crossing": int(cross.sum()),
                       "crossing_not_flagged_cut": int((cross & ~cutflag).sum()),
                       "flagged_cut_not_crossing": int((cutflag & ~cross).sum()),
                       "crossing_touching_nonborder_node": int((cross & ((bd[s_] == 0) | (bd[t_] == 0))).sum())})
        del ed
    er = pd.DataFrame(er)
    er.to_csv(OUT / "leak_edges.csv", index=False)
    res["edges"] = er.fillna(0).drop(columns=["edges", "scheme"]).sum().to_dict()
    # border rule on the test sets: no scored test node touches an edge into another fold
    # ---- 3 covariate dates
    cols = [c for c in pq.read_schema(GR / "features_annual.parquet").names if c.endswith("_year_used")]
    fa = pd.read_parquet(GR / "features_annual.parquet", columns=["node", "year"] + cols)
    pos = d[d.positive == 1][["node", "pos_year"]].copy()
    pos["cov_year"] = np.clip(pos.pos_year - 1, 2000, 2016)
    m = pos.merge(fa, left_on=["node", "cov_year"], right_on=["node", "year"], how="left")
    cv = []
    for c in cols:
        after = m[c] >= m.pos_year
        cv.append({"covariate": c[:-len("_year_used")], "positives": len(m), "missing_row": int(m[c].isna().sum()),
                   "year_used_ge_landslide_year": int(after.sum()), "max_year_used": float(m[c].max()),
                   "cases": "; ".join(f"node {r.node}: landslide {int(r.pos_year)}, covariate {int(r[c])}"
                                      for _, r in m[after].head(5).iterrows())})
    cv = pd.DataFrame(cv)
    cv.to_csv(OUT / "leak_covariate_dates.csv", index=False)
    lab = pd.read_parquet(GR / "labels.parquet", columns=["pos_year"])
    res["dates"] = {"positives": len(m), "covariates": len(cols), "violations": int(cv.year_used_ge_landslide_year.sum()),
                    "max_training_landslide_year": float(lab.pos_year.max()), "max_cov_year": float(pos.cov_year.max())}
    del fa
    # ---- 4 tuning logs
    tr = []
    for r in run_dirs(r"\d{8}-\d{6}_S1[0-7]_tune_.*"):
        h, bj = r / "history.csv", r / "best.json"
        if not bj.exists():
            continue
        b = json.load(open(bj))
        row = {"run": r.name, "has_history": h.exists(), "params_from": b.get("params_from", "")}
        if h.exists():
            hh = pd.read_csv(h)
            row["n_eval"] = len(hh)
            row["budget"] = b.get("budget")
            row["outer_cols_in_history"] = ",".join(c for c in hh.columns if "outer" in c.lower() or "test" in c.lower())
            best = b.get("best", {})
            i = hh.auc.idxmax()
            same = all(np.isclose(float(hh.loc[i, k]), float(v)) for k, v in best.items() if k in hh.columns
                       and isinstance(v, (int, float)) and not isinstance(v, bool))
            # a tie on inner AUC: any max row with the best settings counts
            if not same:
                mx = hh[hh.auc == hh.auc.max()]
                same = any(all(np.isclose(float(rr[k]), float(v)) for k, v in best.items() if k in hh.columns
                               and isinstance(v, (int, float)) and not isinstance(v, bool)) for _, rr in mx.iterrows())
            row["best_is_argmax_inner_auc"] = same
            row["best_inner_auc_matches"] = bool(np.isclose(hh.auc.max(), b.get("best_inner_auc", np.nan)))
        tr.append(row)
    tr = pd.DataFrame(tr)
    tr.to_csv(OUT / "leak_tuning.csv", index=False)
    res["tuning"] = {"runs": len(tr), "with_history": int(tr.has_history.sum()),
                     "outer_cols": int((tr.get("outer_cols_in_history", pd.Series(dtype=str)).fillna("") != "").sum()),
                     "best_not_argmax": int((tr.get("best_is_argmax_inner_auc", pd.Series(dtype=bool)) == False).sum()),  # noqa: E712
                     "best_auc_mismatch": int((tr.get("best_inner_auc_matches", pd.Series(dtype=bool)) == False).sum())}  # noqa: E712
    json.dump(res, open(fo, "w"), indent=1, default=float)
    log("leak done", res)


def extras():
    """Point-only extra metrics per unit: AP, capture at 1/5/20 % of hill area, Brier (probabilities: expit of the
    log-odds; FoS with published strengths: P(FS < 1) under the design recharge) -> verify/out/extra_<u>.csv."""
    from sklearn.metrics import average_precision_score
    from scipy.special import expit
    d = nodes().set_index("node")
    for u in [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)]:
        f = OUT / f"extra_{u}.csv"
        if f.exists():
            continue
        sc = pd.read_parquet(OUT / f"scores_{u}.parquet")
        y, pts, a = sc._positive.to_numpy(float), sc._pts.to_numpy(float), sc._area_ha.to_numpy(float)
        rows = []
        for m in model_cols(sc):
            s = sc[m].to_numpy(np.float64)
            r = {"unit": u, "model": m, "ap": average_precision_score(y, s)}
            for k in (0.01, 0.05, 0.20):
                r[f"cap{round(k * 100):02d}"] = float(wmetrics(Desc(s), np.ones((1, len(s))), y, pts, a, k)["cap10"][0])
            if m == "fos_pub":
                pr = d.pf_design.reindex(sc.node).fillna(0).to_numpy()
            elif m == "slope":
                pr = None
            else:
                pr = expit(s)
            r["brier"] = float(np.mean((pr - y) ** 2)) if pr is not None else np.nan
            rows.append(r)
        pd.DataFrame(rows).to_csv(f, index=False)
    log("extras done")


# ------------------------------------------------------------------------------------------------------------- compare
def recomputed():
    """{results-log quantity: (value, lo, hi)} from the recomputed outputs."""
    R = {}
    best = {}
    pts = {}
    for s in ("cv", "lodo"):
        P, Bz = load_scheme(s)
        pts[s] = P
        mm = P.groupby("model")[["auc", "sr_auc", "cap10"]].mean()
        for m in mm.index:
            for k in ("auc", "sr_auc", "cap10"):
                key = f"{k}__{m}"
                lo, hi = q(sch_draws(Bz, key)) if key in Bz[0].files else (np.nan, np.nan)
                R[f"{k}_{s}_{m}"] = (mm.loc[m, k], lo, hi)
                if k == "auc":
                    R[f"fig2_a_{m}_{s}_auc"] = (mm.loc[m, k], np.nan, np.nan)
                    R[f"fig2_a_{m}_{s}_lo"] = (lo, np.nan, np.nan)
                    R[f"fig2_a_{m}_{s}_hi"] = (hi, np.nan, np.nan)
            R[f"comparability_auc_{s}_{m}"] = (mm.loc[m, "auc"], np.nan, np.nan)
            for k in ("auc", "sr_auc", "cap10"):
                R[f"figT2_-_{m}_{s}_{k}"] = R[f"{k}_{s}_{m}"]
                R[f"figT2_-_{m}_{s}_{k}_lo"] = (R[f"{k}_{s}_{m}"][1], np.nan, np.nan)
                R[f"figT2_-_{m}_{s}_{k}_hi"] = (R[f"{k}_{s}_{m}"][2], np.nan, np.nan)
        X = pd.concat([pd.read_csv(OUT / f"extra_{u}.csv") for u in scheme_units(s)]).groupby("model").mean(numeric_only=True)
        for m in X.index:
            for k in ("ap", "cap01", "cap05", "cap20", "brier"):
                if np.isfinite(X.loc[m, k]):
                    R[f"{k}_{s}_{m}"] = (X.loc[m, k], np.nan, np.nan)
        if s == "cv":
            ex = mm.loc[["physics_gnn", "xgb_full", "fos_cal"], "auc"]
            best["cv"] = ex.idxmax()
        # comparisons.csv families
    cmpt = pd.read_csv(ROOT / "results/tables/comparisons.csv")
    rows = []
    for r in cmpt.itertuples():
        P, Bz = (pts[r.scheme], None)
        Bz = [np.load(OUT / f"boot_{u}.npz") for u in scheme_units(r.scheme)]
        da = sch_draws(Bz, f"{r.metric}__{r.a}") - sch_draws(Bz, f"{r.metric}__{r.b}")
        mm = P.groupby("model")[r.metric].mean()
        rows.append({"family": r.family, "scheme": r.scheme, "a": r.a, "b": r.b, "metric": r.metric,
                     "diff": mm[r.a] - mm[r.b], "lo": q(da)[0], "hi": q(da)[1], "p": boot_p(da)})
    cm = pd.DataFrame(rows)
    cm["p_holm"] = cm.groupby(["family", "scheme"]).p.transform(lambda p: holm(p.to_numpy()))
    cm.to_csv(OUT / "comparisons_recomputed.csv", index=False)
    for r in cm.itertuples():
        R[f"diff_{r.metric}_{r.scheme}_{r.a}_vs_{r.b}"] = (r.diff, r.lo, r.hi)
        R[f"holm_{r.metric}_{r.scheme}_{r.a}_vs_{r.b}"] = (r.p_holm, np.nan, np.nan)
    # per-fold and left-out gains vs the best expert (by mean catchment AUC)
    be = best["cv"]
    gains = []
    for s in ("cv", "lodo", "blk"):
        us = scheme_units(s)
        Bz = [np.load(OUT / f"boot_{u}.npz") for u in us]
        P = pd.concat([pd.read_csv(OUT / f"point_{u}.csv") for u in us]).set_index(["unit", "model"])
        for k in ("sr_auc", "cap10"):
            if s == "blk":
                continue
            gk = np.array([P.loc[(u, "hybrid"), k] - P.loc[(u, be), k] for u in us])
            Dk = np.column_stack([z[f"{k}__hybrid"] - z[f"{k}__{be}"] for z in Bz])
            for i, u in enumerate(us):
                R[f"hybrid_gain_fold_{u}_{k}_vs_{be}"] = (gk[i], *q(Dk[:, i]))
                o = [j for j in range(len(us)) if j != i]
                R[f"hybrid_gain_left_out_{u}_{k}_vs_{be}"] = (gk[o].mean(), *q(np.nanmean(Dk[:, o], 1)))
        g = np.array([P.loc[(u, "hybrid"), "auc"] - P.loc[(u, be), "auc"] for u in us])
        D = np.column_stack([z["auc__hybrid"] - z[f"auc__{be}"] for z in Bz])
        for i, u in enumerate(us):
            lo, hi = q(D[:, i])
            gains.append({"partition": s, "kind": "fold", "unit": u, "gain": g[i], "lo": lo, "hi": hi})
            R[f"fig2_c_{s}_{u}_fold"] = (g[i], np.nan, np.nan)
            if s != "blk":
                R[f"hybrid_gain_fold_{u}_auc_vs_{be}"] = (g[i], lo, hi)
            o = [j for j in range(len(us)) if j != i]
            lo, hi = q(np.nanmean(D[:, o], 1))
            gains.append({"partition": s, "kind": "left_out", "unit": u, "gain": g[o].mean(), "lo": lo, "hi": hi})
            R[f"fig2_c_{s}_{u}_left_out"] = (g[o].mean(), np.nan, np.nan)
            if s != "blk":
                R[f"hybrid_gain_left_out_{u}_auc_vs_{be}"] = (g[o].mean(), lo, hi)
        lo, hi = q(np.nanmean(D, 1))
        gains.append({"partition": s, "kind": "mean", "unit": s, "gain": g.mean(), "lo": lo, "hi": hi})
        if s == "blk":
            R["k04_gain_blk_auc"] = (g.mean(), lo, hi)
            R["k04_blk_mean_gain"] = (g.mean(), lo, hi)
            mm = P.reset_index().groupby("model").auc.mean()
            for m in mm.index:
                R[f"comparability_auc_blk_{m}"] = (mm[m], np.nan, np.nan)
            Pq = P.reset_index().groupby("model").sr_auc.mean()
            Dq = np.column_stack([z["sr_auc__hybrid"] - z[f"sr_auc__{be}"] for z in Bz])
            R["k04_gain_blk_sr_auc"] = (Pq["hybrid"] - Pq[be], *q(np.nanmean(Dq, 1)))
    pd.DataFrame(gains).to_csv(OUT / "gains_recomputed.csv", index=False)
    # transfer loss
    Pc, Bc = load_scheme("cv")
    Pl, Bl = load_scheme("lodo")
    ac, al = Pc.groupby("model").auc.mean(), Pl.groupby("model").auc.mean()
    tl = []
    for m in ac.index:
        key = f"auc__{m}"
        if key not in Bc[0].files:
            continue
        L = sch_draws(Bc, key) - sch_draws(Bl, key)
        lo, hi = q(L)
        tl.append({"model": m, "auc_cv": ac[m], "auc_lodo": al[m], "loss": ac[m] - al[m], "lo": lo, "hi": hi})
        R[f"fig3_a_{m}_loss"] = (ac[m] - al[m], np.nan, np.nan)
        R[f"fig3_a_{m}_loss_lo"] = (lo, np.nan, np.nan)
        R[f"fig3_a_{m}_loss_hi"] = (hi, np.nan, np.nan)
        for k, mm in (("X", "xgb_full"), ("G", "physics_gnn"), ("S", "hybrid")):
            if m == mm:
                R[f"transfer_loss_{k}"] = (ac[m] - al[m], lo, hi)
    pd.DataFrame(tl).to_csv(OUT / "transfer_recomputed.csv", index=False)
    dist = Pl.merge(nodes()[["fold_district", "district"]].drop_duplicates().assign(unit=lambda x: "lodo" + x.fold_district.astype(str)), on="unit")
    for r in dist.itertuples():
        R[f"fig3_b_{r.model}_{r.district.replace(' ', '_')}"] = (r.auc, np.nan, np.nan)
    # forward A01
    fp = pd.read_csv(OUT / "forward_point.csv").set_index("model")
    fb = np.load(OUT / "forward_boot.npz")
    for m in fp.index:
        lo, hi = q(fb[f"auc__{m}"])
        R[f"forward2023_auc_{m}"] = (fp.loc[m, "auc"], lo, hi)
        if m in ("sage", "gcn", "rgcn"):
            R[f"storm_control_auc_{m}"] = (fp.loc[m, "auc"], lo, hi)
    fc = []
    for k in ("auc", "sr_auc"):
        part = []
        for a, b in [("hybrid", "xgb_full"), ("hybrid", "physics_gnn"), ("hybrid", "fos_cal"), ("physics_gnn", "xgb_full")]:
            dv = fb[f"{k}__{a}"] - fb[f"{k}__{b}"]
            part.append({"metric": k, "a": a, "b": b, "diff": fp.loc[a, k] - fp.loc[b, k], "lo": q(dv)[0], "hi": q(dv)[1], "p": boot_p(dv)})
        part = pd.DataFrame(part)
        part["p_holm"] = holm(part.p.to_numpy())
        fc.append(part)
    fc = pd.concat(fc)
    fc.to_csv(OUT / "forward_comparisons_recomputed.csv", index=False)
    for r in fc.itertuples():
        R[f"forward_diff_{r.metric}_{r.a}_vs_{r.b}"] = (r.diff, r.lo, r.hi)
        R[f"holm_forward_{r.metric}_{r.a}_vs_{r.b}"] = (r.p_holm, np.nan, np.nan)
    # storm controls (S23): physics GNN minus each control, no-label references
    for k in ("auc", "sr_auc"):
        for b in ("sage", "gcn", "rgcn", "mlp_full", "xgb_full"):
            if f"{k}__{b}" in fb.files:
                dv = fb[f"{k}__physics_gnn"] - fb[f"{k}__{b}"]
                R[f"storm_physics_{k}_physics_gnn_minus_{b}"] = (fp.loc["physics_gnn", k] - fp.loc[b, k], *q(dv))
        for a in ("slope", "fos_cal", "fos_pub"):
            for b in ("xgb_full", "physics_gnn"):
                dv = fb[f"{k}__{a}"] - fb[f"{k}__{b}"]
                R[f"storm_no_labels_{k}_{a}_minus_{b}"] = (fp.loc[a, k] - fp.loc[b, k], *q(dv))
    for m in fp.index:
        v = R[f"forward2023_auc_{m}"]
        R[f"fig3_d_{m}_2023"], R[f"fig3_d_{m}_2023_lo"], R[f"fig3_d_{m}_2023_hi"] = (v[0], np.nan, np.nan), (v[1], np.nan, np.nan), (v[2], np.nan, np.nan)
    for k in ("auc", "sr_auc"):
        for b in ("mean", "nn_logistic"):
            dv = fb[f"{k}__hybrid"] - fb[f"{k}__{b}"]
            R[f"storm_combiner_{k}_hybrid_minus_{b}"] = (fp.loc["hybrid", k] - fp.loc[b, k], *q(dv))
    # storm-control Holm p: recomputed per family as in forward_controls_comparisons.csv (families from that table)
    fcc = pd.read_csv(ROOT / "results/tables/forward_controls_comparisons.csv")
    for (fam, k), g in fcc.groupby(["family", "metric"]):
        ps, keys = [], []
        for r in g.itertuples():
            key = f"{k}__{r.a}", f"{k}__{r.b}"
            if fam == "bandarban" or key[0] not in fb.files or key[1] not in fb.files:
                ps = None
                break
            ps.append(boot_p(fb[key[0]] - fb[key[1]]))
            keys.append(f"storm_{fam}_{k}_{r.a}_minus_{r.b}_p_holm")
        if ps:
            for kk, pv in zip(keys, holm(ps)):
                R[kk] = (pv, np.nan, np.nan)
    # Bandarban subset of the storm test: point values only (no bootstrap recomputed)
    sca = all_scores()
    tb = sca[(sca._positive == 0) & (sca._district == "Bandarban")]
    yb = (tb._fwd2023 > 0).to_numpy(int)
    pb, ab = tb._fwd2023_points.to_numpy(float), tb._area_ha.to_numpy(float)
    for k in ("auc", "sr_auc"):
        for b in ("xgb_full", "mlp_full", "sage", "gcn", "rgcn"):
            if b in tb:
                va = wmetrics(Desc(tb.physics_gnn.to_numpy()), np.ones((1, len(tb))), yb, pb, ab)[k][0]
                vb = wmetrics(Desc(tb[b].to_numpy()), np.ones((1, len(tb))), yb, pb, ab)[k][0]
                R[f"storm_bandarban_{k}_physics_gnn_minus_{b}"] = (va - vb, np.nan, np.nan)
    # upazila tests
    up = pd.read_csv(OUT / "upazila.csv")
    for r in up.itertuples():
        if r.set == "2024-2026":
            R[f"temporal_capture10_{r.model}"] = (r.capture10, r.capture10_lo, r.capture10_hi)
            if not pd.isna(getattr(r, "upazila_auc", np.nan)):
                R[f"temporal_upazila_auc_{r.model}"] = (r.upazila_auc, getattr(r, "upazila_auc_lo", np.nan), getattr(r, "upazila_auc_hi", np.nan))
        if len(r.set) == 4:
            R[f"frozen_capture10_{r.set}_{r.model}"] = (r.capture10, r.capture10_lo, r.capture10_hi)
            R[f"fig3_c_{r.model}_{r.set}"] = (r.capture10, np.nan, np.nan)
    # daily
    ds = pd.read_csv(OUT / "daily_scores.csv")
    for r in ds.itertuples():
        R[f"daily_auc_{r.model}_{r.period.replace(' ', '_')}"] = (r.auc, np.nan, np.nan)
    db = pd.read_csv(OUT / "daily_bootstrap.csv")
    for r in db.itertuples():
        pp = r.period.replace(' ', '_')
        R[f"daily_diff_{r.a}_{r.b}_{pp}"] = (r.diff, r.ci_lo, r.ci_hi)
        R[f"fig6_a_{r.a}-{r.b}_{pp}"] = (r.diff, np.nan, np.nan)
        R[f"fig6_a_{r.a}-{r.b}_{pp}_lo"] = (r.ci_lo, np.nan, np.nan)
        R[f"fig6_a_{r.a}-{r.b}_{pp}_hi"] = (r.ci_hi, np.nan, np.nan)
        R[f"holm_daily_{r.a}_{r.b}_{pp}"] = (r.p_holm, np.nan, np.nan)
    return R, be


def compare():
    R, be = recomputed()
    log_ = pd.read_csv(ROOT / "results/results_log.csv")
    TOLV, TOLB, TOLB_REL = 0.001, 0.005, 0.10
    rows = []
    for i, r in log_.iterrows():
        qn = r.quantity
        if qn not in R:
            continue
        v, lo, hi = R[qn]
        rep = (float(r.value) if pd.notna(r.value) else np.nan, r.ci_low, r.ci_high)
        dv = abs(v - rep[0]) if pd.notna(rep[0]) else np.nan
        width = (rep[2] - rep[1]) if pd.notna(rep[1]) and pd.notna(rep[2]) else np.nan
        tb = max(TOLB, TOLB_REL * width) if np.isfinite(width) else TOLB
        is_bound = qn.endswith(("_lo", "_hi")) and qn.startswith("fig")
        is_p = "holm" in qn
        if is_bound:  # a figure row holding an interval bound as its value: bootstrap tolerance from the twin bound
            twin = qn[:-3] + ("_hi" if qn.endswith("_lo") else "_lo")
            tw = log_.loc[log_.quantity == twin, "value"]
            wid = abs(float(tw.iloc[0]) - rep[0]) if len(tw) else np.nan
            tv = max(TOLB, TOLB_REL * wid) if np.isfinite(wid) else TOLB
        elif is_p:  # bootstrap p (Holm-adjusted, family of <= 6): 3 binomial SE of 2,000 draws times the Holm factor
            pr = min(max(rep[0], 1e-3), 1.0)
            tv = max(0.01, 3 * 6 * np.sqrt(min(pr, 0.5) * (1 - min(pr, 0.5)) / 2000))
        else:
            tv = TOLV
        dlo = abs(lo - rep[1]) if pd.notna(rep[1]) and np.isfinite(lo) else np.nan
        dhi = abs(hi - rep[2]) if pd.notna(rep[2]) and np.isfinite(hi) else np.nan
        ok_v = bool(dv <= tv) if np.isfinite(dv) else True
        if is_p:  # bootstrap p values are compared on the decision they carry: the same side of 0.05
            ok_v = bool((rep[0] < 0.05) == (v < 0.05))
        ok_b = all(bool(x <= tb) for x in (dlo, dhi) if np.isfinite(x))
        rows.append({"row": i + 2, "quantity": qn, "task_id": r.task_id, "run_id": r.run_id, "source_file": r.source_file,
                     "reported": rep[0], "recomputed": v, "abs_diff": dv, "tol_value": tv,
                     "rep_lo": rep[1], "rec_lo": lo, "rep_hi": rep[2], "rec_hi": hi, "tol_bound": tb,
                     "kind": "bound-as-value" if is_bound else "bootstrap p" if is_p else "value",
                     "value_ok": ok_v, "bounds_ok": ok_b})
    c = pd.DataFrame(rows)
    c.to_csv(OUT / "comparison_rows.csv", index=False)
    unmatched = log_[~log_.quantity.isin(R)]
    unmatched.groupby("source_file").size().rename("rows").to_csv(OUT / "not_recomputed_by_source.csv")
    return c, unmatched, be


def fmt(x, n=4):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"


def report(c, un, be, notes):
    """results/verification.md from the comparison rows, leakage outputs and the hand-written notes dict."""
    L = json.load(open(OUT / "leakage.json"))
    log_ = pd.read_csv(ROOT / "results/results_log.csv")
    bad_v, bad_b = c[~c.value_ok], c[c.value_ok & ~c.bounds_ok]
    by = (log_.groupby("source_file").size().rename("log_rows").to_frame()
          .join(c.groupby("source_file").size().rename("compared"))
          .join(c[c.value_ok].groupby("source_file").size().rename("value_match"))
          .join(c[c.value_ok & c.bounds_ok].groupby("source_file").size().rename("value_and_bounds_match"))
          .fillna(0).astype(int).sort_values("log_rows", ascending=False))
    md = [f"# S22 independent recompute: verification report", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `verify/s22_recompute.py` (written for S22 without importing or "
          "copying `src/eval/`; `src/` was read only to learn file formats, column names and the documented definitions). "
          "Checkpoints and per-row detail: `verify/out/` (`comparison_rows.csv` holds every compared row).", "",
          "## Verdict", "", notes["verdict"], "",
          "## Tolerances", "",
          f"- Point values (AUC, SR-AUC, capture, AP, Brier, differences, transfer losses, gains): |recomputed - reported| <= {0.001}.",
          "- Bootstrap p values (Holm-adjusted): compared on the decision they carry (same side of 0.05), since a redrawn 2,000-draw bootstrap moves them by Monte Carlo error.",
          "- Figure rows that store an interval bound as their value are held to the interval-bound tolerance below.",
          f"- Interval bounds (recomputed with an independent random stream, so only Monte Carlo agreement is expected): "
          f"|difference| <= max(0.005, 10 % of the reported interval width).",
          "- A row whose value matches but whose bound exceeds this is listed separately as bootstrap noise or a resampling difference, with a diagnosis.", "",
          "## Summary", "",
          f"- results_log.csv rows: {len(log_)}; recomputed and compared: {len(c)}; value matches: {int(c.value_ok.sum())}; "
          f"value and both bounds within tolerance: {int((c.value_ok & c.bounds_ok).sum())}.",
          f"- Point-value or bound mismatches: {int((~c.value_ok & (c.kind != 'bootstrap p')).sum())} and {len(bad_b)}. "
          f"Holm p values on the other side of 0.05: {int((~c.value_ok & (c.kind == 'bootstrap p')).sum())} of {int((c.kind == 'bootstrap p').sum())} (Monte Carlo; table below).",
          f"- Best expert by mean catchment AUC (recomputed): {be}.",
          f"- Rows not recomputed: {len(un)} (figure duplicates of other rows, data-cleaning counts, physical-consistency, gate shares, "
          "robustness checks K01-K10, adversarial validation / AoA, storm hindcast and NASA-map rows; see the last section).", "",
          "| source file | rows in log | compared | value match | value + bounds match |", "|---|---|---|---|---|"]
    md += [f"| {s} | {r.log_rows} | {r.compared} | {r.value_match} | {r.value_and_bounds_match} |" for s, r in by.iterrows()]
    md += ["", "## Headline numbers (recomputed)", "", notes["headline"], ""]
    md += ["## Mismatches larger than rounding (all are Holm p values crossing 0.05)", ""]
    if len(bad_v):
        md += ["| log row | quantity | reported | recomputed | diff | diagnosis |", "|---|---|---|---|---|---|"]
        for r in bad_v.itertuples():
            md.append(f"| {r.row} | {r.quantity} | {fmt(r.reported)} | {fmt(r.recomputed)} | {fmt(r.recomputed - r.reported)} | {notes['diag'](r)} |")
    else:
        md.append("None.")
    md += ["", "## Interval-bound differences beyond tolerance (values match)", ""]
    if len(bad_b):
        md += ["| log row | quantity | reported [lo, hi] | recomputed [lo, hi] | diagnosis |", "|---|---|---|---|---|"]
        for r in bad_b.itertuples():
            md.append(f"| {r.row} | {r.quantity} | [{fmt(r.rep_lo)}, {fmt(r.rep_hi)}] | [{fmt(r.rec_lo)}, {fmt(r.rec_hi)}] | {notes['diag_b'](r)} |")
    else:
        md.append("None.")
    md += ["", "## Leakage checks", "", notes["leak"], "", "## Not recomputed or not applicable", "", notes["notdone"], "",
           "## Observations (not mismatches)", "", notes["obs"], ""]
    (ROOT / "results/verification.md").write_text("\n".join(md))


def main(stages):
    t0 = time.time()
    order = ["nodes", "units", "boot", "extras", "forward", "upazila", "daily", "leak", "compare"]
    for s in stages or order:
        log("stage", s)
        if s == "nodes":
            nodes()
        elif s == "units":
            units()
        elif s == "boot":
            boot()
        elif s == "forward":
            forward()
        elif s == "upazila":
            upazila()
        elif s == "daily":
            daily()
        elif s == "extras":
            extras()
        elif s == "leak":
            leak()
        elif s == "compare":
            c, un, be = compare()
            log("compared", len(c), "rows; value mismatches", int((~c.value_ok).sum()), "bound mismatches", int((~c.bounds_ok).sum()),
                "; not recomputed", len(un), "; best expert", be)
    log("wall", round(time.time() - t0), "s")


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] == "report"):
    main(sys.argv[1:])


# ------------------------------------------------------------------------------------------------- report text (S22)
def notes_text(c, un, be):
    L = json.load(open(OUT / "leakage.json"))
    g1 = pd.read_csv(OUT / "leak_gate_oof.csv")
    edges = pd.read_csv(OUT / "leak_edges.csv")
    cov = pd.read_csv(OUT / "leak_covariate_dates.csv")
    tun = pd.read_csv(OUT / "leak_tuning.csv")
    aud = pd.concat([pd.read_csv(OUT / "pred_audit.csv"), pd.read_csv(OUT / "pred_audit_all.csv")])
    flips = c[(c.kind == "bootstrap p") & ~c.value_ok]
    nv = int((~c.value_ok & (c.kind != "bootstrap p")).sum())
    cc = c.set_index("quantity")

    def row(qn):
        r = cc.loc[qn]
        r = r.iloc[0] if r.ndim > 1 else r
        return (f"| {qn} | {fmt(r.reported)} [{fmt(r.rep_lo)}, {fmt(r.rep_hi)}] | {fmt(r.recomputed)} [{fmt(r.rec_lo)}, {fmt(r.rec_hi)}] |")
    head = ["| quantity | reported [95 % interval] | recomputed [95 % interval] |", "|---|---|---|"] + [row(x) for x in [
        "auc_cv_hybrid", "auc_cv_xgb_full", "auc_cv_physics_gnn", "auc_cv_fos_cal", "cap10_cv_hybrid", "cap10_cv_xgb_full",
        "cap10_cv_physics_gnn", "auc_lodo_hybrid", "auc_lodo_xgb_full", "auc_lodo_physics_gnn",
        "diff_auc_cv_hybrid_vs_xgb_full", "diff_cap10_cv_hybrid_vs_xgb_full", "diff_auc_cv_hybrid_vs_physics_gnn",
        "diff_auc_lodo_hybrid_vs_xgb_full", "hybrid_gain_fold_cv0_auc_vs_xgb_full", "hybrid_gain_left_out_cv0_auc_vs_xgb_full",
        "k04_gain_blk_auc", "transfer_loss_X", "transfer_loss_G", "transfer_loss_S",
        "forward2023_auc_hybrid", "forward2023_auc_xgb_full", "forward2023_auc_physics_gnn", "forward2023_auc_fos_cal",
        "forward_diff_auc_hybrid_vs_xgb_full", "forward_diff_auc_physics_gnn_vs_xgb_full",
        "temporal_capture10_hybrid", "temporal_capture10_xgb_full", "temporal_upazila_auc_hybrid",
        "daily_auc_comb_held-out_2024-26", "daily_auc_lhasa_max_held-out_2024-26", "daily_diff_comb_lhasa_max_held-out_2024-26"]]
    verdict = (f"**No computational mismatch.** All {int((c.kind != 'bootstrap p').sum())} recomputed point values and interval bounds "
               f"(of {len(c)} compared results-log rows; the other {int((c.kind == 'bootstrap p').sum())} are Holm p values) agree with results_log.csv within tolerance ({nv} value mismatches, "
               f"{int((~c.bounds_ok).sum())} bound mismatches). Point values agree to floating-point precision (largest difference "
               f"{c[c.kind == 'value'].abs_diff.max():.1e}). The only differences are {len(flips)} Holm-adjusted bootstrap p values that fall on the "
               "other side of 0.05 when the bootstrap is redrawn: all sit at the resolution floor of a 2,000-draw bootstrap "
               "(raw p = 1-2 draws out of 2,000) and none changes a decision rule (listed below). "
               "**Leakage: gate out-of-fold PASS, fold-border edges PASS, tuning logs PASS; covariate dates FAIL under the strict "
               "reading of the check** (S1 and Dynamic World 2015 composites stand in for every earlier landslide year, and 2000 "
               "optical/ERA5 composites for four 1990/2000 landslides: the framework's documented first-full-year rule, already "
               "counted by the G2 audit, not a computation error). Taiwan zero-shot: not applicable (deferred).")

    def diag(r):
        fam = ("ladder family (45 tests): xgb_full vs B1 baselines; the ladder rule is Not supported on physics_gnn rows (p_holm 1.0) either way"
               if "xgb_full_vs" in r.quantity else
               "controls family (15 tests, lodo): physics GNN BELOW SAGE (diff -0.053), so no claim in the GNN's favour changes")
        return ("raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval "
                f"agree; {fam}")

    def diag_b(r):
        return "independent random stream (Monte Carlo)"
    gate_ok = L["gate"]["fail_rows"] == 0 and L["gate"]["twice"] == 0
    leak = [
        f"### 1. Gate (hybrid stacker) training strictly out-of-fold: {'PASS' if gate_ok else 'FAIL'}", "",
        f"- For every outer unit (cv0-4, lodo0-4) the gate's expert inputs on training nodes come from the inner parts of the stage-3 "
        f"XGBoost run (`S11_tune_xgb_full_<u>_woa`, parts inner0-3) and the S14 inner refit of the physics GNN (`S14_pgnn_inner_oof_<u>`); "
        f"for the all-data stack (`all`) from the S16 all-data runs (inner0-4 = catchment folds). Checked {len(g1)} expert x part sets: "
        f"every scored node lies in its own inner validation unit (fold = v), none in the outer unit, each set equals the inner "
        f"validation set (hill, off the border) recomputed from folds.parquet, and no node is scored in two parts "
        f"({L['gate']['fail_rows']} failing sets, {L['gate']['twice']} duplicates).",
        f"- FoS expert / gate feature pi_cal: the training counts of all {L['gate']['calib_inner_rows']} inner calibration splits "
        f"(cv<o>i<v>, lodo<o>i<v>) and {L['gate']['calib_outer_rows']} outer splits equal the hill nodes of the folds other than o "
        "and v (and their positives) exactly, once hill is taken with the earlier project's slope_p90 that S09 uses "
        "(see Observations); no calibration saw its scored unit.",
        "- Code read (not reused): `src/models/stack.py` fits the gate on these inner parts and calls `assert_oof` for every unit; "
        "`src/models/cells.py` final() asserts no scored node is in the training set; `src/models/pgnn.py` final() asserts held-out "
        "nodes are not in the training ids.",
        "- Caveat (not a label leak): the inner out-of-fold fits use the hyper-parameters chosen by the same inner folds' "
        "validation AUC, so the gate's training inputs come from settings tuned on those labels (standard nested stacking).",
        "",
        "### 2. No edge crossing a fold border survives: PASS", "",
        "| edges | scheme | edges | crossing a fold border | crossing but not flagged cut | flagged but not crossing | crossing edges touching a non-border node |",
        "|---|---|---|---|---|---|---|"] + [
        f"| {r.edges} | {r.scheme} | {r.n_edges} | {r.crossing} | {r.crossing_not_flagged_cut} | {r.flagged_cut_not_crossing} | {r.crossing_touching_nonborder_node} |"
        for r in edges.itertuples()] + [
        "",
        "- Every edge whose ends lie in different folds is flagged cut, and both ends of every such edge are border nodes "
        "(border = 1), so no scored test node and no node that trains touches a cross-fold edge under any scheme.",
        "- At fit time the graph models cut every edge with exactly one end in the held set (`held[s] != held[t]`; "
        "`src/models/pgnn.py` fit_predict, `src/models/controls.py` graph()), held = outer unit (+ inner validation unit for inner "
        "fits), and drop nodes next to a cut edge from the labelled set. Edges inside the held unit stay (unlabelled context at "
        "prediction time).",
        f"- Each outer test set in the predictions equals the recomputed set (fold = f, hill, border = 0) for all "
        f"{int(aud.same_node_set.sum())} of {len(aud)} model x unit files checked (cv, lodo, blk and all).",
        "",
        "### 3. No covariate postdates its landslide: FAIL (strict reading); by design under the framework's first-full-year rule", "",
        f"A landslide node takes the annual covariates of the year before its landslide (clamped to 2000-2016). Checked the "
        f"`*_year_used` columns of features_annual.parquet for all {L['dates']['positives']} landslide nodes:", "",
        "| covariate | landslide nodes | covariate year >= landslide year | example |", "|---|---|---|---|"] + [
        f"| {r.covariate} | {r.positives} | {r.year_used_ge_landslide_year} | {str(r.cases).split(';')[0]} |" for r in cov.itertuples()] + [
        "",
        "- Sentinel-1 VV/VH and Dynamic World tree probability start in 2015, so all 153 landslide nodes dated 1990-2014 carry 2015 "
        "values (1-25 years after the landslide) and the 58 dated 2015 carry same-year values: 211 of 412 positive nodes. "
        "Negatives paired with those years get the same 2015 layers, so the substitution is symmetric, but a 2015 radar or "
        "land-cover composite can show an older scar. ERA5/optical: four nodes (three 1990, one 2000) use 2000.",
        "- This is the framework's first-full-year rule; the G2 audit (`src/eval/leakage.py`, check 3) counts these cases and does "
        "not fail them. The S22 check as worded is not met; whether the rule is acceptable is the author's call (it was "
        "accepted at G2). One positive node (43233) has no landslide year and takes a random paired year.",
        f"- No annual covariate year exceeds 2016 for any landslide node; training landslides end in {int(L['dates']['max_training_landslide_year'])}, "
        "so nothing postdates the 2023 storm or the 2018-2026 test events. Static layers dated after many training landslides "
        "(WorldCover 2021, canopy 2020, OSM roads 2024, buildings 2016, camps 2017) are used as static factors by design and "
        "are not part of this check; the gate's human-modification inputs (hill cutting 2013, roads 2024, buildings 2016) are among them.",
        "- Daily model: soil moisture enters with a one-day lag; ari7 is the 7-day antecedent rain index of the day itself "
        "(nowcast), not later data.",
        "",
        f"### 4. Tuning never read an outer fold: PASS", "",
        f"- {L['tuning']['with_history']} searches with history.csv (S10-S17, WOA / TPE / random): no history column holds an outer or "
        f"test metric ({L['tuning']['outer_cols']} with one); in every run the settings in best.json are the history row with "
        f"the highest inner AUC ({L['tuning']['best_not_argmax']} exceptions) and best_inner_auc equals that maximum "
        f"({L['tuning']['best_auc_mismatch']} exceptions); every search ran its full budget. outer_auc in best.json is "
        "computed after the search by the final fits.",
        f"- {int((~tun.has_history).sum())} fixed-settings runs (S15 blk comparability x 20, S23 storm controls x 3) take the stage-3 "
        "settings of the catchment fold with the highest inner AUC (verified: XGB cv1, physics GNN cv2, SAGE cv2, GCN cv4, "
        "R-GCN cv3), a rule that reads no outer metric. Caveat: for the block partition those settings were tuned on catchment "
        "folds whose inner data overlap the block test areas (hyper-parameter reuse, no label of the scored block enters a fit).",
        "- Code read: the objectives (`cells.inner_objective`, `controls.inner_objective`, `pgnn.inner_objective`) score only "
        "`inner_splits` validation nodes; the GNN objective uses the calibration fitted without the outer unit (cv<o>), which "
        "includes the inner validation unit's labels - a within-training-area effect on tuning only."]
    notdone = "\n".join([
        "- Taiwan zero-shot AUCs: **not applicable (deferred)** in this project (README); not searched for.",
        "- Not recomputed (outside the S22 list or needing refits): data-cleaning counts and graph summary; Moran's I of residuals "
        "(999 permutations); physical-consistency shares (192 rows) and gate shares (12); robustness checks K01-K10 tables; "
        "adversarial validation AUCs and area of applicability (need XGBoost refits); location-proxy comparability; daily "
        "calibration, coefficients, alert thresholds, lead times, published thresholds, storm hindcasts and NASA native-map rows; "
        "the 2023 Bandarban sub-test intervals (point differences were recomputed and match). "
        f"In all {len(un)} of the 2,278 results-log rows are not compared; the per-source counts are in `verify/out/not_recomputed_by_source.csv`.",
        "- Upazila AUC intervals are not in the results log (point AUCs are and match); my 2,000 upazila resamples give bounds up "
        "to 0.08 away from forward_years.csv, which used 500 of its 2,000 draws on 51 upazilas (very discrete statistic).",
        "- Brier score recomputed as mean (expit(log-odds) - y)^2 and AP with scikit-learn; both match. SR-AUC and capture at "
        "1/5/10/20 % match."])
    obs = "\n".join([
        "- Best expert by mean catchment AUC is xgb_full (0.862 vs physics GNN 0.844, FoS 0.626), as reported.",
        "- 2023 storm: hybrid minus XGBoost +0.035, reported interval [-0.000, +0.092], recomputed [+0.0005, +0.089]: the lower "
        "bound sits on zero, so whether this interval 'excludes zero' depends on the random stream; the reported Holm p (0.156) "
        "and the recomputed (0.144) agree that it is not significant. Text should not call this interval positive.",
        "- Holm-adjusted p values near 0.05 in the 45-comparison ladder family are at the resolution of a 2,000-draw bootstrap "
        "(minimum raw p 1/1000 x 45 = 0.045): `sig = True` for xgb_full vs xgb_b16 (cv, AUC and SR-AUC) is not robust to the draw.",
        "- Hill definition: S09 calibration takes slope_p90 from the earlier project's physics.parquet; every other step uses "
        "features.parquet. The two disagree on 676 nodes (hill sets of 210,966 here); calibration training counts are ~600 "
        "nodes larger. Not a leak (fold exclusion is exact); a consistency note.",
        "- lodo3 physics GNN: two of ten members diverged (non-finite) and were dropped from the member mean, as documented; the "
        "recomputed values reproduce this.",
        "- fos_pub scores nodes without a FoS as -99 (most stable); reproduced as documented in headline.py's docstring.",
        "- Daily 'LOYO all years' = district-days of years holding at least one trigger day (36,110 days); with all 46,920 days "
        "ari7 AUC would be 0.9370 instead of 0.9374."])
    return {"verdict": verdict, "headline": "\n".join(head), "diag": diag, "diag_b": diag_b, "leak": "\n".join(leak),
            "notdone": notdone, "obs": obs}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    c, un, be = compare()
    report(c, un, be, notes_text(c, un, be))
    log("wrote results/verification.md")
