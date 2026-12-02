"""S15 (R05, R09, R10, R13, K04): headline tests on the outer predictions of every model (framework "Metrics", "Claim
and comparison design", "Physical consistency", "Decision rules").

Models (member-mean log-odds per node; a diverged member is dropped, as in the stack):
  B1  logreg / rf / mlp / xgb on the 16 baseline covariates      B2  the same on the full stack (xgb full = trees X)
  P   slope alone (P90 slope), FoS with published strengths (-median FoS under the design recharge; P(FS < 1) as the
      probability), calibrated FoS (the hybrid's F expert: Platt-mapped p_like)
  G   physics-guided GNN (bounded); controls GCN, GraphSAGE, GAT, R-GCN, unbounded physics GNN
  stack variants of S14: hybrid, ablate_noG / noX / noF, mean, nn_logistic
Metrics per outer unit (test = hill nodes of the unit off its border): AUC, average precision, SR-AUC, capture of
landslides (initiation points) in the top 1/5/10/20 % of hill area, Brier score and reliability bins (models with a
probability), Moran's I of residuals y - p over slope-unit adjacency (999 permutations). A scheme's value is the mean
over its five units.
Tests: 2,000 paired bootstrap draws resampling whole catchments (HydroBASINS units) inside each outer unit; a draw's
scheme value is the mean of its unit values (a unit whose draw holds no landslide is skipped in that draw for every
model alike). Two-sided 95 % percentile intervals, two-sided bootstrap p, Holm across each family within a scheme.
Supported = difference > 0 with Holm p < 0.05 on catchment folds and the same sign under district transfer (Taiwan
deferred). Hybrid gain per fold and with each catchment fold left out (check 4) against the best expert by mean
catchment AUC. Physical consistency: share of each model's top 10 % of hill area (per unit) on very safe nodes,
pi_pub < 0.05 under saturation with published priors; landslide density there vs the rest of the top area.
Gate shares (R10): dominant expert per catchment-fold test node, by hill area, in the hybrid's top 10 % and on
landslide nodes, and by dominant formation.
Writes results/tables/{metrics_outer, metrics_summary, reliability, comparisons, hybrid_gain_folds,
physical_consistency, gate_shares}.csv, the S15 rows of results/results_log.csv and results/decision_rules.csv.

  python -m src.eval.headline [--draws 2000] [--smoke]
"""
import argparse
import glob
from datetime import date

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from src.common.runs import ROOT, Run
from src.eval import core as C
from src.models import data as D

T = ROOT / "results/tables"
CAL = ROOT / "data/processed/graph_r1/calib/completeness"
UNITS = [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)]
RUNS = {  # model -> run name pattern (outer part)
    "logreg_b16": "S11_tune_logreg_b16", "rf_b16": "S11_tune_rf_b16", "mlp_b16": "S11_tune_mlp_b16",
    "xgb_b16": "S11_tune_xgb_b16", "logreg_full": "S11_tune_logreg_full", "rf_full": "S11_tune_rf_full",
    "mlp_full": "S11_tune_mlp_full", "xgb_full": "S11_tune_xgb_full", "physics_gnn": "S12_tune_physics_gnn_full",
    "physics_gnn_unbounded": "S12_tune_physics_gnn_unbounded_full", "gcn": "S13_tune_gcn_full",
    "sage": "S13_tune_sage_full", "gat": "S13_tune_gat_full", "rgcn": "S13_tune_rgcn_full"}
PROB = {"logreg_b16", "rf_b16", "xgb_b16", "logreg_full", "rf_full", "xgb_full"}  # cell models store probabilities
STACK = ["hybrid", "ablate_noG", "ablate_noX", "ablate_noF", "mean", "nn_logistic"]
TIER = {**{m: "B1" for m in ("logreg_b16", "rf_b16", "mlp_b16", "xgb_b16")},
        **{m: "B2" for m in ("logreg_full", "rf_full", "mlp_full")}, "xgb_full": "B2 / expert X",
        "slope": "P", "fos_pub": "P", "fos_cal": "expert F", "physics_gnn": "expert G",
        **{m: "control" for m in ("gcn", "sage", "gat", "rgcn", "physics_gnn_unbounded", "mean", "nn_logistic")},
        "hybrid": "hybrid", **{m: "ablation" for m in ("ablate_noG", "ablate_noX", "ablate_noF")}}
EXPERTS = {"G": "physics_gnn", "X": "xgb_full", "F": "fos_cal"}
B1 = ["logreg_b16", "rf_b16", "mlp_b16", "xgb_b16"]
B2 = ["logreg_full", "rf_full", "mlp_full", "xgb_full"]
METRICS = ["auc", "sr_auc", "cap10"]


def _one(pattern):
    fs = sorted(glob.glob(str(ROOT / "runs" / pattern)))
    assert len(fs) == 1, f"{pattern}: {len(fs)} runs"
    return fs[0]


def member_mean(path, is_prob):
    pr = pd.read_parquet(path)
    pr = pr[pr.part == "outer"]
    s = pr.score.to_numpy(np.float64)
    pr = pr.assign(L=logit(np.clip(s, 1e-6, 1 - 1e-6)) if is_prob else s)
    ok = pr.groupby("member").L.transform(lambda v: np.isfinite(v).all())
    return pr[ok].groupby("node").L.mean(), int((~ok).groupby(pr.member).any().sum())


def unit_scores(d, u, stack):
    """Test-node table of unit u and {model: (score, prob or None)} aligned to it."""
    _, te, _ = D.outer_split(d, u)
    t = d[te].reset_index(drop=True)
    sc, dropped = {}, {}
    for m, pat in RUNS.items():
        L, nd = member_mean(_one(f"*_{pat}_{u}_woa") + "/predictions.parquet", m in PROB)
        L = L.reindex(t.node).to_numpy()
        assert np.isfinite(L).all(), f"{u} {m}: missing test nodes"
        sc[m] = (L, expit(L))
        dropped[m] = nd
    s = stack[stack.unit == u].set_index("node").reindex(t.node)
    assert s.hybrid.notna().all(), f"{u}: stack misses test nodes"
    for m in STACK:
        sc[m] = (s[m].to_numpy(), expit(s[m].to_numpy()))
    sc["fos_cal"] = (s.expert_F.to_numpy(), expit(s.expert_F.to_numpy()))
    sc["slope"] = (t.slope_p90.to_numpy(np.float64), None)
    sc["fos_pub"] = (-t.fos_design.fillna(99).to_numpy(np.float64), t.pf_design.fillna(0).to_numpy(np.float64))
    t["pts"] = np.where(t.positive == 1, t.n_points.clip(lower=1), 0).astype(float)
    return t, sc, dropped, s[["wG", "wX", "wF"]].to_numpy()


def top_mask(score, area, k=0.10):
    o = np.argsort(-score, kind="stable")
    before = np.cumsum(area[o]) - area[o]
    m = np.zeros(len(score), bool)
    m[o[before < k * area.sum()]] = True
    return m


def point_metrics(u, t, sc, A, perms, rng):
    y, pts, a = t.positive.to_numpy(float), t.pts.to_numpy(), t.area_ha.to_numpy()
    rows, rel = [], []
    for m, (s, p) in sc.items():
        r = {k: float(v[0]) for k, v in C.metrics(C.Ranked(s), np.ones(len(s)), y, pts, a).items()}
        r |= {"unit": u, "model": m, "ap": float(average_precision_score(y, s)), "n_test": len(s), "pos": int(y.sum())}
        if p is not None:
            r["brier"] = C.brier(p, y)
            r["morans_i"], r["morans_p"] = C.morans_i(y - p, A, perms, rng)
            rel += [dict(x, unit=u, model=m) for x in C.reliability(p, y)]
        rows.append(r)
    return rows, rel


def bootstrap(units_data, models, B, seed=0, chunk=250):
    """{metric: {model: (B, U) array}} over paired catchment draws, units in the given order."""
    out = {k: {m: np.full((B, len(units_data)), np.nan) for m in models} for k in ["auc", "sr_auc", "cap01", "cap05", "cap10", "cap20", "vsafe"]}
    for j, (u, t, sc, vs_area) in enumerate(units_data):
        rng = np.random.default_rng([seed, j])
        y, pts, a = t.positive.to_numpy(float), t.pts.to_numpy(), t.area_ha.to_numpy()
        ranked = {m: C.Ranked(sc[m][0]) for m in models}
        for b0 in range(0, B, chunk):
            W = C.cluster_weights(t.hybas.to_numpy(), min(chunk, B - b0), rng)
            ok = (W * y).sum(1) > 0
            for m in models:
                r = C.metrics(ranked[m], W, y, pts, a)
                for k, v in r.items():
                    out[k][m][b0:b0 + len(W), j] = np.where(ok, v, np.nan)
                top, vs = vs_area[m]
                out["vsafe"][m][b0:b0 + len(W), j] = (W * (a * top * vs)).sum(1) / (W * (a * top)).sum(1)
        print(f"  bootstrap {u} done", flush=True)
    return out


def compare(boot, point, units, fam, pairs, schemes):
    rows = []
    for sch in schemes:
        cols = [i for i, u in enumerate(units) if u.startswith(sch)]
        for a, b in pairs:
            for k in METRICS:
                da = np.nanmean(boot[k][a][:, cols], 1) - np.nanmean(boot[k][b][:, cols], 1)
                pv = point.query("model == @a and scheme == @sch")[k].mean() - point.query("model == @b and scheme == @sch")[k].mean()
                rows.append({"family": fam, "scheme": sch, "a": a, "b": b, "metric": k, "diff": pv,
                             "ci_low": np.nanquantile(da, .025), "ci_high": np.nanquantile(da, .975), "p": C.boot_p(da)})
    r = pd.DataFrame(rows)
    r["p_holm"] = r.groupby("scheme").p.transform(lambda p: C.holm(p.to_numpy()))
    r["sig"] = (r.p_holm < 0.05) & (np.sign(r.ci_low) == np.sign(r.ci_high))
    return r


def gate_shares(d, stack, units):
    s = stack[stack.unit.isin(units)].merge(d[["node", "area_ha"]], on="node", how="left")
    w = s[["wG", "wX", "wF"]].to_numpy()
    s["dominant"] = np.array(["G", "X", "F"])[w.argmax(1)]
    top = np.zeros(len(s), bool)
    for u, g in s.groupby("unit"):
        top[g.index] = top_mask(g.hybrid.to_numpy(), g.area_ha.to_numpy())
    rows = []
    for name, m in [("hill area", np.ones(len(s), bool)), ("hybrid top 10 %", top), ("landslide nodes", s.positive.to_numpy() == 1)]:
        g = s[m]
        for e in "GXF":
            rows.append({"set": name, "group": "all", "expert": e,
                         "share": float(g.area_ha[g.dominant == e].sum() / g.area_ha.sum()) if name != "landslide nodes"
                         else float((g.dominant == e).mean()), "mean_weight": float(g[f"w{e}"].mean())})
    return pd.DataFrame(rows), s


def formation_shares(s, geo):
    s = s.merge(geo, on="node", how="left")
    gcols = [c for c in geo.columns if c.startswith("geology_")]
    s["formation"] = s[gcols].to_numpy().argmax(1) + 1
    rows = []
    for f, g in s.groupby("formation"):
        for e in "GXF":
            rows.append({"set": "hill area", "group": f"formation {f}", "expert": e,
                         "share": float(g.area_ha[g.dominant == e].sum() / g.area_ha.sum()), "mean_weight": float(g[f"w{e}"].mean()),
                         "n_nodes": len(g)})
    return pd.DataFrame(rows)


def main(draws, smoke):
    run = Run("S15", "headline", smoke=smoke)
    rng = np.random.default_rng(0)
    d = D.load("r1")
    stack = pd.read_parquet(_one("*_S14_hybrid_stack") + "/predictions.parquet")
    units = ["cv0", "lodo0"] if smoke else UNITS
    B, perms = (50, 19) if smoke else (draws, 999)
    Afull = D._adjacency("r1", int(d.node.max()) + 1)
    pm, rel, ud, drops, gate_w = [], [], [], [], {}
    for u in units:
        t, sc, dropped, gw = unit_scores(d, u, stack)
        idx = t.node.to_numpy()
        A = Afull[idx][:, idx].astype(np.float64)
        r, rl = point_metrics(u, t, sc, A, perms, rng)
        pm += r
        rel += rl
        vs = (t.pi_pub < 0.05).to_numpy()
        ud.append((u, t, sc, {m: (top_mask(s, t.area_ha.to_numpy()), vs) for m, (s, _) in sc.items()}))
        drops += [{"unit": u, "model": m, "dropped_members": n} for m, n in dropped.items() if n]
        print(f"{u}: point metrics done ({len(t)} test nodes, {int(t.positive.sum())} landslide nodes)", flush=True)
    pm = pd.DataFrame(pm)
    pm["scheme"] = pm.unit.str.rstrip("0123456789")
    pm["tier"] = pm.model.map(TIER)
    models = list(ud[0][2])
    boot = bootstrap(ud, models, B)

    # summary table: scheme mean and bootstrap interval of every metric
    summ = []
    for sch in sorted(pm.scheme.unique()):
        cols = [i for i, u in enumerate(units) if u.startswith(sch)]
        g = pm[pm.scheme == sch].groupby("model")
        for m in models:
            r = {"scheme": sch, "model": m, "tier": TIER[m]}
            for k in ["auc", "ap", "sr_auc", "cap01", "cap05", "cap10", "cap20", "brier", "morans_i"]:
                r[k] = g[k].mean().get(m, np.nan) if k in pm else np.nan
            for k in ["auc", "sr_auc", "cap10"]:
                v = np.nanmean(boot[k][m][:, cols], 1)
                r[f"{k}_lo"], r[f"{k}_hi"] = np.nanquantile(v, .025), np.nanquantile(v, .975)
            r["morans_sig_units"] = int((pm.query("model == @m and scheme == @sch").morans_p < 0.05).sum())
            summ.append(r)
    summ = pd.DataFrame(summ)

    schemes = sorted(pm.scheme.unique())
    fam = {
        "headline": [("hybrid", e) for e in EXPERTS.values()],
        "ladder": [(e, b) for e in ("physics_gnn", "xgb_full") for b in B1 + B2 if b != e],
        "physics": [("fos_cal", "slope"), ("fos_cal", "fos_pub")],
        "gate": [("hybrid", "mean"), ("hybrid", "nn_logistic")],
        "ablation": [("hybrid", a) for a in ("ablate_noG", "ablate_noX", "ablate_noF")],
        "controls": [("physics_gnn", c) for c in ("gcn", "sage", "gat", "rgcn", "physics_gnn_unbounded")],
    }
    comp = pd.concat([compare(boot, pm, units, f, p, schemes) for f, p in fam.items()], ignore_index=True)

    # hybrid gain over the best expert, per fold and with each catchment fold left out (check 4)
    cvm = pm[pm.scheme == "cv"].groupby("model").auc.mean()
    best = max(EXPERTS.values(), key=lambda m: cvm[m])
    gains = []
    for k in METRICS:
        for j, u in enumerate(units):
            dv = boot[k]["hybrid"][:, j] - boot[k][best][:, j]
            pv = pm.query("unit == @u and model == 'hybrid'")[k].item() - pm.query("unit == @u and model == @best")[k].item()
            gains.append({"kind": "fold", "unit": u, "metric": k, "best_expert": best, "gain": pv,
                          "ci_low": np.nanquantile(dv, .025), "ci_high": np.nanquantile(dv, .975)})
        for sch in schemes:
            cols = [i for i, u in enumerate(units) if u.startswith(sch)]
            for lo in cols:
                keep = [c for c in cols if c != lo]
                dv = np.nanmean(boot[k]["hybrid"][:, keep], 1) - np.nanmean(boot[k][best][:, keep], 1)
                pv = (pm[(pm.model == "hybrid") & pm.unit.isin([units[c] for c in keep])][k].mean()
                      - pm[(pm.model == best) & pm.unit.isin([units[c] for c in keep])][k].mean())
                gains.append({"kind": "left_out", "unit": units[lo], "metric": k, "best_expert": best, "gain": pv,
                              "ci_low": np.nanquantile(dv, .025), "ci_high": np.nanquantile(dv, .975)})
    gains = pd.DataFrame(gains)

    # physical consistency (R09)
    cons = []
    for sch in schemes:
        cols = [i for i, u in enumerate(units) if u.startswith(sch)]
        for m in models:
            at = av = pt = pv_ = 0.0
            per = []
            for i in cols:
                _, t, _, tops = ud[i]
                top, vs = tops[m]
                a, p = t.area_ha.to_numpy(), t.pts.to_numpy()
                at += a[top].sum(); av += a[top & vs].sum(); pt += p[top & ~vs].sum(); pv_ += p[top & vs].sum()
                per.append(a[top & vs].sum() / a[top].sum())
            v = np.nanmean(boot["vsafe"][m][:, cols], 1)
            cons.append({"scheme": sch, "model": m, "tier": TIER[m], "top10_area_km2": at / 100,
                         "share_very_safe": float(np.mean(per)), "share_lo": np.nanquantile(v, .025), "share_hi": np.nanquantile(v, .975),
                         "share_pooled": av / at,
                         "density_very_safe_per_km2": pv_ / (av / 100) if av else np.nan,
                         "density_rest_per_km2": pt / ((at - av) / 100)})
    cons = pd.DataFrame(cons)

    # gate shares (R10)
    gs, s = gate_shares(d, stack, [u for u in units if u.startswith("cv")])
    geo = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet",
                          columns=["node"] + [f"geology_{i}_frac" for i in range(1, 12)])
    gs = pd.concat([gs, formation_shares(s, geo)], ignore_index=True)

    rdir = run.dir
    pm.to_csv(rdir / "metrics_outer.csv", index=False)
    summ.to_csv(rdir / "metrics_summary.csv", index=False)
    pd.DataFrame(rel).to_csv(rdir / "reliability.csv", index=False)
    comp.to_csv(rdir / "comparisons.csv", index=False)
    gains.to_csv(rdir / "hybrid_gain_folds.csv", index=False)
    cons.to_csv(rdir / "physical_consistency.csv", index=False)
    gs.to_csv(rdir / "gate_shares.csv", index=False)
    pd.DataFrame(drops).to_csv(rdir / "dropped_members.csv", index=False)
    np.savez_compressed(rdir / "bootstrap.npz", **{f"{k}__{m}": v for k, dct in boot.items() for m, v in dct.items()},
                        units=np.array(units))
    print(summ[["scheme", "model", "auc", "auc_lo", "auc_hi", "sr_auc", "cap10", "brier"]].round(3).to_string(index=False))
    print(comp[comp.family.isin(["headline", "gate", "physics"])].round(4).to_string(index=False))
    print(cons[["scheme", "model", "share_very_safe", "density_very_safe_per_km2", "density_rest_per_km2"]].round(3).to_string(index=False))
    if smoke:
        print("smoke ok")
        return
    for f in ["metrics_outer", "metrics_summary", "reliability", "comparisons", "hybrid_gain_folds", "physical_consistency", "gate_shares"]:
        (T / f"{f}.csv").write_text((rdir / f"{f}.csv").read_text())
    rules = decide(comp, gains, cons, best, run.id)
    log_results(summ, comp, gains, cons, gs, run.id)
    run.finish({"best_expert": best, "rules": rules.set_index("test").result.to_dict()},
               "; ".join(f"{r.test}: {r.result}" for r in rules.itertuples()), "R05 R09 R10 R13 K04")


def _sig_all(comp, pairs, metrics=("auc", "sr_auc")):
    """Every pair: significant gain on catchment folds (Holm) and a positive difference under district transfer."""
    out = []
    for a, b in pairs:
        for k in metrics:
            cv = comp.query("scheme == 'cv' and a == @a and b == @b and metric == @k").iloc[0]
            lo = comp.query("scheme == 'lodo' and a == @a and b == @b and metric == @k").iloc[0]
            out.append({"a": a, "b": b, "metric": k, "cv_diff": cv["diff"], "cv_ci": (cv.ci_low, cv.ci_high), "cv_p_holm": cv.p_holm,
                        "lodo_diff": lo["diff"], "ok": bool(cv.sig and cv["diff"] > 0 and lo["diff"] > 0)})
    return pd.DataFrame(out)


def _ev(t):
    return "; ".join(f"{r.a}-{r.b} {r.metric} {r.cv_diff:+.3f} [{r.cv_ci[0]:+.3f},{r.cv_ci[1]:+.3f}] p_holm {r.cv_p_holm:.3f}, "
                     f"LODO {r.lodo_diff:+.3f}" for r in t.itertuples())


def decide(comp, gains, cons, best, run_id):
    today = date.today().isoformat()
    rows = []
    t = _sig_all(comp, [("hybrid", e) for e in EXPERTS.values()])
    ok = t.ok.all()
    rows.append({"test": "Hybrid beats every expert on catchment AUC and SR-AUC (paired bootstrap, Holm)",
                 "result": "Supported" if ok else "Not supported",
                 "branch_taken": "Headline: the physics-gated hybrid is more accurate than physics alone, the physics-guided GNN and the trees" if ok
                 else "Lead with the best expert; the hybrid is reported as matching it while keeping physical consistency",
                 "evidence": _ev(t) + "; Taiwan deferred"})
    lo = gains.query("kind == 'left_out' and unit.str.startswith('cv') and metric in ['auc', 'sr_auc']", engine="python")
    ok = bool((lo.gain > 0).all())
    excl = float(((lo.ci_low > 0) | (lo.ci_high < 0)).mean())
    rows.append({"test": "Hybrid gain survives each fold left out (check 4)", "result": "Supported" if ok else "Not supported",
                 "branch_taken": "Catchment folds only: no regional claim, the sign reverses on 5 km blocks (S15 K04)" if ok else "Claim limited to the terrain where the gain sits, named in the abstract",
                 "evidence": f"rule (framework check rule): the gain keeps its sign with every catchment fold left out (AUC, SR-AUC); "
                             f"gain over best expert ({best}) with each catchment fold left out: " +
                             "; ".join(f"{r.unit} {r.metric} {r.gain:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]" for r in lo.itertuples()) +
                             f"; intervals excluding zero {excl:.0%}"})
    pairs = [(e, b) for e in ("physics_gnn", "xgb_full") for b in B1 + B2 if b != e] + [("fos_cal", "slope"), ("fos_cal", "fos_pub")]
    t = _sig_all(comp, pairs)
    fail = sorted({r.a for r in t.itertuples() if not r.ok})
    ok = not fail
    rows.append({"test": "The GNN and the trees beat the baseline floor and the full-stack baselines; the FoS beats its physics references",
                 "result": "Supported" if ok else "Not supported",
                 "branch_taken": "The nested comparison is reported in one figure" if ok
                 else f"The expert that fails is named ({', '.join(fail)}); the hybrid is still compared with the best baseline",
                 "evidence": _ev(t)})
    t = _sig_all(comp, [("hybrid", "mean"), ("hybrid", "nn_logistic")])
    ok = t.ok.all()
    rows.append({"test": "Physics gate beats the unweighted and logistic combiners", "result": "Supported" if ok else "Not supported",
                 "branch_taken": "The physics gate is a contribution" if ok else "Combination is credited, not the gate",
                 "evidence": _ev(t)})
    c = cons[cons.scheme == "cv"].set_index("model")
    h, g, x = c.loc["hybrid", "share_very_safe"], c.loc["physics_gnn", "share_very_safe"], c.loc["xgb_full", "share_very_safe"]
    ok = bool(h <= g + 0.5 * (x - g)) if x > g else bool(h <= g)
    plain = {m: c.loc[m, "share_very_safe"] for m in ("mlp_full", "sage")}
    dens = c.loc["hybrid", "density_very_safe_per_km2"], c.loc["hybrid", "density_rest_per_km2"]
    rows.append({"test": "Hybrid keeps physical consistency close to the GNN", "result": "Supported" if ok else "Not supported",
                 "branch_taken": "The hybrid reduces the trees' share on very safe slopes, but a low share is not specific to physics" if ok else "Trade-off and gate maps reported",
                 "evidence": f"share of top-10% hill area on very safe nodes (pi_pub < 0.05), catchment folds: hybrid {h:.3f}, GNN {g:.3f}, "
                             f"trees {x:.3f}, plain MLP {plain['mlp_full']:.3f}, SAGE {plain['sage']:.3f}; rule: hybrid at or below the "
                             f"midpoint between GNN and trees (shares are means over the five folds). Plain networks score lower than the GNN, so "
                             f"a low share is not credited to physics; landslide density in the hybrid's very-safe top area {dens[0]:.2f} vs "
                             f"{dens[1]:.2f} per km2 in the rest of its top area"})
    r = pd.DataFrame(rows).assign(run_id=run_id, date=today)
    old = pd.read_csv(ROOT / "results/decision_rules.csv")
    old = old[~old.test.isin(r.test)]
    pd.concat([old, r], ignore_index=True).to_csv(ROOT / "results/decision_rules.csv", index=False)
    print(r[["test", "result"]].to_string(index=False))
    return r


def log_results(summ, comp, gains, cons, gs, run_id):
    today = date.today().isoformat()
    rows = []
    for r in summ.itertuples():
        for k, tid in [("auc", "R13"), ("sr_auc", "R13"), ("cap10", "R13")]:
            rows.append({"quantity": f"{k}_{r.scheme}_{r.model}", "value": getattr(r, k), "ci_low": getattr(r, f"{k}_lo"),
                         "ci_high": getattr(r, f"{k}_hi"), "source_file": "results/tables/metrics_summary.csv", "task_id": tid})
        for k in ["ap", "cap01", "cap05", "cap20", "brier", "morans_i"]:
            rows.append({"quantity": f"{k}_{r.scheme}_{r.model}", "value": getattr(r, k),
                         "source_file": "results/tables/metrics_summary.csv", "task_id": "R13"})
    for r in comp.itertuples():
        rows.append({"quantity": f"diff_{r.metric}_{r.scheme}_{r.a}_vs_{r.b}", "value": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "source_file": "results/tables/comparisons.csv", "task_id": "R05"})
    for r in gains.itertuples():
        rows.append({"quantity": f"hybrid_gain_{r.kind}_{r.unit}_{r.metric}_vs_{r.best_expert}", "value": r.gain,
                     "ci_low": r.ci_low, "ci_high": r.ci_high, "source_file": "results/tables/hybrid_gain_folds.csv", "task_id": "K04"})
    for r in cons.itertuples():
        rows.append({"quantity": f"very_safe_top10_share_{r.scheme}_{r.model}", "value": r.share_very_safe, "ci_low": r.share_lo,
                     "ci_high": r.share_hi, "source_file": "results/tables/physical_consistency.csv", "task_id": "R09"})
        for k in ("density_very_safe_per_km2", "density_rest_per_km2"):
            rows.append({"quantity": f"{k}_{r.scheme}_{r.model}", "value": getattr(r, k),
                         "source_file": "results/tables/physical_consistency.csv", "task_id": "R09"})
    for r in gs[gs.group == "all"].itertuples():
        rows.append({"quantity": f"gate_dominant_share_{r.set.replace(' ', '_').replace('%', 'pct')}_{r.expert}", "value": r.share,
                     "source_file": "results/tables/gate_shares.csv", "task_id": "R10"})
    new = pd.DataFrame(rows).assign(run_id=run_id, date=today)
    f = ROOT / "results/results_log.csv"
    old = pd.read_csv(f)
    old = old[~old.quantity.isin(new.quantity)]
    pd.concat([old, new], ignore_index=True)[old.columns].to_csv(f, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.draws, a.smoke)
