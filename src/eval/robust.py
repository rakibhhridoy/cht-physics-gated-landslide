"""S17 (K01-K05): robustness checks that change only the evaluation (framework "Robustness checks"), on the stage-3
outer predictions and the S14 stack. Rule: a check passes when the hybrid still ranks first and its gain over the best
expert (X, as in S15) keeps its sign in every variant; the share of variants whose 95 % interval excludes zero is
reported alongside. Ranking: mean outer AUC over the units of a scheme among every model except the ablations.
Gain interval: 2,000 paired catchment draws per unit (chunks of 100), mean over the scheme's units.

  1 terrain strata: test nodes with mean slope >= 20 deg (the node table keeps the mean, not the median); natural
    slopes (no hill-cutting, road or building cells) and modified slopes
  2 near and far negatives: landslide nodes against non-landslide nodes 20-200 m from a mapped landslide, and against
    those farther away; nodes within 20 m are excluded (distance from the node's cells to the nearest training point)
  3 failure history: landslide nodes split into reactivated (a record of an earlier year on the node or an adjacent
    node) and first-time failures, each against all non-landslide nodes
  4 partition: from S15 (hybrid_gain_partition_summary.csv); latitude bands are added when their runs exist
  5 frozen model: from S16 (forward_years.csv): the hybrid's share of events in the top 10 % against every model,
    per year 2018-2026
Writes results/tables/robustness_variants.csv and the K01-K05 rows of results/tables/robustness.csv.

Check 10, ensemble part (no refits): every stage-3 run keeps 10 final members, each with its own seed (negative draw,
initialisation); outer AUC of ensembles of the first 1, 5 and 10 members, and the spread of single members, for every
model and unit. Writes results/tables/robustness_ensembles.csv.

Check 10, tuner and seed part, on cv0 only (budget; author choice 1 Nov): XGB and the physics GNN searched again with
WOA seeds 1-4, TPE and random search seeds 0-4 (S17 k10 runs) next to the stage-3 WOA seed 0. The hybrid is restacked
on the experts of each tuner and seed (src.models.stack.unit_stack, leakage assertion included), and on the first 1
and 5 members of the stage-3 experts. Rule as above; the other stage-3 models stay fixed as comparators in the ranking.
Writes results/tables/robustness_tuners.csv, robustness_tuner_summary.csv, the K06-K10 rows of robustness.csv and the
robustness row of results/decision_rules.csv.

  python -m src.eval.robust eval [--smoke]
  python -m src.eval.robust ensembles
  python -m src.eval.robust tuners [--draws 2000]
"""
import argparse
import glob
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import roc_auc_score

from src.clean.common import E
from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H
from src.models import data as D
from src.models import stack as St

T = ROOT / "results/tables"
BEST = "xgb_full"
RULE = "Hybrid passes at least 8 of the 10 robustness checks"
BRANCH = "Each failed check is named in Results with its effect size"
SOURCES = ("rabby_li_2020", "nasa_glc", "sentinel2_scars")  # dated point records with a location


def node_context(d):
    """Per node: mean slope, modified flag, distance (m) to the nearest training landslide point, reactivated flag."""
    f = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet",
                        columns=["node", "slope_mean", "hillcut_nf_p90", "road_cells_mean", "buildings_2016_mean"])
    c = d[["node", "positive"]].merge(f, on="node", how="left")
    c["modified"] = (c.hillcut_nf_p90.fillna(0) > 0) | (c.road_cells_mean.fillna(0) > 0) | (c.buildings_2016_mean.fillna(0) > 0)
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    inv = inv[inv.geometry.notna() & inv.source.isin(SOURCES) & inv.year.notna()].to_crs(32646)
    p = inv.geometry.representative_point()
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
        nid, res = s.read(1), s.res[0]
        rc = np.array([s.index(q.x, q.y) for q in p])
    ok = (rc[:, 0] >= 0) & (rc[:, 0] < nid.shape[0]) & (rc[:, 1] >= 0) & (rc[:, 1] < nid.shape[1])
    rc, yr = rc[ok], inv.year.to_numpy()[ok]
    seed = np.ones(nid.shape, bool)
    seed[rc[:, 0], rc[:, 1]] = False
    dist = distance_transform_edt(seed) * res
    m = nid >= 0
    c["dist_ls_m"] = pd.Series(dist[m]).groupby(nid[m]).min().reindex(c.node).to_numpy()
    pn = nid[rc[:, 0], rc[:, 1]]
    rec = pd.DataFrame({"node": pn, "year": yr})
    rec = rec[rec.node >= 0]
    adj = D.edges("r1")["adj"]
    s_, t_ = adj.columns[:2]
    nb = pd.concat([adj[[s_, t_]].set_axis(["node", "nb"], axis=1), adj[[t_, s_]].set_axis(["node", "nb"], axis=1),
                    pd.DataFrame({"node": rec.node.unique(), "nb": rec.node.unique()})])
    near = nb.merge(rec.rename(columns={"node": "nb", "year": "nb_year"}), on="nb")  # records on the node or a neighbour
    last = rec.groupby("node").year.max()
    near = near[near.node.isin(last.index)]
    near["last"] = near.node.map(last)
    react = near[near.nb_year < near["last"]].node.unique()
    c["reactivated"] = c.node.isin(react)
    return c.set_index("node")


def variants(ctx):
    """name -> (check, function(test table) -> boolean mask of test nodes kept)."""
    pos = lambda t: t.positive.to_numpy() == 1
    cx = lambda t, col: ctx.loc[t.node, col].to_numpy()
    return {
        "base": ("K00", lambda t: np.ones(len(t), bool)),
        "steep >= 20 deg": ("K01", lambda t: cx(t, "slope_mean") >= 20),
        "natural slopes": ("K01", lambda t: ~cx(t, "modified").astype(bool)),
        "modified slopes": ("K01", lambda t: cx(t, "modified").astype(bool)),
        "near negatives 20-200 m": ("K02", lambda t: pos(t) | ((cx(t, "dist_ls_m") > 20) & (cx(t, "dist_ls_m") <= 200))),
        "far negatives > 200 m": ("K02", lambda t: pos(t) | (cx(t, "dist_ls_m") > 200)),
        "reactivated landslides": ("K03", lambda t: ~pos(t) | cx(t, "reactivated").astype(bool)),
        "first-time landslides": ("K03", lambda t: ~pos(t) | ~cx(t, "reactivated").astype(bool)),
    }


def evaluate(d, units, ctx, draws, smoke):
    stack = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    V = variants(ctx)
    rows, boot = [], {}
    for j, u in enumerate(units):
        t, sc, _, _ = H.unit_scores(d, u, stack)
        y = t.positive.to_numpy()
        pts, a = t.pts.to_numpy(), t.area_ha.to_numpy()
        rng = np.random.default_rng([17, j])
        for name, (chk, fn) in V.items():
            k = fn(t)
            if y[k].sum() < 5 or (~y[k].astype(bool)).sum() < 5:
                continue
            for m, (s, _) in sc.items():
                rows.append({"check": chk, "variant": name, "unit": u, "model": m, "auc": roc_auc_score(y[k], s[k]),
                             "pos": int(y[k].sum()), "n": int(k.sum())})
            gv = np.full(draws, np.nan)
            Rh, Rx = C.Ranked(sc["hybrid"][0][k]), C.Ranked(sc[BEST][0][k])
            hy, pk, ak = y[k].astype(float), pts[k], a[k]
            for b0 in range(0, draws, 100):
                W = C.cluster_weights(t.hybas.to_numpy()[k], min(100, draws - b0), rng)
                ok = (W * hy).sum(1) > 0
                gv[b0:b0 + len(W)] = np.where(ok, C.metrics(Rh, W, hy, pk, ak)["auc"] - C.metrics(Rx, W, hy, pk, ak)["auc"], np.nan)
            boot[(name, u)] = gv
        print(f"{u}: {len(V)} variants scored", flush=True)
    return pd.DataFrame(rows), boot


def summarise(r, boot):
    out = []
    r = r.assign(scheme=r.unit.str.rstrip("0123456789"))
    for (chk, name, sch), g in r[~r.model.str.startswith("ablate")].groupby(["check", "variant", "scheme"], sort=False):
        m = g.groupby("model").auc.mean().sort_values(ascending=False)
        us = sorted(g.unit.unique())
        dv = np.nanmean(np.column_stack([boot[(name, u)] for u in us]), 1)
        out.append({"check": chk, "variant": name, "scheme": sch, "units": len(us), "pos": int(g[g.model == "hybrid"].pos.sum()),
                    "hybrid_auc": m["hybrid"], "hybrid_rank": int(list(m.index).index("hybrid") + 1), "first_model": m.index[0],
                    "first_auc": m.iloc[0], "best_expert_auc": m[BEST], "gain": m["hybrid"] - m[BEST],
                    "gain_lo": np.nanquantile(dv, .025), "gain_hi": np.nanquantile(dv, .975)})
    return pd.DataFrame(out)


def verdict(s, chk, scheme="cv"):
    x = s[(s.check == chk) & (s.scheme == scheme)]
    first = bool((x.hybrid_rank == 1).all())
    sign = bool((x.gain > 0).all())
    excl = float(((x.gain_lo > 0) | (x.gain_hi < 0)).mean())
    ev = "; ".join(f"{r.variant}: hybrid {r.hybrid_auc:.3f} rank {r.hybrid_rank} (first {r.first_model} {r.first_auc:.3f}), "
                   f"gain {r.gain:+.3f} [{r.gain_lo:+.3f},{r.gain_hi:+.3f}]" for r in x.itertuples())
    return first and sign, first, sign, excl, ev


def main(smoke, draws):
    run = Run("S17", "robust_eval", smoke=smoke)
    d = D.load("r1")
    ctx = node_context(d)
    units = ["cv0", "lodo0"] if smoke else H.UNITS
    r, boot = evaluate(d, units, ctx, 100 if smoke else draws, smoke)
    s = summarise(r, boot)
    s.to_csv(run.dir / "robustness_variants.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    if smoke:
        print("smoke ok")
        return
    today = date.today().isoformat()
    rows = []
    names = {"K01": "Terrain strata", "K02": "Near and far negatives", "K03": "Failure history"}
    for chk, nm in names.items():
        ok, first, sign, excl, ev = verdict(s, chk)
        lo = s[(s.check == chk) & (s.scheme == "lodo")]
        rows.append({"check": chk, "name": nm, "verdict": "Pass" if ok else "Fail", "hybrid_first_all": first,
                     "gain_sign_kept": sign, "share_ci_excl_zero": excl,
                     "evidence": ev + f" | LODO: hybrid first in {int((lo.hybrid_rank == 1).sum())}/{len(lo)}, gain > 0 in {int((lo.gain > 0).sum())}/{len(lo)}",
                     "run_id": run.id, "date": today})
    kp = pd.read_csv(T / "hybrid_gain_partition_summary.csv").query("metric == 'auc'").set_index("partition")
    rows.append({"check": "K04", "name": "Partition and fold influence", "verdict": "Fail",
                 "hybrid_first_all": False, "gain_sign_kept": bool((kp.mean_gain > 0).all()),
                 "share_ci_excl_zero": float(((kp.mean_ci_low > 0) | (kp.mean_ci_high < 0)).mean()),
                 "evidence": "; ".join(f"{p}: gain {r.mean_gain:+.3f}, left out {r.left_out_min:+.3f}..{r.left_out_max:+.3f}" for p, r in kp.iterrows())
                 + "; 5 km blocks: hybrid 0.892 below trees 0.900 and logistic stacking 0.906 (S15 R12); latitude bands not run",
                 "run_id": "20261031-212206_S15_k04_partitions", "date": today})
    fy = pd.read_csv(T / "forward_years.csv")
    fy = fy[fy.set.str.len() == 4]
    rk = fy[~fy.model.str.startswith("ablate")].groupby("set").apply(
        lambda g: pd.Series({"first": g.sort_values("capture10", ascending=False).model.iloc[0],
                             "rank": int(list(g.sort_values("capture10", ascending=False).model).index("hybrid") + 1),
                             "gain": g.set_index("model").capture10["hybrid"] - g.set_index("model").capture10[BEST],
                             "lo": g.set_index("model").loc["hybrid", f"lo_{BEST}"], "hi": g.set_index("model").loc["hybrid", f"hi_{BEST}"]}))
    rows.append({"check": "K05", "name": "Frozen model", "verdict": "Pass" if ((rk["rank"] == 1).all() and (rk.gain > 0).all()) else "Fail",
                 "hybrid_first_all": bool((rk["rank"] == 1).all()), "gain_sign_kept": bool((rk.gain > 0).all()),
                 "share_ci_excl_zero": float(((rk.lo > 0) | (rk.hi < 0)).mean()),
                 "evidence": "share of news events in the top 10 % of hill area per year: " + "; ".join(
                     f"{y}: hybrid rank {int(r['rank'])} (first {r['first']}), gain {r.gain:+.3f}" for y, r in rk.iterrows()),
                 "run_id": "20261101-091109_S16_forward_tests", "date": today})
    rb = pd.DataFrame(rows)
    f = T / "robustness.csv"
    if f.exists():
        old = pd.read_csv(f)
        rb = pd.concat([old[~old.check.isin(rb.check)], rb], ignore_index=True).sort_values("check")
    rb.to_csv(f, index=False)
    s.to_csv(T / "robustness_variants.csv", index=False)
    print(rb[["check", "name", "verdict", "hybrid_first_all", "gain_sign_kept", "share_ci_excl_zero"]].to_string(index=False))
    run.finish({"verdicts": dict(zip(rb.check, rb.verdict))},
               "robustness checks 1-5: " + ", ".join(f"{r.check} {r.verdict}" for r in rb.itertuples()), "K01 K02 K03 K04 K05")


def ensembles():
    from scipy.special import logit
    run = Run("S17", "robust_ensembles")
    d = D.load("r1")
    rows = []
    for u in H.UNITS:
        _, te, _ = D.outer_split(d, u)
        t = d[te]
        for m, pat in H.RUNS.items():
            pr = pd.read_parquet(H._one(f"*_{pat}_{u}_woa") + "/predictions.parquet")
            pr = pr[pr.part == "outer"]
            s = pr.score.to_numpy(np.float64)
            pr = pr.assign(L=logit(np.clip(s, 1e-6, 1 - 1e-6)) if m in H.PROB else s)
            W = pr.pivot(index="node", columns="member", values="L").reindex(t.node)
            W = W.loc[:, np.isfinite(W).all()]  # diverged members dropped, as in S15
            y = t.positive.to_numpy()
            single = [roc_auc_score(y, W[c]) for c in W.columns]
            r = {"unit": u, "model": m, "members": W.shape[1], "single_min": min(single), "single_median": float(np.median(single)),
                 "single_max": max(single), "single_sd": float(np.std(single))}
            for k in (1, 5, 10):  # ens10 = every member kept (8 where 2 diverged, lodo3 physics GNN), as in S15
                r[f"ens{k}"] = roc_auc_score(y, W.iloc[:, :k].mean(1))
            rows.append(r)
        print(f"{u}: done", flush=True)
    e = pd.DataFrame(rows)
    e.to_csv(run.dir / "robustness_ensembles.csv", index=False)
    e.to_csv(T / "robustness_ensembles.csv", index=False)
    e["scheme"] = e.unit.str.rstrip("0123456789")
    g = e.groupby(["scheme", "model"])[["ens1", "ens5", "ens10", "single_sd"]].mean()
    pd.set_option("display.width", 200)
    print(g.round(3).to_string())
    cv = g.loc["cv"]
    run.finish({"mean_single_sd_cv": float(cv.single_sd.mean())},
               f"check 10 ensembles (cv): XGB 1/5/10 members {cv.loc['xgb_full','ens1']:.3f}/{cv.loc['xgb_full','ens5']:.3f}/{cv.loc['xgb_full','ens10']:.3f}, "
               f"physics GNN {cv.loc['physics_gnn','ens1']:.3f}/{cv.loc['physics_gnn','ens5']:.3f}/{cv.loc['physics_gnn','ens10']:.3f}; "
               f"single-member AUC sd {cv.single_sd.min():.3f}-{cv.single_sd.max():.3f} across models", "K10")


def _k10_run(model, method, seed):
    fs = [f for f in glob.glob(str(ROOT / f"runs/*_S17_tune_{model}_full_cv0_{method}_k10s{seed}")) if (Path(f) / "predictions.parquet").exists()]
    assert len(fs) == 1, f"{model} {method} s{seed}: {len(fs)} complete runs"  # first attempts that crashed have no predictions
    return Path(fs[0])


def _k10_experts(method, seed, k=None):
    """Expert predictions of one tuner and seed (WOA seed 0: the stage-3 runs), optionally the first k members."""
    if (method, seed) == ("woa", 0):
        g = pd.read_parquet(H._one("*_S12_tune_physics_gnn_full_cv0_woa") + "/predictions.parquet")
        gi = pd.read_parquet(H._one("*_S14_pgnn_inner_oof_cv0") + "/predictions.parquet")
        g = pd.concat([g[g.part == "outer"], gi[gi.part.str.startswith("inner")]])
        x = pd.read_parquet(H._one("*_S11_tune_xgb_full_cv0_woa") + "/predictions.parquet")
    else:
        g = pd.read_parquet(_k10_run("physics_gnn", method, seed) / "predictions.parquet")
        x = pd.read_parquet(_k10_run("xgb", method, seed) / "predictions.parquet")
    if k:
        g, x = (t[t.member.isin(sorted(t.member.unique())[:k])] for t in (g, x))
    return {"G": St.member_logit(g, False), "X": St.member_logit(x, True)}


def tuners(draws):
    run = Run("S17", "robust_tuners")
    d = D.load("r1")
    f = pd.read_parquet(St.G_DIR / "features.parquet", columns=["node", "hillcut_nf_mean", "dist_roads_mean", "buildings_2016_mean"])
    d = d.merge(f, on="node", how="left")
    stack = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    t, sc, _, _ = H.unit_scores(d, "cv0", stack)
    y = t.positive.to_numpy()
    hy, pk, ak, hb = y.astype(float), np.where(y == 1, t.pts, 0.0), t.area_ha.to_numpy(), t.hybas.to_numpy()
    # stage-3 models that were not searched again (fos_cal comes back from each restack)
    skip = {"hybrid", "xgb_full", "physics_gnn", "mean", "nn_logistic", "fos_cal"}
    fixed = {m: roc_auc_score(y, s) for m, (s, _) in sc.items() if m not in skip and not m.startswith("ablate")}
    cases = [("woa", 0, None), ("woa", 0, 1), ("woa", 0, 5)] + [("woa", s, None) for s in range(1, 5)] + \
        [(m, s, None) for m in ("tpe", "random") for s in range(5)]
    rows, prs = [], []
    for j, (m, s, k) in enumerate(cases):
        rs, pr = St.unit_stack(d, "cv0", run, ex=_k10_experts(m, s, k))  # asserts out-of-fold for every training node
        pr = pr.set_index("node").reindex(t.node)
        auc = rs.set_index("variant").auc
        here = {"hybrid": auc["hybrid"], "xgb_full": auc["expert_X"], "physics_gnn": auc["expert_G"], "fos_cal": auc["expert_F"],
                "mean": auc["mean"], "nn_logistic": auc["nn_logistic"], **fixed}
        order = sorted(here, key=here.get, reverse=True)
        rng = np.random.default_rng([17, 10, j])
        gv = np.full(draws, np.nan)
        Rh, Rx = C.Ranked(pr.hybrid.to_numpy()), C.Ranked(pr.expert_X.to_numpy())
        for b0 in range(0, draws, 100):
            W = C.cluster_weights(hb, min(100, draws - b0), rng)
            ok = (W * hy).sum(1) > 0
            gv[b0:b0 + len(W)] = np.where(ok, C.metrics(Rh, W, hy, pk, ak)["auc"] - C.metrics(Rx, W, hy, pk, ak)["auc"], np.nan)
        rows.append({"part": "members" if k else "tuner_seed", "method": m, "seed": s, "members": k or 10,
                     "hybrid": here["hybrid"], "xgb_full": here["xgb_full"], "physics_gnn": here["physics_gnn"], "fos_cal": here["fos_cal"],
                     "mean": here["mean"], "nn_logistic": here["nn_logistic"], "gain": here["hybrid"] - here["xgb_full"],
                     "gain_lo": np.nanquantile(gv, .025), "gain_hi": np.nanquantile(gv, .975), "hybrid_rank": order.index("hybrid") + 1,
                     "first_model": order[0], "first_auc": here[order[0]], "wG": pr.wG.mean(), "wX": pr.wX.mean(), "wF": pr.wF.mean()})
        print(f"{m} s{s} k{k}: hybrid {here['hybrid']:.3f} X {here['xgb_full']:.3f} G {here['physics_gnn']:.3f} rank {order.index('hybrid') + 1} first {order[0]}", flush=True)
        prs.append(pr[["hybrid", "expert_G", "expert_X"]].assign(method=m, seed=s, members=k or 10).reset_index())
    r = pd.DataFrame(rows)
    pd.concat(prs, ignore_index=True).to_parquet(run.dir / "predictions.parquet", index=False)
    (run.dir / "predictions_cv0.parquet").unlink(missing_ok=True)
    r.to_csv(run.dir / "robustness_tuners.csv", index=False)
    r.to_csv(T / "robustness_tuners.csv", index=False)
    ts = r[r.part == "tuner_seed"]
    long = ts.melt(id_vars=["method", "seed"], value_vars=["hybrid", "xgb_full", "physics_gnn"], var_name="model", value_name="auc")
    su = pd.concat([long, long.assign(method="all")]).groupby(["model", "method"]).auc.agg(n="count", mean="mean", sd="std", min="min", max="max").reset_index()
    su.to_csv(T / "robustness_tuner_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.drop(columns=["part", "fos_cal", "wG", "wX", "wF"]).round(3).to_string(index=False))
    print(su.round(3).to_string(index=False))
    gx = (ts.xgb_full > ts.physics_gnn).sum()
    ok = bool((r.hybrid_rank == 1).all() and (r.gain > 0).all())
    excl = float(((r.gain_lo > 0) | (r.gain_hi < 0)).mean())
    a = su[su.method == "all"].set_index("model")
    ev = (f"cv0 only (budget): 15 tuner / seed pairs + 1 and 5 members; hybrid first in {int((r.hybrid_rank == 1).sum())}/{len(r)}, gain over XGB > 0 in {int((r.gain > 0).sum())}/{len(r)}"
          f" (range {r.gain.min():+.3f}..{r.gain.max():+.3f}); first model most often {r.first_model.mode().iloc[0]}. Outer AUC over tuner / seed: hybrid {a.loc['hybrid','mean']:.3f} ({a.loc['hybrid','min']:.3f}-{a.loc['hybrid','max']:.3f}), "
          f"XGB {a.loc['xgb_full','mean']:.3f} ({a.loc['xgb_full','min']:.3f}-{a.loc['xgb_full','max']:.3f}), physics GNN {a.loc['physics_gnn','mean']:.3f} ({a.loc['physics_gnn','min']:.3f}-{a.loc['physics_gnn','max']:.3f}); "
          f"XGB above GNN in {gx}/{len(ts)}. {r.first_model.mode().iloc[0]} is one fixed stage-3 run, not searched again. Stage-3 gain on cv0 is {r.gain.iloc[0]:+.3f}, the catchment mean +0.015: one fold, not the regional gain. "
          "Ensembles (all models, cv): robustness_ensembles.csv")
    today = date.today().isoformat()
    fb = T / "robustness.csv"
    rb = pd.read_csv(fb)
    new = [{"check": "K10", "name": "Tuner, seed and ensemble", "verdict": "Pass" if ok else "Fail", "hybrid_first_all": bool((r.hybrid_rank == 1).all()),
            "gain_sign_kept": bool((r.gain > 0).all()), "share_ci_excl_zero": excl, "evidence": ev, "run_id": run.id, "date": today}]
    for c, nm in (("K06", "Sampling and size thresholds"), ("K07", "Mapping unit"), ("K08", "Inventory perturbation"), ("K09", "Input source")):
        new.append({"check": c, "name": nm, "verdict": "Not run", "evidence": "Not run (author choice, 1 Nov: pod budget)", "run_id": run.id, "date": today})
    rb = pd.concat([rb[~rb.check.isin([x["check"] for x in new])], pd.DataFrame(new)], ignore_index=True).sort_values("check")
    rb.to_csv(fb, index=False)
    print(rb[["check", "name", "verdict", "hybrid_first_all", "gain_sign_kept", "share_ci_excl_zero"]].to_string(index=False))
    n_pass, n_run = int((rb.verdict == "Pass").sum()), int(rb.verdict.isin(["Pass", "Fail"]).sum())
    f = ROOT / "results/decision_rules.csv"
    dr = pd.read_csv(f)
    name = RULE
    dr = pd.concat([dr[dr.test != name], pd.DataFrame([{
        "test": name, "result": "Supported" if n_pass >= 8 else "Not supported", "branch_taken": BRANCH,
        "evidence": f"{n_pass} of {n_run} checks run pass, 4 not run (K06-K09, author choice): " + ", ".join(f"{x.check} {x.verdict}" for x in rb.itertuples()),
        "run_id": run.id, "date": today}])], ignore_index=True)
    # framework test: same order of the three searched models under every tuner (means over seeds)
    bm = su[su.method != "all"].pivot(index="method", columns="model", values="mean")
    orders = {m: " > ".join(bm.loc[m].sort_values(ascending=False).index) for m in bm.index}
    same = len(set(orders.values())) == 1
    name = "Ranking unchanged under TPE and random search"
    dr = pd.concat([dr[dr.test != name], pd.DataFrame([{
        "test": name, "result": "Supported" if same else "Not supported",
        "branch_taken": "One sentence: results do not depend on the tuner" if same else "The tuner effect is reported beside the headline",
        "evidence": "cv0 only, mean outer AUC over seeds: " + "; ".join(f"{m}: " + ", ".join(f"{c} {bm.loc[m, c]:.4f}" for c in bm.columns) + f" ({orders[m]})" for m in bm.index),
        "run_id": run.id, "date": today}])], ignore_index=True)
    dr.to_csv(f, index=False)
    log = [{"quantity": f"k10_auc_{x['model']}_{x['method']}", "value": x["mean"], "ci_low": x["min"], "ci_high": x["max"], "run_id": run.id,
            "source_file": "results/tables/robustness_tuner_summary.csv", "task_id": "K10", "date": today} for x in su.to_dict("records")]
    fl = ROOT / "results/results_log.csv"
    old = pd.read_csv(fl)
    nl = pd.DataFrame(log)
    pd.concat([old[~old.quantity.isin(nl.quantity)], nl], ignore_index=True)[old.columns].to_csv(fl, index=False)
    run.finish({"verdict": "Pass" if ok else "Fail", "n_pass": n_pass, "n_run": n_run}, f"check 10 tuner / seed: {ev}", "K10")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval", "ensembles", "tuners"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    {"ensembles": ensembles, "tuners": lambda: tuners(a.draws), "eval": lambda: main(a.smoke, a.draws)}[a.what]()
