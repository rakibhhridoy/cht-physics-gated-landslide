"""S16 (R07): district transfer (framework "Validation", row "District transfer"; decision rule "Physics models lose
less under district transfer"). Uses the stage-3 withheld-district fits (lodo0-4; the S14 gate is refitted without
the district) and the S15 headline bootstrap; no model is refitted here.

Transfer loss: mean catchment-fold AUC minus mean withheld-district AUC, per model; interval from the 2,000 paired
catchment draws of the S15 headline (runs/<headline>/bootstrap.npz). Rule: supported if the physics GNN and the
hybrid both lose less than the trees (loss difference < 0, Holm over the two, 95 % interval excluding zero).
Covariate shift: adversarial validation (fixed-settings XGB telling the district's hill nodes from the other
districts', 5-fold stratified AUC) on the full-stack node features.
Area of applicability (Meyer and Pebesma 2021): features standardised on the training sample and weighted by the gain
importance of a fixed-settings XGB fitted on it (landslides + physics-guided negatives of the four training
districts); dissimilarity index DI = distance to the nearest training sample / mean training pairwise distance;
threshold = upper whisker (Q75 + 1.5 IQR, at most the maximum) of the training samples' DI to samples of other inner
folds (the other districts). Reported: share of test nodes and landslides inside, AUC inside vs outside per model.
Districts with fewer than 30 test landslide nodes are flagged.
Writes results/tables/transfer_{loss,districts,aoa}.csv, the R07 rows of results/results_log.csv and a row of
results/decision_rules.csv.

S16 (A01, R08, R16): forward, temporal and frozen-model tests of the all-data models (src.tune.run --outer all,
src.models.stack --units all). The training inventory ends in 2017, so one model set serves "trained to 2017",
"to 2022" and "to 2023".
  A01 forward test: every hill node except the training landslide nodes; positives = nodes with points of the NASA
      open inventory of 6 Aug 2023 (fwd2023). AUC, AP, SR-AUC, capture (points), 2,000 paired catchment draws;
      hybrid vs each expert (Holm). The AlphaEarth models are deferred (README), so their decision rule is too.
  R16 frozen model / R08 temporal holdout: news events 2018-2026 at upazila scale (D73), 51 upazilas with hill
      nodes (OCHA COD-AB adm3). An event's expected capture = share of its upazila's hill area in the model's top
      10 % of hill area (random 0.10); upazila AUC from the area-weighted mean percentile of its nodes. Events
      naming no upazila on the map are dropped and counted. Intervals: 2,000 resamples of events (capture) and of
      upazilas (AUC). R16 reports every year 2018-2026; R08 pools 2024-2026.
Writes results/tables/forward_{a01,a01_comparisons,a01_districts,years,temporal}.csv and the rows of the results log.

  python -m src.eval.transfer r07 [--smoke]
  python -m src.eval.transfer forward [--draws 2000]
"""
import argparse
import glob
from datetime import date

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H
from src.models import data as D

T = ROOT / "results/tables"
PARAMS = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0}
LODO = [f"lodo{i}" for i in range(5)]
FOCUS = {"xgb_full": "X", "physics_gnn": "G", "hybrid": "S"}  # framework [xX] / [xG] / [xS]


def xgb(seed=0, n=None):
    p = PARAMS | ({"n_estimators": n} if n else {})
    return XGBClassifier(**p, tree_method="hist", n_jobs=-1, random_state=seed, eval_metric="logloss")


def feature_matrix(d):
    st, at = D.full_stack_columns("r1")
    X = D.features("r1", d, st, at).set_index("node").loc[d.node]
    return X.astype(np.float32)


def loss_table(boot, units):
    cv = [i for i, u in enumerate(units) if u.startswith("cv")]
    lo = [i for i, u in enumerate(units) if u.startswith("lodo")]
    models = sorted({k.split("__", 1)[1] for k in boot.files if k.startswith("auc__")})
    L = {m: np.nanmean(boot[f"auc__{m}"][:, cv], 1) - np.nanmean(boot[f"auc__{m}"][:, lo], 1) for m in models}
    pm = pd.read_csv(T / "metrics_outer.csv")
    a = pm.groupby(["model", "scheme"]).auc.mean().unstack()
    rows = [{"model": m, "tier": H.TIER.get(m, ""), "auc_cv": a.loc[m, "cv"], "auc_lodo": a.loc[m, "lodo"],
             "loss": a.loc[m, "cv"] - a.loc[m, "lodo"], "loss_lo": np.nanquantile(L[m], .025),
             "loss_hi": np.nanquantile(L[m], .975)} for m in models if m in a.index]
    return pd.DataFrame(rows).sort_values("loss"), L


def adversarial(d, X, smoke):
    rows = []
    hill = (d.hill & (d.border_district == 0)).to_numpy()
    for f in range(5):
        y = (d.fold_district.to_numpy() == f)[hill].astype(int)
        Xh = X.to_numpy()[hill]
        if smoke:
            k = np.random.default_rng(0).choice(len(y), 20000, replace=False)
            Xh, y = Xh[k], y[k]
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xh, y):
            p[te] = xgb(n=50 if smoke else None).fit(Xh[tr], y[tr]).predict_proba(Xh[te])[:, 1]
        rows.append({"unit": f"lodo{f}", "district": d.loc[d.fold_district == f, "district"].iloc[0], "adversarial_auc": roc_auc_score(y, p)})
        print(f"  adversarial lodo{f}: {rows[-1]['adversarial_auc']:.3f}", flush=True)
    return pd.DataFrame(rows)


def aoa(d, X, u, seed=0):
    """DI of the unit's test nodes, the threshold, and the training sample used."""
    tr_mask, te_mask, _ = D.outer_split(d, u)
    nodes, y, _ = D.training_set("r1", d, tr_mask, seed)
    Xt = X.loc[nodes].to_numpy(np.float64)
    med = np.nanmedian(Xt, 0)
    fill = lambda A: np.where(np.isnan(A), med, A)
    Xt = fill(Xt)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    m = xgb(seed).fit(Xt, y)
    w = m.get_booster().get_score(importance_type="gain")
    w = np.array([w.get(f"f{i}", 0.0) for i in range(Xt.shape[1])])
    w = w / w.sum()
    Z = (Xt - mu) / sd * w
    dbar = np.mean([np.linalg.norm(Z[i] - Z, axis=1).sum() / (len(Z) - 1) for i in range(len(Z))])
    fold = d.set_index("node").loc[nodes, "fold_district"].to_numpy()
    di_tr = np.empty(len(Z))
    for f in np.unique(fold):
        o = fold != f
        di_tr[fold == f] = cKDTree(Z[o]).query(Z[fold == f])[0] / dbar
    q1, q3 = np.quantile(di_tr, [.25, .75])
    thr = min(q3 + 1.5 * (q3 - q1), di_tr.max())
    te = d[te_mask]
    Zs = (fill(X.loc[te.node].to_numpy(np.float64)) - mu) / sd * w
    di = cKDTree(Z).query(Zs)[0] / dbar
    return te.node.to_numpy(), di, thr


def r07(smoke):
    run = Run("S16", "transfer_r07", smoke=smoke)
    hl = H._one(f"*_S15_headline")
    boot = np.load(hl + "/bootstrap.npz")
    units = list(boot["units"])
    loss, L = loss_table(boot, units)

    # decision rule: G and S lose less than X
    tests = []
    for m in ("physics_gnn", "hybrid"):
        dv = L[m] - L["xgb_full"]
        tests.append({"model": m, "diff": loss.set_index("model").loc[m, "loss"] - loss.set_index("model").loc["xgb_full", "loss"],
                      "lo": np.nanquantile(dv, .025), "hi": np.nanquantile(dv, .975), "p": C.boot_p(dv)})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = C.holm(tests.p.to_numpy())
    tests["ok"] = (tests["diff"] < 0) & (tests.hi < 0) & (tests.p_holm < 0.05)

    d = D.load("r1")
    X = feature_matrix(d)
    adv = adversarial(d, X, smoke)

    # per-district loss of every model and the AOA
    pm = pd.read_csv(T / "metrics_outer.csv")
    cvm = pm[pm.scheme == "cv"].groupby("model").auc.mean()
    stack = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    rows, aoa_rows = [], []
    for u in (LODO[:1] if smoke else LODO):
        t, sc, _, _ = H.unit_scores(d, u, stack)
        nodes, di, thr = aoa(d, X, u)
        di = pd.Series(di, index=nodes).reindex(t.node).to_numpy()
        inside = di <= thr
        y = t.positive.to_numpy()
        a = adv.set_index("unit").loc[u]
        for m, (s, _) in sc.items():
            r = {"unit": u, "district": a.district, "model": m, "auc_lodo": roc_auc_score(y, s), "auc_cv_mean": cvm.get(m, np.nan),
                 "adversarial_auc": a.adversarial_auc, "pos_test": int(y.sum()), "flag_lt30": bool(y.sum() < 30)}
            r["loss"] = r["auc_cv_mean"] - r["auc_lodo"]
            for k, msk in (("in", inside), ("out", ~inside)):
                r[f"auc_aoa_{k}"] = roc_auc_score(y[msk], s[msk]) if 5 <= y[msk].sum() < msk.sum() else np.nan
            rows.append(r)
        aoa_rows.append({"unit": u, "district": a.district, "threshold": thr, "di_median": float(np.median(di)),
                         "share_nodes_inside": float(inside.mean()), "share_landslides_inside": float(inside[y == 1].mean()),
                         "pos_inside": int(y[inside].sum()), "pos_outside": int(y[~inside].sum())})
        print(f"{u}: AOA covers {inside.mean():.0%} of test nodes, {inside[y == 1].mean():.0%} of landslides", flush=True)
    dist = pd.DataFrame(rows)
    aoa_t = pd.DataFrame(aoa_rows)

    # slope of transfer loss vs covariate shift (5 districts per model)
    sl = []
    for m, g in dist.groupby("model"):
        if len(g) >= 3:
            for xcol, xs in (("adversarial_auc", g.adversarial_auc), ("di_median", g.unit.map(aoa_t.set_index("unit").di_median))):
                b = np.polyfit(xs, g.loss, 1)[0]
                sl.append({"model": m, "shift": xcol, "slope": b, "r": float(np.corrcoef(xs, g.loss)[0, 1])})
    sl = pd.DataFrame(sl, columns=["model", "shift", "slope", "r"])

    sfx = "_smoke" if smoke else ""
    loss.to_csv(run.dir / "transfer_loss.csv", index=False)
    dist.to_csv(run.dir / "transfer_districts.csv", index=False)
    aoa_t.to_csv(run.dir / "transfer_aoa.csv", index=False)
    sl.to_csv(run.dir / "transfer_slopes.csv", index=False)
    tests.to_csv(run.dir / "transfer_rule.csv", index=False)
    if not smoke:
        for n, df in (("loss", loss), ("districts", dist), ("aoa", aoa_t), ("slopes", sl), ("rule", tests)):
            df.to_csv(T / f"transfer_{n}.csv", index=False)
    print(loss.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(adv.round(3).to_string(index=False))
    print(aoa_t.round(3).to_string(index=False))
    print(sl[sl.model.isin(FOCUS)].round(3).to_string(index=False))

    ok = bool(tests.ok.all())
    lt = loss.set_index("model")
    ev = (f"transfer loss (cv - LODO AUC): trees {lt.loc['xgb_full','loss']:+.3f} [{lt.loc['xgb_full','loss_lo']:+.3f},{lt.loc['xgb_full','loss_hi']:+.3f}], "
          f"GNN {lt.loc['physics_gnn','loss']:+.3f} [{lt.loc['physics_gnn','loss_lo']:+.3f},{lt.loc['physics_gnn','loss_hi']:+.3f}], "
          f"hybrid {lt.loc['hybrid','loss']:+.3f} [{lt.loc['hybrid','loss_lo']:+.3f},{lt.loc['hybrid','loss_hi']:+.3f}]; "
          + "; ".join(f"{r.model} - trees {r.diff:+.3f} [{r.lo:+.3f},{r.hi:+.3f}] p_holm {r.p_holm:.3f}" for r in tests.itertuples())
          + f"; adversarial AUC {adv.adversarial_auc.min():.3f}-{adv.adversarial_auc.max():.3f}")
    if not smoke:
        today = date.today().isoformat()
        f = ROOT / "results/decision_rules.csv"
        dr = pd.read_csv(f)
        name = "Physics models lose less under district transfer"
        dr = pd.concat([dr[dr.test != name], pd.DataFrame([{
            "test": name, "result": "Supported" if ok else "Not supported",
            "branch_taken": "Co-headline in title and abstract" if ok else "One paragraph; catchment accuracy leads",
            "evidence": ev, "run_id": run.id, "date": today}])], ignore_index=True)
        dr.to_csv(f, index=False)
        log = [{"quantity": f"transfer_loss_{FOCUS[m]}", "value": lt.loc[m, "loss"], "ci_low": lt.loc[m, "loss_lo"],
                "ci_high": lt.loc[m, "loss_hi"], "run_id": run.id, "source_file": "results/tables/transfer_loss.csv",
                "task_id": "R07", "date": today} for m in FOCUS]
        log += [{"quantity": f"adversarial_auc_{r.unit}", "value": r.adversarial_auc, "ci_low": np.nan, "ci_high": np.nan,
                 "run_id": run.id, "source_file": "results/tables/transfer_districts.csv", "task_id": "R07", "date": today}
                for r in adv.itertuples()]
        log += [{"quantity": f"aoa_share_nodes_{r.unit}", "value": r.share_nodes_inside, "ci_low": np.nan, "ci_high": np.nan,
                 "run_id": run.id, "source_file": "results/tables/transfer_aoa.csv", "task_id": "R07", "date": today}
                for r in aoa_t.itertuples()]
        f = ROOT / "results/results_log.csv"
        old = pd.read_csv(f)
        new = pd.DataFrame(log)
        pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    run.finish({"rule": "Supported" if ok else "Not supported", "evidence": ev},
               f"district transfer: {ev}; physics models lose less: {'Supported' if ok else 'Not supported'}", "R07")


ADM3 = "raw/admin/bgd_adm3.geojson"
NEWS = "processed/news_events_merged.csv"


def all_scores(d):
    """Hill-node table of the 'all' unit and {model: logit or score} from the S16 all-data runs and stack."""
    from scipy.special import logit as lg
    _, te, _ = D.outer_split(d, "all")
    t = d[te].reset_index(drop=True)
    sc = {}
    for m, pat in H.RUNS.items():
        f = glob.glob(str(ROOT / "runs" / f"*_S16_{pat.split('_', 1)[1]}_all_woa"))
        if not f:
            continue
        L, _ = H.member_mean(sorted(f)[-1] + "/predictions.parquet", m in H.PROB)
        sc[m] = L.reindex(t.node).to_numpy()
        assert np.isfinite(sc[m]).all(), f"{m}: missing hill nodes"
    s = pd.read_parquet(H._one("*_S16_hybrid_stack_all") + "/predictions.parquet").set_index("node").reindex(t.node)
    for m in H.STACK:
        sc[m] = s[m].to_numpy()
    sc["fos_cal"] = s.expert_F.to_numpy()
    sc["slope"] = t.slope_p90.to_numpy(np.float64)
    sc["fos_pub"] = -t.fos_design.fillna(99).to_numpy(np.float64)
    return t, sc


def a01(t, sc, draws, run):
    keep = (t.positive == 0).to_numpy()  # training landslide nodes leave the test set
    tt = t[keep].reset_index(drop=True)
    y = (tt.fwd2023 > 0).to_numpy(float)
    pts, a = tt.fwd2023_points.to_numpy(float), tt.area_ha.to_numpy()
    rng, chunk = np.random.default_rng(16), 100  # chunks of draws: a (2000, 210k) weight matrix does not fit in 8 GB
    ranked = {m: C.Ranked(s[keep]) for m, s in sc.items()}
    boot = {m: {k: np.full(draws, np.nan) for k in ("auc", "sr_auc", "cap10")} for m in sc}
    for b0 in range(0, draws, chunk):
        W = C.cluster_weights(tt.hybas.to_numpy(), min(chunk, draws - b0), rng)
        ok = (W * y).sum(1) > 0
        for m, R in ranked.items():
            b = C.metrics(R, W, y, pts, a)
            for k in boot[m]:
                boot[m][k][b0:b0 + len(W)] = np.where(ok, b[k], np.nan)
        del W
    rows = []
    for m, s in sc.items():
        s = s[keep]
        R = ranked[m]
        pm = {k: float(v[0]) for k, v in C.metrics(R, np.ones((1, len(s))), y, pts, a).items()}
        rows.append({"model": m, "tier": H.TIER.get(m, ""), **pm, "ap": float(average_precision_score(y, s)),
                     **{f"{k}_lo": np.nanquantile(boot[m][k], .025) for k in boot[m]},
                     **{f"{k}_hi": np.nanquantile(boot[m][k], .975) for k in boot[m]},
                     "n_test": len(s), "pos": int(y.sum()), "points": int(pts.sum())})
    res = pd.DataFrame(rows).sort_values("auc", ascending=False)
    cmp = []
    for k in ("auc", "sr_auc"):
        fam = [("hybrid", e) for e in ("xgb_full", "physics_gnn", "fos_cal")] + [("physics_gnn", "xgb_full")]
        part = []
        for x, z in fam:
            dv = boot[x][k] - boot[z][k]
            r0 = res.set_index("model")
            part.append({"metric": k, "a": x, "b": z, "diff": r0.loc[x, k] - r0.loc[z, k], "lo": np.nanquantile(dv, .025),
                         "hi": np.nanquantile(dv, .975), "p": C.boot_p(dv)})
        part = pd.DataFrame(part)
        part["p_holm"] = C.holm(part.p.to_numpy())
        cmp.append(part)
    cmp = pd.concat(cmp, ignore_index=True)
    dist = []
    for dn, g in tt.groupby("district"):
        yy = (g.fwd2023 > 0).to_numpy()
        if 5 <= yy.sum() < len(g):
            for m in ("hybrid", "xgb_full", "physics_gnn", "fos_cal", "rf_full", "mlp_full"):
                if m in sc:
                    dist.append({"district": dn, "model": m, "auc": roc_auc_score(yy, sc[m][keep][g.index]), "pos": int(yy.sum())})
    return res, cmp, pd.DataFrame(dist)


def upazila_tests(d, t, sc, draws):
    import geopandas as gpd
    from src.clean.common import E
    a = gpd.read_file(E / ADM3).to_crs(32646)
    pts = gpd.GeoDataFrame(t[["node", "area_ha"]], geometry=gpd.points_from_xy(t.x, t.y), crs=32646)
    upz = gpd.sjoin(pts, a[["shapeName", "geometry"]], how="left", predicate="within").shapeName.to_numpy()
    area = t.area_ha.to_numpy()
    names = sorted(set(upz[pd.notna(upz)]))
    ev = pd.read_csv(E / NEWS)
    ev["year"] = pd.to_datetime(ev.event_date, errors="coerce").dt.year
    ev = ev[ev.year.between(2018, 2026)].copy()
    lut = {n.lower(): n for n in names}
    ev["upz"] = ev.upazila.str.strip().str.lower().map(lut)
    dropped = ev[ev.upz.isna()].upazila.value_counts().to_dict()
    ev = ev[ev.upz.notna()].reset_index(drop=True)
    U = pd.Index(names)
    ui = U.get_indexer(upz)
    ua = np.bincount(ui[ui >= 0], area[ui >= 0], len(U))
    top, pct = {}, {}
    for m, s in sc.items():
        tm = H.top_mask(s, area)
        top[m] = np.bincount(ui[ui >= 0], (area * tm)[ui >= 0], len(U)) / ua  # share of the upazila's hill area in the top 10 %
        r = pd.Series(s).rank(pct=True).to_numpy()
        pct[m] = np.bincount(ui[ui >= 0], (area * r)[ui >= 0], len(U)) / ua
    rng = np.random.default_rng(16)
    rows = []
    sets = [(str(y), ev[ev.year == y]) for y in range(2018, 2027)] + [("2024-2026", ev[ev.year >= 2024]), ("2018-2026", ev)]
    for lab, e in sets:
        if not len(e):
            continue
        ei = U.get_indexer(e.upz)
        yu = np.zeros(len(U), int)
        yu[np.unique(ei)] = 1
        bi = rng.integers(0, len(ei), (draws, len(ei)))
        bu = rng.integers(0, len(U), (draws, len(U)))
        cap_b, auc_b = {}, {}
        for m in sc:
            cap_b[m] = top[m][ei][bi].mean(1)
            if 0 < yu.sum() < len(U):
                auc_b[m] = np.array([roc_auc_score(yu[k], pct[m][k]) if 0 < yu[k].sum() < len(k) else np.nan for k in bu[:500]])
        for m in sc:
            r = {"set": lab, "model": m, "tier": H.TIER.get(m, ""), "events": len(e), "upazilas_hit": int(yu.sum()),
                 "capture10": float(top[m][ei].mean()), "capture10_lo": np.quantile(cap_b[m], .025), "capture10_hi": np.quantile(cap_b[m], .975),
                 "upazila_auc": roc_auc_score(yu, pct[m][:]) if 0 < yu.sum() < len(U) else np.nan}
            if m in auc_b:
                r["upazila_auc_lo"], r["upazila_auc_hi"] = np.nanquantile(auc_b[m], .025), np.nanquantile(auc_b[m], .975)
            for b in ("xgb_full",):
                if m != b and b in sc:
                    dv = cap_b[m] - cap_b[b]
                    r[f"capture10_minus_{b}"], r[f"lo_{b}"], r[f"hi_{b}"] = float(top[m][ei].mean() - top[b][ei].mean()), np.quantile(dv, .025), np.quantile(dv, .975)
            rows.append(r)
    return pd.DataFrame(rows), dropped, len(U)


def forward(draws):
    run = Run("S16", "forward_tests")
    d = D.load("r1")
    t, sc = all_scores(d)
    res, cmp, dist = a01(t, sc, draws, run)
    yrs, dropped, nu = upazila_tests(d, t, sc, draws)
    for n, df in (("a01", res), ("a01_comparisons", cmp), ("a01_districts", dist), ("years", yrs)):
        df.to_csv(run.dir / f"forward_{n}.csv", index=False)
        df.to_csv(T / f"forward_{n}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["model", "auc", "auc_lo", "auc_hi", "sr_auc", "cap10", "ap"]].round(3).to_string(index=False))
    print(cmp.round(4).to_string(index=False))
    print(yrs[yrs.model.isin(FOCUS)][["set", "model", "events", "upazilas_hit", "capture10", "capture10_lo", "capture10_hi", "upazila_auc"]].round(3).to_string(index=False))
    print("events dropped (upazila not on the map):", dropped, "| upazilas:", nu)
    r0 = res.set_index("model")
    tp = yrs[yrs.set == "2024-2026"].set_index("model")
    today = date.today().isoformat()
    log = [{"quantity": f"forward2023_auc_{m}", "value": r0.loc[m, "auc"], "ci_low": r0.loc[m, "auc_lo"], "ci_high": r0.loc[m, "auc_hi"],
            "run_id": run.id, "source_file": "results/tables/forward_a01.csv", "task_id": "A01", "date": today} for m in r0.index]
    log += [{"quantity": f"temporal_capture10_{m}", "value": tp.loc[m, "capture10"], "ci_low": tp.loc[m, "capture10_lo"],
             "ci_high": tp.loc[m, "capture10_hi"], "run_id": run.id, "source_file": "results/tables/forward_years.csv",
             "task_id": "R08", "date": today} for m in tp.index]
    log += [{"quantity": f"frozen_capture10_{r.set}_{r.model}", "value": r.capture10, "ci_low": r.capture10_lo, "ci_high": r.capture10_hi,
             "run_id": run.id, "source_file": "results/tables/forward_years.csv", "task_id": "R16", "date": today}
            for r in yrs[yrs.set.str.len() == 4].itertuples() if r.model in FOCUS]
    f = ROOT / "results/results_log.csv"
    old = pd.read_csv(f)
    new = pd.DataFrame(log)
    pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    f = ROOT / "results/decision_rules.csv"
    dr = pd.read_csv(f)
    name = "Hybrid beats the best AlphaEarth model (2023 forward test and Taiwan)"
    dr = pd.concat([dr[dr.test != name], pd.DataFrame([{
        "test": name, "result": "Deferred", "branch_taken": "AlphaEarth models deferred (README); not applied",
        "evidence": f"2023 forward test AUC hybrid {r0.loc['hybrid','auc']:.3f}, trees {r0.loc['xgb_full','auc']:.3f}; AlphaEarth [fE] not run",
        "run_id": run.id, "date": today}])], ignore_index=True)
    dr.to_csv(f, index=False)
    c = cmp.query("metric == 'auc' and a == 'hybrid' and b == 'xgb_full'").iloc[0]
    run.finish({"a01_auc": r0.auc.round(4).to_dict(), "dropped_events": dropped},
               f"2023 forward test AUC hybrid {r0.loc['hybrid','auc']:.3f}, trees {r0.loc['xgb_full','auc']:.3f}, GNN {r0.loc['physics_gnn','auc']:.3f}, "
               f"FoS {r0.loc['fos_cal','auc']:.3f} (hybrid - trees {c['diff']:+.3f} [{c.lo:+.3f},{c.hi:+.3f}]); 2024-26 capture in top 10 %: "
               f"hybrid {tp.loc['hybrid','capture10']:.3f}, trees {tp.loc['xgb_full','capture10']:.3f} ({int(tp.loc['hybrid','events'])} events)", "A01 R08 R16")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["r07", "forward"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    r07(a.smoke) if a.what == "r07" else forward(a.draws)
