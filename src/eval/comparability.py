"""S15 (R12): comparability runs and the location-proxy null (framework "Validation", rows "Comparability runs" and
"Location-proxy null"; Roberts et al. 2017). Never used for model selection.

Location proxy: gradient-boosted trees on node coordinates (x, y), mean annual rainfall (bias-corrected IMERG,
2001-2025 full years, nearest 0.1 deg cell) and distance to faults only; fixed settings (no search), 10 members, each
on the landslide nodes of the training area plus a fresh draw of the physics-guided negatives (as every model).
Protocols: catchment folds (cv0-4), withheld districts (lodo0-4), 10 folds of 5 km blocks (blk0-9) and five random
70:30 node splits (rnd0-4; test = hill nodes of the 30 %, no border). A proxy that scores well under a protocol shows
that protocol rewards spatial structure, not landslide physics.
Summary (after the block runs): the hybrid, its experts and the combiners under 5 km blocks (stack run with
--units blk0 ... blk9) beside their catchment and district scores, and the proxy under every protocol.
Writes results/tables/comparability.csv and the R12 rows of results/results_log.csv.
K04 (check 4, partition and fold influence): the hybrid's gain over the best expert (X, as in the S15 headline) per
5 km block fold and with each block fold left out, by the same paired catchment bootstrap as the headline, beside
the catchment and district rows of hybrid_gain_folds.csv; and a per-partition summary. Writes
results/tables/hybrid_gain_partitions.csv and hybrid_gain_partition_summary.csv. The latitude-band partition is S17.

  python -m src.eval.comparability proxy [--smoke]
  python -m src.eval.comparability summary
  python -m src.eval.comparability k04 [--draws 2000]
"""
import argparse
import glob
from datetime import date

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.common.runs import ROOT, Run
from src.eval import core as C
from src.models import data as D

PARAMS = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 1.0}
T = ROOT / "results/tables"


def annual_rain(d):
    ds = xr.open_dataset(ROOT / "data/interim/rain/imerg_daily_qm.nc")
    p = ds.precip_qm.sel(time=slice("2001-01-01", "2025-12-31"))
    ann = p.groupby("time.year").sum("time").mean("year")
    lon, lat = Transformer.from_crs(32646, 4326, always_xy=True).transform(d.x.to_numpy(), d.y.to_numpy())
    v = ann.sel(lon=xr.DataArray(lon), lat=xr.DataArray(lat), method="nearest").to_numpy()
    return v


def splits(d, smoke):
    out = []
    for u in (["cv0", "blk3"] if smoke else [f"{s}{i}" for s in ("cv", "lodo") for i in range(5)] + [f"blk{i}" for i in range(10)]):
        tr, te, _ = D.outer_split(d, u)
        out.append((D.scheme(u), u, tr, te))
    hill = d.hill.to_numpy()
    for r in range(1 if smoke else 5):
        m = np.random.default_rng(1000 + r).random(len(d)) < 0.7
        out.append(("rnd", f"rnd{r}", m, ~m & hill))
    return out


def proxy(smoke):
    run = Run("S15", "location_proxy", smoke=smoke)
    d = D.load("r1")
    f = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet", columns=["node", "dist_faults_mean"])
    d = d.merge(f, on="node", how="left")
    d["rain_annual_mm"] = annual_rain(d)
    X = d[["x", "y", "rain_annual_mm", "dist_faults_mean"]].to_numpy(np.float32)
    y_all = d.positive.to_numpy()
    members = 2 if smoke else 10
    rows, prs = [], []
    for sch, u, tr, te in splits(d, smoke):
        s = np.zeros(te.sum())
        for m in range(members):
            ids, y, _ = D.training_set("r1", d, tr, m)
            mdl = XGBClassifier(**PARAMS, tree_method="hist", n_jobs=4, random_state=m, eval_metric="logloss").fit(X[ids], y)
            s += mdl.predict_proba(X[te])[:, 1] / members
        auc = roc_auc_score(y_all[te], s)
        rows.append({"model": "location_proxy", "protocol": sch, "unit": u, "auc": auc, "n_test": int(te.sum()), "pos_test": int(y_all[te].sum())})
        prs.append(pd.DataFrame({"protocol": sch, "unit": u, "node": d.node.to_numpy()[te], "score": s.astype(np.float32)}))
        print(f"{u}: proxy AUC {auc:.3f}", flush=True)
    res = pd.DataFrame(rows)
    pd.concat(prs, ignore_index=True).to_parquet(run.dir / "predictions.parquet", index=False)
    res.to_csv(run.dir / "proxy_auc.csv", index=False)
    m = res.groupby("protocol").auc.mean()
    print(m.round(3).to_string())
    run.finish({"mean_auc": m.round(4).to_dict()}, "location proxy AUC " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()), "R12")


def summary():
    run = Run("S15", "comparability_summary")
    proxy_f = sorted(glob.glob(str(ROOT / "runs/*_S15_location_proxy/proxy_auc.csv")))[-1]
    px = pd.read_csv(proxy_f)
    hy = pd.concat([pd.read_csv(T / "hybrid_outer_auc.csv"), pd.read_csv(T / "hybrid_outer_auc_blk.csv")], ignore_index=True)
    hy = hy.rename(columns={"variant": "model"}).assign(protocol=lambda t: t.unit.str.rstrip("0123456789"))
    res = pd.concat([hy[["model", "protocol", "unit", "auc", "n_test", "pos_test"]], px], ignore_index=True)
    res.to_csv(T / "comparability.csv", index=False)
    m = res.groupby(["model", "protocol"]).auc.agg(["mean", "min", "max", "count"]).reset_index()
    print(m.round(3).to_string(index=False))
    today = date.today().isoformat()
    log = [{"quantity": f"comparability_auc_{r.protocol}_{r.model}", "value": r["mean"], "ci_low": np.nan, "ci_high": np.nan,
            "run_id": run.id, "source_file": "results/tables/comparability.csv", "task_id": "R12", "date": today}
           for _, r in m.iterrows()]
    f = ROOT / "results/results_log.csv"
    old = pd.read_csv(f)
    new = pd.DataFrame(log)
    pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    g = m.set_index(["model", "protocol"])["mean"]
    run.finish({"mean_auc": {f"{a}_{b}": v for (a, b), v in g.round(4).items()}},
               f"hybrid AUC cv {g['hybrid', 'cv']:.3f} / 5 km blocks {g['hybrid', 'blk']:.3f}; location proxy cv {g['location_proxy', 'cv']:.3f} "
               f"/ lodo {g['location_proxy', 'lodo']:.3f} / blocks {g['location_proxy', 'blk']:.3f} / random {g['location_proxy', 'rnd']:.3f}", "R12")


def k04(draws):
    """Check 4 under the 5 km block partition; X's Platt map is monotone, so its ranks equal the raw XGB members'."""
    run = Run("S15", "k04_partitions")
    d = D.load("r1")
    st = pd.read_parquet(sorted(glob.glob(str(ROOT / "runs/*_S15_hybrid_stack_blk/predictions.parquet")))[-1])
    units = [f"blk{i}" for i in range(10)]
    boot = {k: {m: np.full((draws, len(units)), np.nan) for m in ("hybrid", "expert_X")} for k in ("auc", "sr_auc")}
    point = {k: {} for k in boot}
    for j, u in enumerate(units):
        _, te, _ = D.outer_split(d, u)
        t = d[te].reset_index(drop=True)
        s = st[st.unit == u].set_index("node").reindex(t.node)
        assert s.hybrid.notna().all(), f"{u}: stack misses test nodes"
        y, a = t.positive.to_numpy(float), t.area_ha.to_numpy()
        pts = np.where(t.positive == 1, t.n_points.clip(lower=1), 0).astype(float)
        W = C.cluster_weights(t.hybas.to_numpy(), draws, np.random.default_rng([0, j]))
        ok = (W * y).sum(1) > 0
        for m in ("hybrid", "expert_X"):
            R = C.Ranked(s[m].to_numpy())
            for k, v in C.metrics(R, np.ones((1, len(t))), y, pts, a).items():
                if k in point:
                    point[k][(u, m)] = float(v[0])
            for k, v in C.metrics(R, W, y, pts, a).items():
                if k in boot:
                    boot[k][m][:, j] = np.where(ok, v, np.nan)
    rows = []
    for k in boot:
        dv = boot[k]["hybrid"] - boot[k]["expert_X"]
        for j, u in enumerate(units):
            rows.append({"partition": "blk", "kind": "fold", "unit": u, "metric": k, "best_expert": "xgb_full",
                         "gain": point[k][(u, "hybrid")] - point[k][(u, "expert_X")],
                         "ci_low": np.nanquantile(dv[:, j], .025), "ci_high": np.nanquantile(dv[:, j], .975)})
        for j, u in enumerate(units):
            keep = [i for i in range(len(units)) if i != j]
            v = np.nanmean(dv[:, keep], 1)
            rows.append({"partition": "blk", "kind": "left_out", "unit": u, "metric": k, "best_expert": "xgb_full",
                         "gain": np.mean([point[k][(units[i], "hybrid")] - point[k][(units[i], "expert_X")] for i in keep]),
                         "ci_low": np.nanquantile(v, .025), "ci_high": np.nanquantile(v, .975)})
        v = np.nanmean(dv, 1)
        rows.append({"partition": "blk", "kind": "mean", "unit": "all", "metric": k, "best_expert": "xgb_full",
                     "gain": np.mean([point[k][(u, "hybrid")] - point[k][(u, "expert_X")] for u in units]),
                     "ci_low": np.nanquantile(v, .025), "ci_high": np.nanquantile(v, .975)})
    old = pd.read_csv(T / "hybrid_gain_folds.csv").query("metric in ['auc', 'sr_auc']")
    old.insert(0, "partition", old.unit.str.rstrip("0123456789"))
    g = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    g.to_csv(T / "hybrid_gain_partitions.csv", index=False)
    summ = []
    for (p, k), x in g[g.kind != "mean"].groupby(["partition", "metric"]):
        f, lo = x[x.kind == "fold"], x[x.kind == "left_out"]
        mrow = g.query("partition == @p and metric == @k and kind == 'mean'")
        summ.append({"partition": p, "metric": k, "folds": len(f), "mean_gain": f.gain.mean(),
                     "mean_ci_low": mrow.ci_low.item() if len(mrow) else np.nan, "mean_ci_high": mrow.ci_high.item() if len(mrow) else np.nan,
                     "folds_positive": int((f.gain > 0).sum()), "folds_ci_excl_zero": int(((f.ci_low > 0) | (f.ci_high < 0)).sum()),
                     "left_out_min": lo.gain.min(), "left_out_max": lo.gain.max(),
                     "sign_kept_all_left_out": bool((lo.gain > 0).all() or (lo.gain < 0).all()),
                     "left_out_positive_all": bool((lo.gain > 0).all())})
    summ = pd.DataFrame(summ)
    summ.to_csv(T / "hybrid_gain_partition_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))
    b = summ.set_index(["partition", "metric"])
    ok = bool(b.loc[("cv", "auc"), "left_out_positive_all"] and b.loc[("blk", "auc"), "left_out_positive_all"]
              and b.loc[("cv", "sr_auc"), "left_out_positive_all"] and b.loc[("blk", "sr_auc"), "left_out_positive_all"])
    today = date.today().isoformat()
    log = [{"quantity": f"k04_gain_{r.partition}_{r.metric}", "value": r.mean_gain, "ci_low": r.mean_ci_low, "ci_high": r.mean_ci_high,
            "run_id": run.id, "source_file": "results/tables/hybrid_gain_partition_summary.csv", "task_id": "K04", "date": today}
           for r in summ.itertuples() if r.partition == "blk"]
    f = ROOT / "results/results_log.csv"
    old = pd.read_csv(f)
    new = pd.DataFrame(log)
    pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    ba = b.loc[("blk", "auc")]
    run.finish({"check4_partitions_supported": ok, "summary": summ.round(4).to_dict("records")},
               f"check 4 under 5 km blocks: hybrid - X AUC {ba.mean_gain:+.3f} [{ba.mean_ci_low:+.3f},{ba.mean_ci_high:+.3f}], "
               f"{ba.folds_positive}/10 folds positive, left out {ba.left_out_min:+.3f}..{ba.left_out_max:+.3f}; "
               f"gain keeps its sign across catchment and block partitions: {'Supported' if ok else 'Not supported'}", "K04")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["proxy", "summary", "k04"])
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    proxy(a.smoke) if a.what == "proxy" else k04(a.draws) if a.what == "k04" else summary()
