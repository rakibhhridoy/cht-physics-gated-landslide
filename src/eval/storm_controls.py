"""Physics-free graph controls on the 2023 storm test (A01, added on review of the 3 Nov draft).

The S16 forward test scored no generic graph network, so its GNN-minus-XGBoost gain could come from the graph rather
than the physics. The controls (pod/mac_storm_controls.sh) take no search on 'all': 10 members with the parameters of
the catchment fold with the highest inner AUC, a rule fixed before any control saw the storm. Disclose this departure.
Same test set, metrics and 2,000 paired catchment draws (seed) as transfer.a01. Holm within each family:
  physics     physics GNN minus each control, MLP and XGBoost
  no_labels   slope and calibrated factor of safety minus XGBoost and minus the physics GNN
  combiner    gated hybrid minus the plain mean of the experts
  bandarban   the physics GNN minus XGBoost, MLP and each control, Bandarban nodes only
Also the median distance to roads (2024 layer, node mean) of hill, training-landslide and storm-landslide nodes.
Writes results/tables/forward_controls{,_comparisons}.csv and rows of the results log.

  python -m src.eval.storm_controls [--draws 2000]
"""
import argparse
import glob
from datetime import date

import numpy as np
import pandas as pd

from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H
from src.eval.transfer import all_scores
from src.models import data as D

T = ROOT / "results/tables"
CONTROLS = ("sage", "gcn", "rgcn", "gat")
FAMILIES = {
    "physics": [("physics_gnn", z) for z in CONTROLS + ("mlp_full", "xgb_full")],
    "no_labels": [(a, z) for a in ("slope", "fos_cal") for z in ("xgb_full", "physics_gnn")],
    "combiner": [("hybrid", "mean")],
    "unbounded": [("physics_gnn", "physics_gnn_unbounded")],  # exploratory (S25b): bounded vs unbounded conductivity
}


def boot(tt, sc, draws, rng):
    y = (tt.fwd2023 > 0).to_numpy(float)
    pts, a = tt.fwd2023_points.to_numpy(float), tt.area_ha.to_numpy()
    R = {m: C.Ranked(s) for m, s in sc.items()}
    b = {m: {k: np.full(draws, np.nan) for k in ("auc", "sr_auc", "cap10")} for m in sc}
    for b0 in range(0, draws, 100):
        W = C.cluster_weights(tt.hybas.to_numpy(), min(100, draws - b0), rng)
        ok = (W * y).sum(1) > 0
        for m in sc:
            v = C.metrics(R[m], W, y, pts, a)
            for k in b[m]:
                b[m][k][b0:b0 + len(W)] = np.where(ok, v[k], np.nan)
    pm = {m: {k: float(v[0]) for k, v in C.metrics(R[m], np.ones((1, len(tt))), y, pts, a).items()} for m in sc}
    return pm, b


def compare(pm, b, fam, name):
    rows = []
    for k in ("auc", "sr_auc"):
        part = []
        for x, z in fam:
            if x in b and z in b:
                dv = b[x][k] - b[z][k]
                part.append({"family": name, "metric": k, "a": x, "b": z, "diff": pm[x][k] - pm[z][k], "lo": np.nanquantile(dv, .025),
                             "hi": np.nanquantile(dv, .975), "p": C.boot_p(dv)})
        part = pd.DataFrame(part)
        part["p_holm"] = C.holm(part.p.to_numpy())
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def main(draws):
    run = Run("S23", "storm_controls")
    d = D.load("r1")
    t, sc = all_scores(d)
    ran = {}
    for m in CONTROLS + ("physics_gnn_unbounded",):
        # S25b (Dec 2026): full 60-evaluation search on 'all' (tag stormfull) replaces the S23 no-search controls
        # (tag stormctl, kept in results/tables/forward_controls*_nosearch_S23.csv)
        f = sorted(glob.glob(str(ROOT / "runs" / f"*_S16_tune_{m}_full_all_woa_stormfull")))
        if not f and m != "physics_gnn_unbounded":
            f = sorted(glob.glob(str(ROOT / "runs" / f"*_S16_tune_{m}_full_all_woa_stormctl")))
        f = [x for x in f if glob.glob(x + "/predictions.parquet")]
        if f:
            L, _ = H.member_mean(f[-1] + "/predictions.parquet", False)
            sc[m] = L.reindex(t.node).to_numpy()
            assert np.isfinite(sc[m]).all(), f"{m}: missing hill nodes"
            ran[m] = f[-1].split("/")[-1]
    print("controls scored:", list(ran))
    keep = (t.positive == 0).to_numpy()
    tt = t[keep].reset_index(drop=True)
    use = [m for m in ("fos_cal", "slope", "physics_gnn", "mean", "nn_logistic", "hybrid", "mlp_full", "xgb_full", *ran)]
    pm, b = boot(tt, {m: sc[m][keep] for m in use}, draws, np.random.default_rng(16))
    res = pd.DataFrame([{"model": m, **pm[m], **{f"{k}_{q}": np.nanquantile(b[m][k], p) for k in b[m] for q, p in (("lo", .025), ("hi", .975))},
                         "search": ("params of best inner fold, no search" if ran.get(m, "").endswith("stormctl") else "full") if m in ran else "full"} for m in use]).sort_values("auc", ascending=False)
    cmp = [compare(pm, b, fam, n) for n, fam in FAMILIES.items()]
    i = (tt.district == "Bandarban").to_numpy()
    tb = tt[i].reset_index(drop=True)
    ub = ["physics_gnn", "xgb_full", "mlp_full", *[m for m in ran if m in CONTROLS]]  # pre-specified family: controls only
    pb, bb = boot(tb, {m: sc[m][keep][i] for m in ub}, draws, np.random.default_rng(17))
    cmp.append(compare(pb, bb, [("physics_gnn", z) for z in ub[1:]], "bandarban"))
    cmp = pd.concat(cmp, ignore_index=True)
    res.to_csv(T / "forward_controls.csv", index=False)
    cmp.to_csv(T / "forward_controls_comparisons.csv", index=False)
    for n, df in (("forward_controls", res), ("forward_controls_comparisons", cmp)):
        df.to_csv(run.dir / f"{n}.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["model", "auc", "auc_lo", "auc_hi", "sr_auc", "cap10", "search"]].round(3).to_string(index=False))
    print(cmp.round(4).to_string(index=False))
    today = date.today().isoformat()
    log = [{"quantity": f"storm_control_auc_{r.model}", "value": r.auc, "ci_low": r.auc_lo, "ci_high": r.auc_hi, "run_id": run.id,
            "source_file": "results/tables/forward_controls.csv", "task_id": "A01", "date": today}
           for r in res.itertuples() if r.model in ran]
    log += [{"quantity": f"storm_{r.family}_{r.metric}_{r.a}_minus_{r.b}", "value": r.diff, "ci_low": r.lo, "ci_high": r.hi, "run_id": run.id,
             "source_file": "results/tables/forward_controls_comparisons.csv", "task_id": "A01", "date": today} for r in cmp.itertuples()]
    log += [{"quantity": f"storm_{r.family}_{r.metric}_{r.a}_minus_{r.b}_p_holm", "value": r.p_holm, "run_id": run.id,
             "source_file": "results/tables/forward_controls_comparisons.csv", "task_id": "A01", "date": today} for r in cmp.itertuples()]
    rd = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet", columns=["node", "dist_roads_mean"]).set_index("node").dist_roads_mean
    r = rd.reindex(t.node).to_numpy()
    for n, i in (("hill", np.ones(len(t), bool)), ("train", (t.positive > 0).to_numpy()), ("storm", keep & (t.fwd2023 > 0).to_numpy())):
        log.append({"quantity": f"dist_roads_median_{n}_nodes_m", "value": float(np.nanmedian(r[i])), "run_id": run.id,
                    "source_file": "data/processed/graph_r1/features.parquet", "task_id": "A01", "date": today})
        print(f"median distance to roads, {n} nodes: {log[-1]['value']:.0f} m ({int(i.sum())})")
    f = ROOT / "results/results_log.csv"
    old, new = pd.read_csv(f), pd.DataFrame(log)
    pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    run.finish({"controls": list(ran)}, f"storm controls scored: {list(ran)}", "A01")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    main(ap.parse_args().draws)
