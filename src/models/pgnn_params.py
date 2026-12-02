"""S15 (R10): learned strength and depth of the physics GNN. Refits the outer members of a unit with the stage-3 search's
best settings (runs/*_S12_tune_physics_gnn_full_<u>_woa/best.json; same seeds) and keeps, for every outer test node and
member, the learned c' (+ root cohesion), phi' and z with the calibrated ranges they are bounded to.
Writes runs/<id>/aux.parquet (node x member) and predictions.parquet (outer part) per unit. 'summary' pools the cv units
and writes, per dominant formation, where the learned values sit in their ranges (results/tables/pgnn_params_by_formation.csv).

  python -m src.models.pgnn_params --units cv0 ... cv4 [--members 10] [--smoke]
  python -m src.models.pgnn_params --summary
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.common.runs import ROOT, Run
from src.models import pgnn
from src.models.pgnn_oof import best_params


def main(units, members, smoke):
    b = os.environ.get("PGNN_BUNDLE")
    P = pgnn.Problem.load(b) if b else pgnn.Problem("r1")
    for u in units:
        params, src = best_params(u)
        run = Run("S15", f"pgnn_params_{u}", smoke=smoke)
        t0 = time.time()
        aux = []
        pr, dg = pgnn.final(P, params, u, members=1 if smoke else members, parts="outer", epochs=2 if smoke else 60, aux_out=aux)
        aux = pd.concat(aux, ignore_index=True)
        pr.to_parquet(run.dir / "predictions.parquet", index=False)
        aux.to_parquet(run.dir / "aux.parquet", index=False)
        json.dump({"unit": u, "params_from": src, "params": params, "members": members}, open(run.dir / "best.json", "w"),
                  indent=1, default=float)
        inside = {a: float(((aux[a] >= aux[f"{a}_lo"] - 1e-4) & (aux[a] <= aux[f"{a}_hi"] + 1e-4)).mean()) for a in ("c", "phi", "z")}
        run.finish({"unit": u, "rows": len(aux), "finite": bool(np.isfinite(aux[["c", "phi", "z"]]).all().all()), "inside": inside},
                   f"physics GNN learned c/phi/z {u}: median c {aux.c.median():.1f} kPa, phi {aux.phi.median():.1f} deg, "
                   f"z {aux.z.median():.2f} m, {time.time() - t0:.0f} s", "R10")


def summary():
    """Position of each learned c', phi', z in its calibrated range (0 = lower bound, 1 = upper), pooled over the cv units
    and members, by the node's dominant formation; 'weakest' = c' and phi' at the lower and z at the upper bound."""
    from src.physics.calibrate import ST, TABLES
    run = Run("S15", "pgnn_params_summary")
    fs = sorted((ROOT / "runs").glob("*_S15_pgnn_params_cv?/aux.parquet"))
    a = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    for p in ("c", "phi", "z"):
        r = a[f"{p}_hi"] - a[f"{p}_lo"]
        a[f"{p}_pos"] = ((a[p] - a[f"{p}_lo"]) / r.where(r > 0)).clip(0, 1)
    a["weakest"] = (a.c_pos < 0.01) & (a.phi_pos < 0.01) & (a.z_pos > 0.99)
    gc = [f"geology_{i}_frac" for i in range(1, 11)]
    f = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet", columns=["node"] + gc).drop_duplicates("node")
    f["formation"] = ST.unit.reindex(f[gc].to_numpy().argmax(1) + 1).to_numpy()
    a = a.merge(f[["node", "formation"]], on="node", how="left")
    lo, hi = (lambda s: (s < 0.01).mean()), (lambda s: (s > 0.99).mean())
    agg = {"rows": ("node", "size"), "nodes": ("node", "nunique")}
    for p in ("c", "phi", "z"):
        agg |= {f"{p}_median": (p, "median"), f"{p}_range_lo": (f"{p}_lo", "median"), f"{p}_range_hi": (f"{p}_hi", "median"),
                f"{p}_pos_mean": (f"{p}_pos", "mean"), f"{p}_at_lower": (f"{p}_pos", lo), f"{p}_at_upper": (f"{p}_pos", hi)}
    agg["weakest_corner"] = ("weakest", "mean")
    t = pd.concat([a.groupby("formation").agg(**agg).sort_values("rows", ascending=False),
                   a.assign(formation="All").groupby("formation").agg(**agg)])
    t.round(4).to_csv(TABLES / "pgnn_params_by_formation.csv")
    al = t.loc["All"]
    run.finish({"units": [f.parent.name for f in fs], "rows": len(a), "weakest_corner": float(al.weakest_corner)},
               f"physics GNN learned parameters, {len(fs)} cv units: c' at lower bound {al.c_at_lower:.2f}, phi' at lower "
               f"{al.phi_at_lower:.2f}, z at upper {al.z_at_upper:.2f}, all three at the weakest corner {al.weakest_corner:.2f} "
               f"(by formation {t.weakest_corner.drop('All').min():.2f}-{t.weakest_corner.drop('All').max():.2f})", "R10")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", default=[f"cv{i}" for i in range(5)])
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    summary() if a.summary else main(a.units, a.members, a.smoke)
