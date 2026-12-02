"""S14 (R03): refit the physics GNN's inner out-of-fold members with the inner calibrations, so the hybrid's GNN expert
is out-of-fold for every training node: inner fold v of outer unit u is scored by members trained without u and v,
whose strength ranges come from a calibration fitted without u and v (calibrate --splits inner). Settings are the
stage-3 search's best (runs/*_S12_tune_physics_gnn_full_<u>_woa/best.json); the outer members are kept from there.
Writes runs/<id>/predictions.parquet (parts inner0-inner3) and diagnostics.csv per unit.

  python -m src.models.pgnn_oof --units cv0 cv1 ... [--members 10] [--smoke]
"""
import argparse
import glob
import json
import os
import time

from src.common.runs import ROOT, Run
from src.models import data as D
from src.models import pgnn


def best_params(u):
    fs = sorted(glob.glob(str(ROOT / f"runs/*_S12_tune_physics_gnn_full_{u}_woa/best.json")))
    assert len(fs) == 1, f"{u}: expected one stage-3 physics GNN run, found {len(fs)}"
    return json.load(open(fs[0]))["best"], fs[0]


def main(units, members, smoke):
    b = os.environ.get("PGNN_BUNDLE")
    P = pgnn.Problem.load(b) if b else pgnn.Problem("r1")
    for u in units:
        params, src = best_params(u)
        run = Run("S14", f"pgnn_inner_oof_{u}", smoke=smoke)
        t0 = time.time()
        pr, dg = pgnn.final(P, params, u, members=1 if smoke else members, inner_oof=True, parts="inner",
                            epochs=2 if smoke else 60)
        pr.to_parquet(run.dir / "predictions.parquet", index=False)
        dg.to_csv(run.dir / "diagnostics.csv", index=False)
        json.dump({"unit": u, "params_from": src, "params": params, "calib_tags": D.inner_tags(u), "members": members},
                  open(run.dir / "best.json", "w"), indent=1, default=float)
        run.finish({"unit": u, "rows": len(pr), "finite": bool(dg.finite.all())},
                   f"physics GNN inner OOF {u}: {pr.node.nunique()} nodes x {pr.member.nunique()} members, "
                   f"inner calibrations {','.join(D.inner_tags(u))}, {time.time() - t0:.0f} s", "R03")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", default=[f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)])
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.units, a.members, a.smoke)
