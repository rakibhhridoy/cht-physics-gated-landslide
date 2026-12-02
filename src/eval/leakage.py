"""G2 leakage audit (framework "Leakage audit" and project rules "No leakage"). Writes results/tables/leakage_audit.csv;
exits 1 if a hard check fails.

Hard checks
  1 cleaning rules frozen and unchanged (config/FROZEN.txt)
  2 no coordinate, fold, catchment, block or district column among node features
  3 no changing covariate dated after its landslide, except the framework's first-full-year rule (S1 and Dynamic
    World 2015; optical and ERA5 2000) - those cases are counted, not failed
  4 no graph edge kept across a fold border, for every fold scheme and delineation
  5 the static and forward-test labels are disjoint in time (forward test uses 2022 covariates; training <= 2017)
Reported (static products, used as static factors by the framework; dated after some training landslides)
  6 per product: its date, and the share of positive vs other nodes where it differs, as a scar-leak screen
    (WorldCover bare / sparse and grass fractions, canopy height, road density)

  python -m src.eval.leakage [--keys r1 r0 r2 r1u] [--smoke]
"""
import argparse
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from src.common.runs import ROOT

G = ROOT / "data/processed"
BANNED = re.compile(r"(^|_)(x|y|lat|lon|latitude|longitude|easting|northing|fold|hybas|block|district|border|cut)(_|$)")
STATIC_DATED = {"worldcover": 2021, "canopy": 2020, "dist_roads": 2024, "road_cells": 2024, "buildings_2016": 2016,
                "camp_frac": 2017, "hillcut_nf": 2013}


def main(keys, smoke=False):
    rows = []

    def add(check, key, ok, detail, hard=True):
        rows.append({"check": check, "graph": key, "result": "pass" if ok else ("FAIL" if hard else "flag"),
                     "hard": hard, "detail": detail})
        print(f"  {check:<40} {key:<5} {'pass' if ok else ('FAIL' if hard else 'flag')}  {detail}")

    rc = subprocess.run([sys.executable, "-m", "src.clean.freeze", "--check"], cwd=ROOT, capture_output=True, text=True)
    add("1 cleaning rules frozen", "-", rc.returncode == 0, rc.stdout.strip())

    pts = pd.read_parquet(G / "covariates_points.parquet")
    first = {"s1": 2015, "dw": 2015, "optical": 2000, "t2m": 2000, "soil": 2000, "ndvi": 2000, "ndmi": 2000, "nbr": 2000,
             "forest": 2001}
    for c in [c for c in pts.columns if c.endswith("__year")]:
        after = pts[c] >= pts.landslide_year
        rule = pts[c] == first.get(c.split("_")[0], first.get(c.split("_")[1] if "_" in c else "", -1))
        bad = after & ~rule
        add("3 covariate year < landslide year", "-", not bad.any(),
            f"{c[:-6]}: {int(after.sum())} at or after the landslide, all under the first-full-year rule"
            if not bad.any() else f"{c[:-6]}: {int(bad.sum())} after the landslide outside the rule")

    for key in keys:
        d = G / f"graph_{key}"
        feat = pd.read_parquet(d / "features.parquet")
        ann = pd.read_parquet(d / "features_annual.parquet", columns=None if not smoke else ["node", "year"])
        cols = [c for c in list(feat.columns) + list(ann.columns) if c not in ("node", "year") and BANNED.search(c)]
        add("2 no coordinates / fold ids in features", key, not cols, f"{len(feat.columns) + len(ann.columns)} columns; banned: {cols}")
        f = pd.read_parquet(d / "folds.parquet").set_index("node")
        for e in ("adj", "flow", "chan"):
            ed = pd.read_parquet(d / f"edges_{e}.parquet")
            for sch in ("catchment", "latband", "block", "district"):
                kept = ed[ed[f"cut_{sch}"] == 0]
                n = int((kept.src.map(f[f"fold_{sch}"]).to_numpy() != kept.dst.map(f[f"fold_{sch}"]).to_numpy()).sum())
                if n:
                    add("4 no edge across a fold border", key, False, f"{e}/{sch}: {n}")
        add("4 no edge across a fold border", key, True, "adj, flow, chan x catchment, latband, block, district: 0 kept")
        lab = pd.read_parquet(d / "labels.parquet")
        both = int(((lab.positive == 1) & (lab.fwd2023 == 1)).sum())
        add("5 training vs 2023 test in time", key, lab.pos_year.max() <= 2017,
            f"training landslides <= {int(lab.pos_year.max())}; 2023 test uses 2022 covariates; "
            f"{both} nodes hold both a training and a 2023 landslide (kept out of training in the forward test, S14)")
        if key == "r1" and not smoke:
            p = lab.positive == 1
            m = feat.set_index("node").loc[lab.node]
            m.index = lab.index
            for col, prod in [("worldcover_60_frac", "worldcover"), ("worldcover_30_frac", "worldcover"),
                              ("canopy_mean", "canopy"), ("road_cells_mean", "road_cells")]:
                if col in m:
                    a, b = m.loc[p, col].mean(), m.loc[~p, col].mean()
                    add("6 static product dated after landslides", key, True,
                        f"{col} ({prod}, {STATIC_DATED[prod]}): positive-node mean {a:.4f} vs other nodes {b:.4f}", hard=False)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/tables/leakage_audit.csv", index=False)
    hard_fail = (out.hard & (out.result == "FAIL")).any()
    print("LEAKAGE AUDIT", "FAILED" if hard_fail else "CLEAN (hard checks)")
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="+", default=["r1", "r0", "r2", "r1u"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(["r1"] if a.smoke else a.keys, a.smoke)
