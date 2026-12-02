"""Builds the compact physics-GNN bundle a pod loads with PGNN_BUNDLE (no rasters, no yearly tables).

  python -m pod.make_bundle [--key r1] [--likelihood completeness]
"""
import argparse

from src.common.runs import ROOT
from src.models import pgnn

ap = argparse.ArgumentParser()
ap.add_argument("--key", default="r1")
ap.add_argument("--likelihood", default="completeness")
a = ap.parse_args()
out = ROOT / f"data/processed/graph_{a.key}/pgnn_bundle_{a.likelihood}.npz"
pgnn.Problem(a.key, a.likelihood).save(out)
print("bundle", out, out.stat().st_size // 2**20, "MB")
