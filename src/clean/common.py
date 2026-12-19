"""Shared paths, grid helpers and the cleaning ledger for src/clean/."""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import yaml

ROOT = Path(__file__).resolve().parents[2]
E = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data")  # earlier project, read-only
CFG = yaml.safe_load(open(ROOT / "config/cleaning.yaml"))
GRID = json.load(open(ROOT / "data/processed/grid.json"))
INTERIM = ROOT / "data/interim/clean"
TABLES = ROOT / "results/tables"
LEDGER = TABLES / "cleaning_ledger.csv"
LEDGER_COLS = ["region", "part", "step", "source", "records_in", "records_out", "reason"]


def read(path, window=None):
    with rasterio.open(path) as s:
        a = s.read(1, window=window)
        return a, s.nodata


def rowcol(x, y):
    """Grid row/col of UTM 46N coordinates (no bounds check)."""
    c = np.floor((np.asarray(x) - GRID["xmin"]) / GRID["res"]).astype(int)
    r = np.floor((GRID["ymax"] - np.asarray(y)) / GRID["res"]).astype(int)
    return r, c


def cell_xy(r, c):
    return GRID["xmin"] + (np.asarray(c) + 0.5) * GRID["res"], GRID["ymax"] - (np.asarray(r) + 0.5) * GRID["res"]


class Ledger:
    def __init__(self, part, region="chittagong"):
        self.part, self.region, self.rows = part, region, []

    def add(self, step, source, n_in, n_out, reason):
        self.rows.append([self.region, self.part, step, source, int(n_in), int(n_out), reason])
        print(f"  {step:<28} {source:<16} {n_in:>6} -> {n_out:>6}  {reason}")

    def write(self):
        """Replace this part's rows in the ledger, keep the other parts."""
        TABLES.mkdir(parents=True, exist_ok=True)
        keep = []
        if LEDGER.exists():
            with open(LEDGER) as f:
                keep = [r for r in csv.reader(f)][1:]
            keep = [r for r in keep if not (r[0] == self.region and r[1] == self.part)]
        with open(LEDGER, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(LEDGER_COLS)
            rows = keep + self.rows
            order = {"inventory": 0, "rasters": 1, "rain": 2}
            last = [r for r in rows if r[2] == "cleaned total"]  # inventory in at the top, cleaned count at the bottom
            rows = sorted((r for r in rows if r not in last), key=lambda r: (r[0], order.get(r[1], 9)))
            w.writerows(rows + last)
