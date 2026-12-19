"""Shared model data (S10-S14): node table, labels, folds, physics, node features for each node's covariate year,
physics-guided negatives (framework "Physics-guided sampling and loss", module 4) and inner catchment folds.

Covariate year. A landslide node takes the calendar year before its (earliest) landslide; every other node takes the
year of a randomly paired landslide (seeded, fixed per run), then minus one; years are clamped to the record starts
as in S06. Evaluation scores every hill node of the held-out area with these years.

Negatives (training only; never used to score). Pool = hill nodes of the training area that hold no landslide, are not
within 20 m of an initiation point and have median FoS under the design recharge >= tau = 1.5 (1.2 in a slope class
that cannot otherwise be filled; no filter above 40 deg where no node reaches 1.2, as in the earlier run). Half from
nodes 1-2 adjacency hops from a training landslide node, half from the rest; slope histogram (5 deg bins of the node
P90 slope) matched to the positives per district; 1:2; a fresh draw per member seed.

Inner folds. Inside outer catchment fold f, the inner folds are the other four outer folds' catchments.
"""
from functools import lru_cache

import os
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import scipy.sparse as sp
import yaml

from src.clean.common import E, ROOT, rowcol

G = ROOT / "data/processed"
BINS = np.arange(0, 95, 5)
CFG = yaml.safe_load(open(ROOT / "config/models.yaml"))
SAMP = CFG["sampling"]


@lru_cache(maxsize=4)
def load(key="r1", seed=0):
    g = G / f"graph_{key}"
    d = (pd.read_parquet(g / "nodes.parquet")
         .merge(pd.read_parquet(g / "labels.parquet"), on="node")
         .merge(pd.read_parquet(g / "folds.parquet").drop(columns=["district"]), on="node")
         .merge(pd.read_parquet(g / "physics.parquet"), on="node"))
    f = pd.read_parquet(g / "features.parquet")
    d = d.merge(f[["node", "slope_p90", "worldcover_80_frac"]], on="node")
    d["hill"] = (d.slope_p90 >= 5) & (d.worldcover_80_frac < 0.5)
    rng = np.random.default_rng(seed)
    pyears = d.loc[d.positive == 1, "pos_year"].dropna().to_numpy()
    yr = d.pos_year.to_numpy(float).copy()
    miss = np.isnan(yr)
    yr[miss] = rng.choice(pyears, miss.sum())
    d["event_year"] = yr
    d["cov_year"] = np.clip(yr - 1, 2000, 2016)
    return d


def edges(key="r1"):
    g = G / f"graph_{key}"
    return {e: pd.read_parquet(g / f"edges_{e}.parquet") for e in ("adj", "flow", "chan")}


def features(key, d, cols_static=None, cols_annual=None):
    """Node feature matrix: static node features + annual features of each node's covariate year."""
    g = G / f"graph_{key}"
    fs = pd.read_parquet(g / "features.parquet", columns=None if cols_static is None else ["node"] + cols_static)
    out = d[["node", "cov_year"]].merge(fs, on="node", how="left")
    ann = pd.read_parquet(g / "features_annual.parquet", columns=None if cols_annual is None else ["node", "year"] + cols_annual)
    ann = ann.rename(columns={"year": "cov_year"})
    out = out.merge(ann, on=["node", "cov_year"], how="left")
    return out.drop(columns=["cov_year"]).set_index("node").loc[d.node].reset_index()


def full_stack_columns(key="r1"):
    fl = pd.read_csv(ROOT / "results/tables/factor_list.csv")
    keep = fl[fl.in_full_stack & (fl.group != "not used")].factor.tolist()
    fs = pd.read_parquet(G / f"graph_{key}/features.parquet").columns
    an = pd.read_parquet(G / f"graph_{key}/features_annual.parquet").columns
    st = [c for c in fs if any(c.startswith(k + "_") for k in keep) and not c.endswith("_missing")]
    st += [c for c in fs if c.startswith(("geology_", "worldcover_")) and c.endswith("_frac")]
    at = [c for c in an if any(c.startswith(k + "_") for k in keep) and c.endswith(("_mean", "_sd", "_p90", "_frac"))]
    return sorted(set(st)), sorted(set(at))


def baseline16_columns(key="r1"):
    b16 = CFG["baseline16"]
    fs = pd.read_parquet(G / f"graph_{key}/features.parquet").columns
    an = pd.read_parquet(G / f"graph_{key}/features_annual.parquet").columns
    st = [c for c in fs if any(c == f"{k}_{s}" for k in b16 for s in ("mean", "sd", "p90"))]
    at = [c for c in an if any(c == f"{k}_{s}" for k in b16 for s in ("mean", "sd", "p90"))]
    return st, at


@lru_cache(maxsize=4)
def _excluded_20m(key):
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    inv = inv[(inv.source == "rabby_li_2020") & (inv.role == "static")]  # training-period initiation points only
    with rasterio.open(E / "interim/graph" / ("units_r1.tif" if key == "r1u" else f"nodes_{key}.tif")) as s:
        arr = s.read(1)
    ex = set()
    for dx in (-20, 0, 20):
        for dy in (-20, 0, 20):
            r, c = rowcol(inv.geometry.x.to_numpy() + dx, inv.geometry.y.to_numpy() + dy)
            r, c = np.clip(r, 0, arr.shape[0] - 1), np.clip(c, 0, arr.shape[1] - 1)
            ex |= set(arr[r, c].tolist())
    return frozenset(ex)


@lru_cache(maxsize=4)
def _adjacency(key, n):
    e = pd.read_parquet(G / f"graph_{key}/edges_adj.parquet", columns=["src", "dst"])
    A = sp.coo_matrix((np.ones(len(e), np.int8), (e.src.values, e.dst.values)), shape=(n, n)).tocsr()
    return ((A + A.T) > 0).astype(np.int8)


def negatives(key, d, train_mask, seed, ratio=2):
    """Physics-guided negatives inside the training area. Returns node ids and a log of slope classes.
    NEG_MODE=random (environment; rerun R5, Dec 2026): `ratio` x positives drawn uniformly from the same pool (hill,
    non-landslide, outside the 20 m exclusion), with no factor-of-safety filter, slope matching or ring split."""
    rng = np.random.default_rng(seed)
    if os.environ.get("NEG_MODE") == "random":
        ex = _excluded_20m(key)
        pool = np.flatnonzero((train_mask & d.hill & (d.positive == 0) & ~d.node.isin(ex)).to_numpy())
        need = ratio * int((train_mask & (d.positive == 1)).sum())
        idx = rng.choice(pool, need, replace=False)
        return d.node.to_numpy()[idx], pd.DataFrame([{"mode": "random", "positives": need // ratio, "need": need, "pool": len(pool)}])
    n = int(d.node.max()) + 1
    A = _adjacency(key, n)
    pos = np.zeros(n, np.int8)
    tr_pos = d.node[train_mask & (d.positive == 1)].to_numpy()
    pos[tr_pos] = 1
    h1 = A @ pos > 0
    h2 = A @ h1.astype(np.int8) > 0
    ring = (h1 | h2)[d.node.to_numpy()] & (d.positive.to_numpy() == 0)
    sbin = np.digitize(d.slope_p90.fillna(0).to_numpy(), BINS) - 1
    ex = _excluded_20m(key)
    pool_m = (train_mask & d.hill & (d.positive == 0) & ~d.node.isin(ex) & d.fos_design.notna()).to_numpy()
    picks, log = [], []
    P = d[train_mask & (d.positive == 1)]
    for (dist, sb), grp in P.groupby([P.district, sbin[P.index]]):
        need = ratio * len(grp)
        cm = pool_m & (d.district.to_numpy() == dist) & (sbin == sb)
        if BINS[sb] >= 40:
            ok, tau = cm, "none (>40 deg)"
        else:
            ok, tau = cm & (d.fos_design.to_numpy() >= SAMP["tau"]), SAMP["tau"]
            if ok.sum() < need:
                ok, tau = cm & (d.fos_design.to_numpy() >= SAMP["tau_steepest_class"]), SAMP["tau_steepest_class"]
        ri, re_ = np.flatnonzero(ok & ring), np.flatnonzero(ok & ~ring)
        n_ring = min(len(ri), need // 2)
        n_rest = min(len(re_), need - n_ring)
        n_ring = min(len(ri), need - n_rest)
        sel = np.r_[rng.choice(ri, n_ring, replace=False) if n_ring else [], rng.choice(re_, n_rest, replace=False) if n_rest else []]
        picks.append(sel.astype(int))
        log.append({"district": dist, "slope_bin": int(BINS[sb]), "positives": len(grp), "need": need,
                    "after_filter": int(ok.sum()), "tau": tau, "ring": n_ring, "rest": n_rest})
    idx = np.concatenate(picks)
    return d.node.to_numpy()[idx], pd.DataFrame(log)


def training_set(key, d, train_mask, seed):
    """Node ids and labels (1 = landslide, 0 = physics-guided negative) for one member."""
    neg, log = negatives(key, d, train_mask, seed)
    pos = d.node[train_mask & (d.positive == 1)].to_numpy()
    return np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))], log


SCHEME = {"cv": ("fold_catchment", "border_catchment"), "lodo": ("fold_district", "border_district"),
          "blk": ("fold_block", "border_block"),  # blk: 10 folds of 5 km blocks, comparability runs only (S15, R12)
          "all": ("fold_catchment", "border_catchment")}  # all: every node trains, inner = catchment folds (S16)
NFOLD = {"cv": 5, "lodo": 5, "blk": 10, "all": 5}
ALL_FOLD = 5  # 'all' has no outer fold; 5 is no catchment fold id, so no node is held out


def unit(u):
    """Outer unit name -> (fold column, border column, fold id): 'cv3' = catchment fold 3, 'lodo1' = withheld district 1,
    'blk7' = 5 km block fold 7, 'all' = no outer fold (S16 forward, frozen and temporal tests: every node trains,
    every hill node is scored, inner folds = the 5 catchment folds). A bare int is a catchment fold (the S10 pilots)."""
    if str(u) == "all":
        return (*SCHEME["all"], ALL_FOLD)
    if isinstance(u, (int, np.integer)) or str(u).isdigit():
        return (*SCHEME["cv"], int(u))
    s = str(u).rstrip("0123456789")
    return (*SCHEME[s], int(str(u)[len(s):]))


def scheme(u):
    if str(u) == "all":
        return "all"
    fc = unit(u)[0]
    return next(k for k, v in SCHEME.items() if v[0] == fc)


def tag(u):
    """Canonical unit name, also the calibration split fitted without that unit ('cv0', 'lodo2', 'blk7', 'all')."""
    if str(u) == "all":
        return "all"
    return scheme(u) + str(unit(u)[2])


def outer_split(d, u):
    """(train_mask, test_mask, held_mask) of outer unit u; test = hill nodes off the border, held = the whole unit."""
    if scheme(u) == "all":  # no border: nothing is held out
        n = len(d)
        return np.ones(n, bool), d.hill.to_numpy().copy(), np.zeros(n, bool)
    fc, bc, f = unit(u)
    fold, ok = d[fc].to_numpy(), d[bc].to_numpy() == 0
    held = fold == f
    return ~held & ok, held & d.hill.to_numpy() & ok, held


def inner_tags(outer):
    """Calibration split of each inner fold of `outer`, in inner_splits order: fitted without the outer unit and that
    inner unit ('cv0i1'), so out-of-fold predictions for the hybrid never use a calibration that saw their labels (S14).
    'all': the catchment-fold calibrations ('cv0' ... 'cv4', each fitted without that fold only)."""
    if scheme(outer) == "all":
        return [f"cv{v}" for v in range(NFOLD["all"])]
    _, _, o = unit(outer)
    return [f"{tag(outer)}i{v}" for v in sorted(set(range(NFOLD[scheme(outer)])) - {o})]


def inner_splits(d, outer):
    """(train_mask, val_mask, held_mask) for the inner folds of outer unit `outer`: the other units of the same
    scheme (four; nine for blocks) (catchment folds inside a catchment fold, districts inside a withheld district); val = hill nodes.
    held = outer unit + inner validation unit (edges across it are cut)."""
    fc, bc, o = unit(outer)
    f = d[fc].to_numpy()
    ok = d[bc].to_numpy() == 0  # inductive: nodes one hop from a fold border neither train nor score
    out = []
    for v in sorted(set(range(NFOLD[scheme(outer)])) - {o}):
        out.append(((f != o) & (f != v) & ok, (f == v) & d.hill.to_numpy() & ok, (f == o) | (f == v)))
    return out
