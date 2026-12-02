"""Cell models scored on nodes (ladder rungs B1, B2, X; framework: cell-based models are scored by the 90th percentile
of their cell probabilities within each node).

Cache (built once per delineation and year-assignment seed, data/interim/cells_<key>/): every 30 m cell of a hill node,
sorted by node, with the factor values of its node's covariate year (src/models/data.py). Values outside physical
ranges and Sentinel-1 layover / shadow cells are missing (S05 rules); missing cell values are filled with the training
median of each fit. Two input sets: 'full' (the screened full stack: continuous factors, geology and land-cover
one-hot) and 'b16' (the 16 baseline covariates).

Training cells for one member: the initiation cell of each training landslide point, and two random cells from the
member's physics-guided negative nodes per positive cell (1:2). Scoring: every cell of every hill node in the
evaluation area, P90 per node.

  python -m src.models.cells --build [--key r1]        build the cache
  python -m src.models.cells --smoke
"""
import argparse
import json
import os
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.clean.common import CFG as CLEAN, E, ROOT, rowcol
from src.features.factors import ANNUAL, GEE, I, RANGE_KEY, RANGES, SCALE, STATIC
from src.models import data as D

CACHE = ROOT / "data/interim"
B16_STATIC = ["elevation", "slope", "aspect_sin", "aspect_cos", "plan_curv", "prof_curv", "relief_300m", "twi"]
B16_ANNUAL = ["t2m_annual", "soil_water_l1_annual", "ndvi_annual", "ndmi_annual", "nbr_annual", "s1_vv_annual",
              "s1_vh_annual", "dw_tree_prob_annual"]
LOG = {"sca", "spi", "dist_drainage", "dist_roads", "dist_faults"}


def columns():
    fl = pd.read_csv(ROOT / "results/tables/factor_list.csv")
    keep = fl[fl.in_full_stack].factor.tolist()
    full_s = [k for k in keep if k in STATIC and STATIC[k][3] == "continuous"]
    full_a = [k for k in keep if k in ANNUAL]
    return full_s, full_a


def _read(path, band, key=None, scale=1.0):
    with rasterio.open(path) as s:
        a = s.read(band).astype("float32")
        nd = s.nodata
    if nd is not None:
        a[a == nd] = np.nan
    a *= scale
    lim = RANGES.get(key) if key else None
    if lim:
        sc = scale if key and key.startswith("gee/") and "era5" not in key else 1
        a[(a < float(lim[0]) * sc) | (a > float(lim[1]) * sc)] = np.nan
    return a


def build(key="r1", seed=0):
    t0 = time.time()
    out = CACHE / f"cells_{key}"
    out.mkdir(parents=True, exist_ok=True)
    d = D.load(key, seed)
    with rasterio.open(E / "interim/graph" / ("units_r1.tif" if key == "r1u" else f"nodes_{key}.tif")) as s:
        ids = s.read(1)
    hill_nodes = np.zeros(int(d.node.max()) + 1, bool)
    hill_nodes[d.node[d.hill]] = True
    flat = np.flatnonzero((ids.ravel() >= 0) & hill_nodes[np.clip(ids.ravel(), 0, None)])
    node = ids.ravel()[flat]
    o = np.argsort(node, kind="stable")
    flat, node = flat[o], node[o]
    del ids
    np.save(out / "flat.npy", flat)
    np.save(out / "node.npy", node.astype(np.int32))
    full_s, full_a = columns()
    names = sorted(set(full_s + B16_STATIC)) + sorted(set(full_a + B16_ANNUAL))
    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype="float32", shape=(len(flat), len(names) + 20))
    j = 0
    for k in sorted(set(full_s + B16_STATIC)):
        grp, p, b, *_ = STATIC[k]
        v = _read(p, b, RANGE_KEY.get(k)).ravel()[flat]
        X[:, j] = np.log10(np.clip(v, 1e-3, None)) if k in LOG else v
        j += 1
        print("  static", k, flush=True)
    yr_node = pd.Series(d.cov_year.to_numpy(), index=d.node).reindex(np.arange(int(d.node.max()) + 1)).to_numpy()
    cy = yr_node[node]
    with rasterio.open(ROOT / "data/interim/clean/s1_layover_shadow.tif") as s:
        s1bad = (s.read(1) == 1).ravel()[flat]
    for k in sorted(set(full_a + B16_ANNUAL)):
        prod, b, first, _ = ANNUAL[k]
        col = np.full(len(flat), np.nan, np.float32)
        if prod == "hansen":
            loss = _read(I / "hansen.tif", 2).ravel()[flat]
            col = ((loss >= 1) & (loss + 2000 <= np.maximum(cy, first))).astype("float32")
        else:
            rk = f"gee/{prod}/{['t2m', 'swvl1'][b - 1]}" if prod == "era5" else f"gee/{prod}"
            for y in np.unique(cy):
                m = cy == y
                a = _read(GEE / f"{prod}_{int(max(y, first))}.tif", b, rk, SCALE.get(prod, 1.0)).ravel()
                col[m] = a[flat[m]]
            if prod == "s1":
                col[s1bad] = np.nan
        X[:, j] = col
        j += 1
        print("  annual", k, flush=True)
    with rasterio.open(I / "geology.tif") as s:
        geo = s.read(1).ravel()[flat]
    with rasterio.open(I / "worldcover.tif") as s:
        wc = s.read(1).ravel()[flat]
    oh = [f"geo_{i}" for i in range(1, 11)] + [f"wc_{c}" for c in (10, 20, 30, 40, 50, 60, 80, 90, 95, 100)]
    for i in range(1, 11):
        X[:, j] = geo == i
        j += 1
    for c in (10, 20, 30, 40, 50, 60, 80, 90, 95, 100):
        X[:, j] = wc == c
        j += 1
    X.flush()
    full = sorted(set(full_s)) + sorted(set(full_a)) + oh
    b16 = [n for n in names if n in B16_STATIC + B16_ANNUAL]
    json.dump({"columns": names + oh, "full": full, "b16": b16, "seed": seed, "n_cells": int(len(flat))},
              open(out / "meta.json", "w"), indent=1)
    print(f"cache {out}: {len(flat):,} cells x {len(names) + 20} columns in {time.time() - t0:.0f} s")


class Cells:
    def __init__(self, key="r1"):
        c = Path(os.environ.get("CELLS_CACHE", CACHE)) / f"cells_{key}"  # Mac: internal-disk copy, so an external-drive drop cannot SIGBUS the memmap
        self.meta = json.load(open(c / "meta.json"))
        self.X = np.load(c / "X.npy", mmap_mode="r")
        self.node = np.load(c / "node.npy")
        self.flat = np.load(c / "flat.npy")
        self.key = key
        self.col = {n: i for i, n in enumerate(self.meta["columns"])}
        n = int(self.node.max()) + 2
        self.start = np.searchsorted(self.node, np.arange(n))  # cells of node k: start[k]:start[k+1]
        inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
        inv = inv[(inv.source == "rabby_li_2020") & (inv.role == "static")]
        with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
            W = s.width
        r, cc = rowcol(inv.geometry.x.to_numpy(), inv.geometry.y.to_numpy())
        lin = r.astype(np.int64) * W + cc
        o = np.argsort(self.flat)
        k = np.searchsorted(self.flat, lin, sorter=o)
        k = np.clip(k, 0, len(o) - 1)
        hit = self.flat[o[k]] == lin
        self.pos_cells = np.unique(o[k[hit]])  # cache rows of initiation cells

    def cols(self, inputs):
        return [self.col[n] for n in self.meta[inputs]]

    def train_rows(self, node_ids, labels, rng):
        pn = set(node_ids[labels == 1].tolist())
        pc = self.pos_cells[np.isin(self.node[self.pos_cells], list(pn))]
        negn = node_ids[labels == 0]
        # 2 random cells per positive cell, spread over the negative nodes
        pick_nodes = rng.choice(negn, 2 * len(pc), replace=True)
        lo, hi = self.start[pick_nodes], self.start[pick_nodes + 1]
        nc = lo + (rng.random(len(lo)) * (hi - lo)).astype(np.int64)
        return np.r_[pc, nc], np.r_[np.ones(len(pc)), np.zeros(len(nc))]

    def node_rows(self, node_ids):
        lo, hi = self.start[node_ids], self.start[node_ids + 1]
        return np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(node_ids) else np.array([], int)

    def p90(self, rows, prob):
        nd = self.node[rows]
        o = np.lexsort((prob, nd))
        nd, prob = nd[o], prob[o]
        u, st, cnt = np.unique(nd, return_index=True, return_counts=True)
        return u, prob[st + np.floor(0.9 * (cnt - 1)).astype(int)]


def make_model(name, params, seed, n_jobs=int(os.environ.get("CELLS_NJOBS", -1))):  # pod: threads per job when several run at once
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**params, tree_method="hist", n_jobs=n_jobs, random_state=seed, eval_metric="logloss")
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_features=params["max_features"],
                                      min_samples_leaf=params["min_samples_leaf"], n_jobs=n_jobs, random_state=seed)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=1 / params["l2"], max_iter=5000))
    raise ValueError(name)


def score_cache(C, inputs, score_nodes):
    """Rows and float16 values of the cells to score; fixed across a search, so read once (not per evaluation)."""
    sr = C.node_rows(score_nodes)
    cols = C.cols(inputs)
    Xs = np.empty((len(sr), len(cols)), np.float16)
    for i in range(0, len(sr), 2_000_000):
        Xs[i:i + 2_000_000] = np.asarray(C.X[sr[i:i + 2_000_000]][:, cols])
    return sr, Xs


def fit_predict(C, name, params, inputs, train_nodes, train_y, score_nodes, seed, chunk=2_000_000, cache=None):
    rng = np.random.default_rng(seed)
    rows, y = C.train_rows(train_nodes, train_y, rng)
    cols = C.cols(inputs)
    Xtr = np.asarray(C.X[np.sort(rows)][:, cols])
    y = y[np.argsort(rows)]
    med = np.nanmedian(Xtr, 0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    m = make_model(name, params, seed).fit(Xtr, y)
    sr = C.node_rows(score_nodes) if cache is None else cache[0]
    prob = np.empty(len(sr), np.float32)
    for i in range(0, len(sr), chunk):
        Xs = np.asarray(C.X[sr[i:i + chunk]][:, cols]) if cache is None else cache[1][i:i + chunk].astype(np.float32)
        Xs = np.where(np.isnan(Xs), med, Xs)
        prob[i:i + chunk] = m.predict_proba(Xs)[:, 1]
    return C.p90(sr, prob), m


def inner_objective(C, d, name, inputs, outer, seed=0):
    """Objective for the tuner: mean inner-fold AUC and Brier of the node P90 scores."""
    splits = D.inner_splits(d, outer)
    sets = []
    for tr, va, _ in splits:
        ids, y, _ = D.training_set(C.key, d, tr, seed)
        vn = d.node[va].to_numpy()
        sets.append((ids, y, vn, d.positive[va].to_numpy(), score_cache(C, inputs, vn)))

    def f(params):
        aucs, briers = [], []
        for ids, y, vn, vy, cache in sets:
            (u, s), _ = fit_predict(C, name, params, inputs, ids, y, vn, seed, cache=cache)
            lab = pd.Series(vy, index=vn).loc[u].to_numpy()
            aucs.append(roc_auc_score(lab, s))
            briers.append(brier_score_loss(lab, np.clip(s, 0, 1)))
        return float(np.mean(aucs)), float(np.mean(briers))
    return f


def final(C, d, name, inputs, params, u, members=10, inner_oof=False):
    """Tuned settings, `members` fits (seed = fresh negative draw and cell sample) on the outer training area.
    Returns node scores on the outer test nodes and, with inner_oof, out-of-fold scores on the training area from
    the inner folds (for the hybrid gate: no node is scored by a model that saw its label)."""
    tr, te, _ = D.outer_split(d, u)
    jobs = [("outer", tr, d.node[te].to_numpy())]
    if inner_oof:
        jobs += [(f"inner{k}", itr, d.node[iva].to_numpy()) for k, (itr, iva, _) in enumerate(D.inner_splits(d, u))]
    out = []
    for part, trm, sn in jobs:
        cache = score_cache(C, inputs, sn)
        for m in range(members):
            ids, y, _ = D.training_set(C.key, d, trm, m)
            # 'all' (S16): the outer part scores every hill node by design; its tests use later labels (2023 and on)
            assert (part == "outer" and D.scheme(u) == "all") or not np.isin(ids, sn).any(), f"{part}: a scored node is in the training set"
            (nodes, s), _ = fit_predict(C, name, params, inputs, ids, y, sn, m, cache=cache)
            out.append(pd.DataFrame({"node": nodes, "part": part, "member": m, "score": s.astype(np.float32)}))
        del cache
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--key", default="r1")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.build:
        build(a.key)
    if a.smoke:
        C = Cells(a.key)
        d = D.load(a.key)
        f = inner_objective(C, d, "xgb", "full", outer=0)
        t0 = time.time()
        print("xgb one evaluation (4 inner folds):", f({"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1,
                                                        "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1,
                                                        "gamma": 0, "reg_lambda": 1}), f"{time.time() - t0:.1f} s")
