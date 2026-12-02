"""S07: slope-unit graphs, node features, labels and folds (framework "Slope-unit graph", "Validation, transfer and
metrics", "Cutting the graph for validation").

Delineations (reused, read-only, from the earlier project; FABDEM input unchanged): r.slopeunits per district with
the optimised minimum area and circular variance (07a_slopeunits_grass.py), each unit split at the terciles of its
own HAND into lower / middle / upper nodes (07_slope_units.py), edges from 11_graph_edges.py:
  adj   undirected, w = shared boundary / perimeter of the smaller node
  flow  directed, D-infinity, w = share of the source node's off-node outflow
  chan  directed between lower segments along the stream network, w = upstream / downstream contributing area
Keys: r1 (main), r0 and r2 (alternative delineations) and r1u (whole r1 units; edges aggregated here) for check 7.

Node features (S06 stack): mean, s.d. and 90th percentile of each continuous factor over the node's cells; area
fractions of each geology and land-cover class; changing covariates for every year a landslide or a paired negative
can take (2000-2016) and 2022 (the 2023 forward test), in features_annual.parquet (node, year). Values outside
physical ranges and S1 layover / shadow cells are missing before aggregation; missing node values are filled with
the slope-unit median and flagged (src/clean/fill.py).
Labels: a node is positive if it holds a cleaned Rabby and Li initiation point; fwd2023 marks NASA 2023 points.
Folds: catchment (5 outer folds of HydroBASINS-12 catchments, balanced on landslide nodes), latitude bands (5,
equal landslide counts), 5 km blocks (10 folds), district (5). For each scheme, edges whose ends sit in different
folds carry cut_<scheme> = 1 and are dropped by every loader; nodes one hop from a cut edge carry border_<scheme> = 1.

  python -m src.graph.build [--keys r1 r0 r2 r1u] [--smoke]
"""
import argparse
import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.clean.common import CFG as CLEAN, E, GRID, ROOT, rowcol  # noqa: E402
from src.clean.fill import fill_by_unit  # noqa: E402
from src.common.runs import Run, load  # noqa: E402
from src.features.factors import ANNUAL, GEE, I, RANGE_KEY, RANGES, SCALE, STATIC  # noqa: E402

EG = E / "processed"
OUTP = ROOT / "data/processed"
QA = ROOT / "results/figures/qa"
YEARS = list(range(2000, 2017)) + [2022]
WC_CLASSES = [10, 20, 30, 40, 50, 60, 80, 90, 95]


def node_raster(key):
    p = E / "interim/graph" / ("units_r1.tif" if key == "r1u" else f"nodes_{key}.tif")
    with rasterio.open(p) as s:
        a = s.read(1)
    return a


def graph_tables(key):
    if key != "r1u":
        g = EG / f"graph_{key}"
        nodes = pd.read_parquet(g / "nodes.parquet")
        return nodes, {e: pd.read_parquet(g / f"edges_{e}.parquet") for e in ("adj", "flow", "chan")}
    # whole units: aggregate the r1 graph
    g = EG / "graph_r1"
    n1 = pd.read_parquet(g / "nodes.parquet")
    u = n1.set_index("node").unit
    w = n1.assign(cx=n1.x * n1.cells, cy=n1.y * n1.cells, hc=n1.hand_mean * n1.cells)
    nodes = w.groupby("unit").agg(cells=("cells", "sum"), area_ha=("area_ha", "sum"), cx=("cx", "sum"),
                                   cy=("cy", "sum"), hc=("hc", "sum"), perimeter_m=("perimeter_m", "sum"),
                                   district=("district", lambda s: s.mode().iat[0])).reset_index()
    nodes["x"], nodes["y"], nodes["hand_mean"] = nodes.cx / nodes.cells, nodes.cy / nodes.cells, nodes.hc / nodes.cells
    a = pd.read_parquet(g / "edges_adj.parquet")
    a = a.assign(us=a.src.map(u).to_numpy(), ud=a.dst.map(u).to_numpy())
    internal = a[a.us == a.ud].groupby("us").length_m.sum()
    nodes["perimeter_m"] = nodes.perimeter_m - 2 * nodes.unit.map(internal).fillna(0)
    nodes = nodes.rename(columns={"unit": "node"}).assign(unit=lambda d: d.node, band=-1)
    nodes = nodes[["node", "unit", "district", "cells", "area_ha", "x", "y", "hand_mean", "perimeter_m", "band"]]
    per = nodes.set_index("node").perimeter_m
    x = a[a.us != a.ud].assign(s=lambda d: d[["us", "ud"]].min(axis=1), t=lambda d: d[["us", "ud"]].max(axis=1))
    adj = x.groupby(["s", "t"]).length_m.sum().reset_index().rename(columns={"s": "src", "t": "dst"})
    adj["w"] = (adj.length_m / np.minimum(adj.src.map(per), adj.dst.map(per))).clip(upper=1)
    f = pd.read_parquet(g / "edges_flow.parquet")
    f = f.assign(src=f.src.map(u).to_numpy(), dst=f.dst.map(u).to_numpy())
    f = f[f.src != f.dst].groupby(["src", "dst"]).contrib_area_m2.sum().reset_index()
    f["w"] = f.contrib_area_m2 / f.groupby("src").contrib_area_m2.transform("sum")
    c = pd.read_parquet(g / "edges_chan.parquet")
    c = c.assign(src=c.src.map(u).to_numpy(), dst=c.dst.map(u).to_numpy())
    c = c[c.src != c.dst].groupby(["src", "dst"]).w.max().reset_index()
    return nodes, {"adj": adj[["src", "dst", "w", "length_m"]], "flow": f[["src", "dst", "w", "contrib_area_m2"]],
                   "chan": c}


class Agg:
    """Per-node mean / s.d. / p90 over valid cells, by one sort of the node raster."""

    def __init__(self, ids, n_nodes):
        self.valid = ids >= 0
        v = ids[self.valid]
        self.order = np.argsort(v, kind="stable")
        self.seg = v[self.order]
        self.n = n_nodes
        self.count = np.bincount(self.seg, minlength=n_nodes)

    def stats(self, a):
        x = a[self.valid][self.order].astype("float64")
        ok = ~np.isnan(x)
        cnt = np.bincount(self.seg, weights=ok, minlength=self.n)
        s1 = np.bincount(self.seg, weights=np.where(ok, x, 0), minlength=self.n)
        s2 = np.bincount(self.seg, weights=np.where(ok, x * x, 0), minlength=self.n)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s1 / cnt
            sd = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 0))
        # p90: sort values within nodes (NaN last), take the nearest-rank 90th percentile of the valid ones
        o = np.lexsort((np.where(ok, x, np.inf), self.seg))
        xs = x[o]
        start = np.r_[0, np.cumsum(self.count)[:-1]]
        idx = start + np.floor(0.9 * np.maximum(cnt - 1, 0)).astype(int)
        p90 = np.where(cnt > 0, xs[np.minimum(idx, len(xs) - 1)], np.nan)
        return mean, sd, p90

    def fractions(self, a, classes):
        x = a[self.valid][self.order]
        out = {}
        for k in classes:
            out[k] = np.bincount(self.seg, weights=(x == k), minlength=self.n) / np.maximum(self.count, 1)
        return out


def load_layer(path, band, key=None, scale=1.0, s1mask=None):
    with rasterio.open(path) as s:
        a = s.read(band).astype("float32")
        nd = s.nodata
    if nd is not None:
        a[a == nd] = np.nan
    a *= scale
    lim = RANGES.get(key) if key else None
    if lim:
        lo, hi = float(lim[0]) * (scale if key.startswith("gee/") and "era5" not in key else 1), float(lim[1]) * (
            scale if key.startswith("gee/") and "era5" not in key else 1)
        a[(a < lo) | (a > hi)] = np.nan
    if s1mask is not None:
        a[s1mask] = np.nan
    return a


def features(key, ids, nodes, smoke=False):
    ag = Agg(ids, int(nodes.node.max()) + 1)
    feat = pd.DataFrame({"node": nodes.node.to_numpy()})
    static = [k for k, v in STATIC.items() if v[3] == "continuous"]
    for name in (static[:3] if smoke else static):
        grp, p, b, *_ = STATIC[name]
        m, s, q = ag.stats(load_layer(p, b, RANGE_KEY.get(name)))
        feat[f"{name}_mean"], feat[f"{name}_sd"], feat[f"{name}_p90"] = m[feat.node], s[feat.node], q[feat.node]
    with rasterio.open(I / "geology.tif") as s:
        geo = s.read(1)
    leg = json.load(open(I / "geology_legend.json"))
    for k, v in ag.fractions(geo, [int(c) for c in leg]).items():
        feat[f"geology_{k}_frac"] = v[feat.node]
    del geo
    with rasterio.open(I / "worldcover.tif") as s:
        wc = s.read(1)
    for k, v in ag.fractions(wc, WC_CLASSES).items():
        feat[f"worldcover_{k}_frac"] = v[feat.node]
    del wc
    with rasterio.open(ROOT / "data/interim/clean/dem_flag.tif") as s:
        feat["dem_flag_frac"] = ag.fractions(s.read(1), [1])[1][feat.node]
    # changing covariates by year
    with rasterio.open(ROOT / "data/interim/clean/s1_layover_shadow.tif") as s:
        s1bad = s.read(1) == 1
    with rasterio.open(I / "hansen.tif") as s:
        lossyear = s.read(2)
    rows = []
    for y in (YEARS[-2:] if smoke else YEARS):
        df = pd.DataFrame({"node": nodes.node.to_numpy(), "year": y})
        for name, (prod, b, first, src) in ANNUAL.items():
            yy = max(y, first)
            if prod == "hansen":
                frac = ag.fractions(((lossyear >= 1) & (lossyear + 2000 <= yy)).astype("int8"), [1])[1]
                df[f"{name}_frac"] = frac[df.node]
                continue
            rk = f"gee/{prod}/{['t2m', 'swvl1'][b - 1]}" if prod == "era5" else f"gee/{prod}"
            a = load_layer(GEE / f"{prod}_{yy}.tif", b, rk, SCALE.get(prod, 1.0), s1bad if prod == "s1" else None)
            m, s, q = ag.stats(a)
            df[f"{name}_mean"], df[f"{name}_sd"], df[f"{name}_p90"] = m[df.node], s[df.node], q[df.node]
            df[f"{name}_year_used"] = yy
        rows.append(df)
        print(f"  {key} annual {y}")
    ann = pd.concat(rows, ignore_index=True)
    # slope-unit median fill + flags
    unit = nodes.set_index("node").unit
    dist = nodes.set_index("node").district
    cols = [c for c in feat.columns if c.endswith(("_mean", "_sd", "_p90"))]
    feat = fill_by_unit(feat.assign(unit=feat.node.map(unit), district=feat.node.map(dist)), cols)
    acols = [c for c in ann.columns if c.endswith(("_mean", "_sd", "_p90"))]
    ann = pd.concat([fill_by_unit(g.assign(unit=g.node.map(unit), district=g.node.map(dist)), acols)
                     for _, g in ann.groupby("year")], ignore_index=True)
    return feat.drop(columns=["unit", "district"]), ann.drop(columns=["unit", "district"])


def labels(key, ids, nodes):
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    pts = inv[(inv.role == "static") & inv.source.isin(["rabby_li_2020", "nasa_open_2023"])]
    r, c = rowcol(pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy())
    pts = pts.assign(node=ids[r, c])
    off = pts[pts.node < 0]
    pts = pts[pts.node >= 0]
    lab = pd.DataFrame({"node": nodes.node.to_numpy()})
    rl = pts[pts.source == "rabby_li_2020"]
    g = rl.groupby("node")
    lab["positive"] = lab.node.isin(rl.node).astype("int8")
    lab["n_points"] = lab.node.map(g.size()).fillna(0).astype(int)
    lab["pos_year"] = lab.node.map(g.year.min())  # earliest landslide in the node (year-before rule)
    lab["scar_unconfirmed"] = lab.node.map(g.scar_unconfirmed.all()).fillna(False).astype("int8")
    lab["day_dated"] = lab.node.map(g.date_precision.apply(lambda s: (s == "day").any())).fillna(False).astype("int8")
    n23 = pts[pts.source == "nasa_open_2023"]
    lab["fwd2023"] = lab.node.isin(n23.node).astype("int8")
    lab["fwd2023_points"] = lab.node.map(n23.groupby("node").size()).fillna(0).astype(int)
    return lab, {"rabby_off_node": int((off.source == "rabby_li_2020").sum()),
                 "nasa23_off_node": int((off.source == "nasa_open_2023").sum())}


def balance(groups, weight, k, rng):
    """Greedy: heaviest group first into the lightest fold (random tie-break)."""
    order = sorted(groups, key=lambda g: (-weight.get(g, 0), rng.random()))
    load = np.zeros(k)
    cnt = np.zeros(k)
    out = {}
    for g in order:
        w = weight.get(g, 0)
        f = int(np.lexsort((rng.random(k), cnt, load))[0])
        out[g] = f
        load[f] += w
        cnt[f] += 1
    return out


def folds(key, nodes, lab, edges, cfg, rng):
    f = nodes[["node", "district", "x", "y"]].copy()
    pos = lab.set_index("node").positive
    hb = gpd.read_file(EG / "hybas12.gpkg").to_crs(GRID["crs"])[["HYBAS_ID", "geometry"]]
    p = gpd.GeoDataFrame(f[["node"]], geometry=gpd.points_from_xy(f.x, f.y), crs=GRID["crs"])
    j = gpd.sjoin_nearest(p, hb, how="left")
    j = j[~j.index.duplicated()]
    f["hybas"] = j.HYBAS_ID.to_numpy()
    w = f.assign(pos=f.node.map(pos)).groupby("hybas").pos.sum().to_dict()
    f["fold_catchment"] = f.hybas.map(balance(list(w), w, cfg["catchment_cv"]["n_outer"], rng))
    # latitude bands with equal landslide counts
    ypos = np.sort(f.y[f.node.map(pos) == 1].to_numpy())
    nb = cfg["robustness_partitions"]["latitude_bands"]
    cuts = np.quantile(ypos, np.linspace(0, 1, nb + 1)[1:-1])
    f["fold_latband"] = np.searchsorted(cuts, f.y.to_numpy())
    km = cfg["comparability"]["blocks_km"] * 1000
    f["block"] = ((f.x - GRID["xmin"]) // km).astype(int) * 1000 + ((GRID["ymax"] - f.y) // km).astype(int)
    wb = f.assign(pos=f.node.map(pos)).groupby("block").pos.sum().to_dict()
    f["fold_block"] = f.block.map(balance(list(wb), wb, cfg["comparability"]["n_blocks_folds"], rng))
    dists = cfg["district_transfer"]["districts"]
    f["fold_district"] = f.district.map({d: i for i, d in enumerate(dists)})
    out = {}
    for sch in ["catchment", "latband", "block", "district"]:
        fm = f.set_index("node")[f"fold_{sch}"]
        border = set()
        for e, df in edges.items():
            cut = (df.src.map(fm).to_numpy() != df.dst.map(fm).to_numpy()).astype("int8")
            df[f"cut_{sch}"] = cut
            border |= set(df.src[cut == 1]) | set(df.dst[cut == 1])
        f[f"border_{sch}"] = f.node.isin(border).astype("int8")
        out[sch] = {"folds": int(fm.nunique()), "landslide_nodes_per_fold": f.assign(p=f.node.map(pos)).groupby(f"fold_{sch}").p.sum().astype(int).tolist(),
                    "cut_edges": int(sum(df[f"cut_{sch}"].sum() for df in edges.values())),
                    "border_nodes": int(f[f"border_{sch}"].sum())}
    for e, df in edges.items():
        dd = df.src.map(f.set_index("node").district).to_numpy() != df.dst.map(f.set_index("node").district).to_numpy()
        df["cut_district_border"] = dd.astype("int8")
    return f, out


def qa_maps(key, f, lab):
    QA.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(16, 7))
    pos = f.node.isin(lab.node[lab.positive == 1])
    for a, sch in zip(ax, ["catchment", "latband", "block", "district"]):
        a.scatter(f.x, f.y, c=f[f"fold_{sch}"], s=0.05, cmap="tab10", rasterized=True)
        a.scatter(f.x[pos], f.y[pos], c="k", s=2)
        a.set_title(f"{key}: {sch} folds")
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(QA / f"folds_{key}.png", dpi=110)
    plt.close(fig)
    t = f.assign(pos=pos).groupby("district").agg(nodes=("node", "size"), landslide_nodes=("pos", "sum"))
    t.to_csv(QA / f"district_counts_{key}.csv")
    return t


def main(keys, smoke=False):
    cfg = load("folds")
    run = Run("S07", "graph", seed=cfg["catchment_cv"]["seed"], smoke=smoke)
    summary = {}
    for key in keys:
        rng = np.random.default_rng(cfg["catchment_cv"]["seed"])
        print(f"== {key}")
        ids = node_raster(key)
        nodes, edges = graph_tables(key)
        lab, off = labels(key, ids, nodes)
        f, fs = folds(key, nodes, lab, edges, cfg, rng)
        dc = qa_maps(key, f, lab) if not smoke else None
        summary[key] = {"nodes": len(nodes), "landslide_nodes": int(lab.positive.sum()), **off,
                        "fwd2023_nodes": int(lab.fwd2023.sum()), "edges": {e: len(d) for e, d in edges.items()},
                        "folds": fs, "districts": dc.to_dict() if dc is not None else None}
        # no edge kept across a fold border
        for sch in ["catchment", "latband", "block", "district"]:
            fm = f.set_index("node")[f"fold_{sch}"]
            for d in edges.values():
                k = d[d[f"cut_{sch}"] == 0]
                assert (k.src.map(fm).to_numpy() == k.dst.map(fm).to_numpy()).all()
        if smoke:
            feat, ann = features(key, ids, nodes, smoke=True)
            print(json.dumps(summary[key], indent=1, default=str)[:1500])
            print("smoke ok", feat.shape, ann.shape)
            return
        feat, ann = features(key, ids, nodes)
        out = OUTP / f"graph_{key}"
        out.mkdir(parents=True, exist_ok=True)
        nodes.to_parquet(out / "nodes.parquet", index=False)
        for e, d in edges.items():
            d.to_parquet(out / f"edges_{e}.parquet", index=False)
        lab.to_parquet(out / "labels.parquet", index=False)
        f.drop(columns=["x", "y"]).to_parquet(out / "folds.parquet", index=False)
        feat.to_parquet(out / "features.parquet", index=False)
        ann.to_parquet(out / "features_annual.parquet", index=False)
        print(json.dumps(summary[key], indent=1, default=str))
        del ids, feat, ann
    json.dump(summary, open(run.dir / "graph_summary.json", "w"), indent=1, default=str)
    json.dump(summary, open(ROOT / "results/tables/graph_summary.json", "w"), indent=1, default=str)
    m = summary.get("r1", next(iter(summary.values())))
    run.finish({"summary": summary}, f"r1 {m['nodes']} nodes, {m['landslide_nodes']} landslide nodes, "
               f"{m['fwd2023_nodes']} 2023 nodes; no edge kept across a fold border", "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="+", default=["r1", "r0", "r2", "r1u"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(["r1"] if a.smoke else a.keys, a.smoke)
