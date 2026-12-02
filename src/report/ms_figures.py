"""S24: the six main figures of the 3 Nov manuscript draft, built to the frame plan's figure rules (183 mm wide, Arial
5-7 pt, bold 8 pt panel letters, Okabe-Ito colours paired with marker shapes, manuscript names only, UTM 46N maps with
scale bar and north arrow). Replaces the S20 layout (src/report/figures.py), which predates the draft: S20 Fig. 5
(robustness) is now Supplementary Fig. S1 and is not rebuilt here.

Every plotted value goes to results/figures/ms/Figure_Source_Data.xlsx, one sheet per figure. Values come from
results/tables and the run directories they name; three are derived here and labelled so in the workbook: the
physics-guided GNN minus baseline gain per fold (comparability.csv, same arithmetic as hybrid_gain_partitions.csv),
the 2023 success-rate curves (the S16 all-data scores, checked against forward_a01.csv) and the coupled model's
operating curve on 2024-2026 (the S19 district-day scores, checked against daily_scores.csv).

  python -m src.report.ms_figures [--copy DIR]     # DIR: manuscript figures folder to copy the PDFs into
"""
import argparse
import glob
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import shapely
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from src.clean.common import E
from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H

T, OUT = ROOT / "results/tables", ROOT / "results/figures/ms"
MM = 1 / 25.4
W2 = 183 * MM
INK, INK2, GRID, GRAY = "#0b0b0b", "#52514e", "#e6e5e1", "#a3a29c"  # paper 1 palette (make_figures.py v2)
COL = {"hybrid": "#2a78d6", "xgb_full": "#eb6834", "physics_gnn": "#1baf7a", "fos_cal": "#eda100"}
SEA, STORM = "#e4ecf2", "#b8327f"
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
MK = {"hybrid": "o", "xgb_full": "s", "physics_gnn": "^", "fos_cal": "D"}
FOCUS = ["xgb_full", "physics_gnn", "hybrid", "fos_cal"]
NAME = {"xgb_full": "XGBoost baseline", "physics_gnn": "Physics-guided GNN", "hybrid": "Physics-gated hybrid", "fos_cal": "Factor of safety",
        "slope": "Slope", "fos_pub": "Factor of safety, published", "logreg_b16": "Logistic regression (16)", "rf_b16": "Random forest (16)",
        "mlp_b16": "MLP (16)", "xgb_b16": "XGBoost (16)", "logreg_full": "Logistic regression (full)", "rf_full": "Random forest (full)",
        "mlp_full": "MLP (full)", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT", "rgcn": "R-GCN", "physics_gnn_unbounded": "Physics GNN, unbounded",
        "mean": "Mean of three experts", "nn_logistic": "Logistic stacking"}
LADDER = ["slope", "fos_pub", "fos_cal", "logreg_b16", "rf_b16", "mlp_b16", "xgb_b16", "logreg_full", "rf_full", "mlp_full", "xgb_full", "gcn", "sage",
          "gat", "rgcn", "physics_gnn_unbounded", "physics_gnn", "mean", "nn_logistic", "hybrid"]
EXPERT = {"G": "physics_gnn", "X": "xgb_full", "F": "fos_cal"}
DISTRICTS = ["Chattogram", "Cox's Bazar", "Rangamati", "Khagrachhari", "Bandarban"]
ADM = {"Chittagong": "Chattogram"}
AUC_LIM = (.4, 1.0)  # same ROC-AUC range in Figs 2 and 4 (frame plan); fold values reach 0.405
SRC = {}


def src(fig, panel, df, note=""):
    df = df.copy()
    df.insert(0, "panel", panel)
    if note:
        df["note"] = note
    SRC.setdefault(fig, []).append(df)


def style():
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.3, "legend.title_fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": .6, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.size": 2.5, "ytick.major.size": 0, "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False, "legend.handletextpad": .4,
                         "legend.borderaxespad": .2, "axes.labelpad": 3, "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})


BAND = "#f4f3ef"   # alternate-row shading
FS, OS = 30, 9     # marker area (pt^2): focus models, other models


def bands(ax, n, start=0, horizontal=True):
    """Light alternate-row shading behind a dot plot with n rows at integer positions."""
    for i in range(start, n, 2):
        (ax.axhspan if horizontal else ax.axvspan)(i - .5, i + .5, color=BAND, lw=0, zorder=0)


def ladder_labels(ax, keys, names, axis="y"):
    """Tick labels: focus models bold in ink, the rest regular in secondary ink."""
    tl = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for t, k in zip(tl, keys):
        t.set_fontweight("bold" if k in COL else "normal")
        t.set_color(INK if k in COL else INK2)


def letters(fig, axes):
    """Bold 8 pt panel letters at the top left of each panel's full extent (tick labels included)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, l in axes:
        b = inv.transform(ax.get_tightbbox(r))
        fig.text(max(b[0, 0] - .004, .002), min(b[1, 1] + .004, .995), l, fontsize=8, fontweight="bold", ha="left", va="bottom")


def save(fig, n, maps=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"fig{n}.pdf", dpi=300)
    fig.savefig(OUT / f"fig{n}.png", dpi=300)
    if maps:
        fig.savefig(OUT / f"fig{n}.tif", dpi=400, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def ci(ax, y, x, lo, hi, m, horizontal=True, size=FS, focus=None):
    f = m in COL if focus is None else focus
    c, mk = (COL[m], MK[m]) if f else ("#8f8e88", "o")
    s, lw = (size, 1.5) if f else (OS, .8)
    if horizontal:
        ax.plot([lo, hi], [y, y], color=c, lw=lw, solid_capstyle="butt", zorder=2)
        ax.scatter([x], [y], s=s, marker=mk, color=c, edgecolor="white", linewidth=.4, zorder=3)
    else:
        ax.plot([y, y], [lo, hi], color=c, lw=lw, solid_capstyle="butt", zorder=2)
        ax.scatter([y], [x], s=s, marker=mk, color=c, edgecolor="white", linewidth=.4, zorder=3)


def focus_handles(ms=FOCUS, size=5):
    return [Line2D([], [], color=COL[m], marker=MK[m], ls="", ms=size, mec="white", mew=.5, label=NAME[m]) for m in ms]


# ---- map helpers ---------------------------------------------------------------------------------------------------
def nodes_grid(f=3, bounds=None):
    """Node-id raster (decimated by f) and its extent, optionally windowed to bounds (UTM 46N)."""
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
        w = from_bounds(*bounds, s.transform).round_offsets().round_lengths() if bounds else None
        h, wd = (int(w.height), int(w.width)) if w else (s.height, s.width)
        a = s.read(1, window=w, out_shape=(h // f, wd // f), resampling=Resampling.nearest)
        b = rasterio.windows.bounds(w, s.transform) if w else s.bounds
    return a, (b[0], b[2], b[1], b[3])


def relief(f=3, bounds=None):
    """FABDEM elevation and paper 1's multidirectional hillshade (2x vertical exaggeration), decimated by f, with its extent."""
    with rasterio.open(E / "interim/fabdem.tif") as s:
        w = from_bounds(*bounds, s.transform).round_offsets().round_lengths() if bounds else None
        h, wd = (int(w.height), int(w.width)) if w else (s.height, s.width)
        z = s.read(1, window=w, out_shape=(h // f, wd // f), resampling=Resampling.average, masked=True).astype(float).filled(np.nan)
        b = rasterio.windows.bounds(w, s.transform) if w else s.bounds
    gy, gx = np.gradient(np.nan_to_num(z, nan=0.0) * 2.0, 30 * f)
    gy = -gy  # rows run north to south
    sl, asp = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    hs = sum(wt * (np.sin(np.radians(40)) * np.cos(sl) + np.cos(np.radians(40)) * np.sin(sl) * np.cos(np.radians(az) - asp))
             for az, wt in ((315, .5), (270, .25), (360, .25)))
    return hs, z, (b[0], b[2], b[1], b[3])


def basemap(ax, f=3, bounds=None, adm=None, veil=.62):
    """Paper 1 basemap: shaded land, pale sea, land outside Bangladesh veiled, district lines cased in white."""
    hs, z, ext = relief(f, bounds)
    land = np.isfinite(z) & (z > .5)
    rgba = LinearSegmentedColormap.from_list("hs", ["#7f7c75", "#c9c6bf", "#fbfaf7"])(np.clip((hs - .45) / .5, 0, 1))
    rgba[..., 3] = np.where(land, 1.0, 0.0)
    mapax(ax, ext)
    ax.set_facecolor(SEA)
    ax.imshow(rgba, extent=ext, interpolation="bilinear", zorder=0)
    adm = districts()[0] if adm is None else adm
    bd = adm.union_all()
    if veil:
        gpd.GeoSeries([shapely.box(ext[0], ext[2], ext[1], ext[3]).difference(bd)], crs=adm.crs).plot(ax=ax, color="white", alpha=veil, lw=0, zorder=1)
    a2 = adm.clip(shapely.box(ext[0] - 1e4, ext[2] - 1e4, ext[1] + 1e4, ext[3] + 1e4))
    a2.boundary.plot(ax=ax, color="white", lw=.9, zorder=2), a2.boundary.plot(ax=ax, color="#7d7a73", lw=.35, zorder=2)
    gpd.GeoSeries([bd], crs=adm.crs).boundary.plot(ax=ax, color=INK2, lw=.6, zorder=2)
    mapax(ax, ext)
    ax.set_rasterization_zorder(3.9)  # relief, veil, overlays and district lines flatten into one image; points and labels stay vector
    return ext, land


def label(ax, x, y, s, frac=True, **kw):
    kw = {"fontsize": 6, "color": INK2, "style": "italic", "ha": "center", "va": "center", "zorder": 7, "path_effects": HALO, **kw}
    ax.text(x, y, s, transform=ax.transAxes if frac else ax.transData, **kw)


def by_node(nid, values, nmax):
    v = np.full(nmax + 2, np.nan)
    v[values.index.to_numpy()] = values.to_numpy()
    return np.where(nid >= 0, v[np.clip(nid, 0, nmax + 1)], np.nan)


def districts():
    a = gpd.read_file(E / "raw/admin/bgd_adm2.geojson").to_crs(32646)
    a["district"] = a.shapeName.replace(ADM)
    return a, a[a.district.isin(DISTRICTS)]


def scalebar(ax, km, x=.06, y=.04):
    """Paper 1 scale bar: a plain bar with its length above, placed at axes fraction (x, y)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    X, Y = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    ax.plot([X, X + km * 1000], [Y, Y], color=INK, lw=1.4, solid_capstyle="butt", zorder=8)
    ax.text(X + km * 500, Y + (y1 - y0) * .008, f"{km} km", ha="center", va="bottom", fontsize=6, color=INK, zorder=8, path_effects=HALO)


def north(ax, x=.92, y=.9):
    ax.annotate("N", xy=(x, y + .05), xytext=(x, y), xycoords="axes fraction", ha="center", va="bottom", fontsize=6, fontweight="bold", color=INK,
                zorder=8, arrowprops=dict(arrowstyle="-|>", lw=.6, color=INK, shrinkA=6, shrinkB=0))


def mapax(ax, ext):
    ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3]), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True), s.set_linewidth(.4), s.set_color(INK2)


# ---- data --------------------------------------------------------------------------------------------------------------
def storm_scores():
    """Hill-node table and scores of the S16 all-data models, plus the S23 graph controls (as in storm_controls.py)."""
    from src.eval.transfer import all_scores
    from src.models import data as D
    t, sc = all_scores(D.load("r1"))
    for m in ("sage", "gcn", "rgcn"):
        f = sorted(glob.glob(str(ROOT / "runs" / f"*_S16_tune_{m}_full_all_woa_stormctl")))
        if f:
            L, _ = H.member_mean(f[-1] + "/predictions.parquet", False)
            sc[m] = L.reindex(t.node).to_numpy()
    return t, sc


def stack_cv():
    s = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    return s[s.unit.str.startswith("cv")].set_index("node")


# ---- figures -----------------------------------------------------------------------------------------------------------
def fig1():
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    tr, st = inv[inv.source == "rabby_li_2020"], inv[inv.source == "nasa_open_2023"]
    adm, cht = districts()
    f = 4
    with rasterio.open(E / "interim/geology.tif") as s:
        geo = s.read(1, out_shape=(s.height // f, s.width // f), resampling=Resampling.mode)
    leg = json.loads((E / "interim/geology_legend.json").read_text())
    groups = [("Bhuban and Boka Bil", (1, 2), "#a8875a"), ("Tipam and Girujan", (3, 4), "#6f9a63"), ("Dupi Tila and Dihing", (5, 6, 7, 10), "#d3b44f"),
              ("Alluvium, coastal and deltaic", (8, 9), "#7fa3bd")]
    g = np.zeros_like(geo)
    for i, (_, codes, _) in enumerate(groups, 1):
        g[np.isin(geo, codes)] = i
    fig = plt.figure(figsize=(W2, 118 * MM))
    a = fig.add_subplot(fig.add_gridspec(1, 1, left=.01, right=.36, top=.965, bottom=.22)[0])
    ext, land = basemap(a, f, adm=adm)
    tint = ListedColormap(["none"] + [c for _, _, c in groups])(g[:land.shape[0], :land.shape[1]])
    tint[..., 3] = np.where((g[:land.shape[0], :land.shape[1]] > 0) & land, .32, 0)
    a.imshow(tint, extent=ext, interpolation="nearest", zorder=.5)
    cht.boundary.plot(ax=a, color=INK2, lw=.55, zorder=3)
    a.scatter(tr.geometry.centroid.x, tr.geometry.centroid.y, s=3.2, color=INK, edgecolor="white", lw=.15, zorder=5, label="Training landslides, 2001-2017")
    a.scatter(st.geometry.centroid.x, st.geometry.centroid.y, s=2.6, color=STORM, edgecolor="white", lw=.12, zorder=5, label="Landslides mapped after 6 August 2023")
    for d, (dx, dy) in {"Khagrachhari": (0, 6e3), "Rangamati": (14e3, 4e3), "Chattogram": (-14e3, 0), "Bandarban": (14e3, -14e3), "Cox's Bazar": (-6e3, 6e3)}.items():
        p_ = cht[cht.district == d].geometry.iloc[0].representative_point()
        label(a, p_.x + dx, p_.y + dy, d, frac=False)
    label(a, .14, .5, "Bay of\nBengal", color="#6d8597", path_effects=[])
    label(a, .9, .17, "Myanmar", rotation=90)
    label(a, .9, .78, "India", rotation=90)
    scalebar(a, 25, x=.06, y=.035), north(a, .92, .9)
    l1 = a.legend(loc="upper left", bbox_to_anchor=(-.01, -.01), markerscale=2.0, handletextpad=.3, handlelength=1, borderaxespad=0)
    a.add_artist(l1)
    a.legend(handles=[Patch(fc=c, alpha=.45, ec="none", label=n) for n, _, c in groups], loc="upper left", bbox_to_anchor=(-.01, -.085),
             handletextpad=.3, handlelength=1, handleheight=.8, borderaxespad=0, title="Formation", title_fontsize=5.8, alignment="left")
    ins = a.inset_axes([.03, .09, .3, .27])
    adm.dissolve().plot(ax=ins, color="#d6d3cc", lw=0)
    cht.dissolve().plot(ax=ins, color=INK2, lw=0)
    ins.set_xticks([]), ins.set_yticks([]), ins.set_aspect("equal"), ins.set_facecolor("white")
    ins.text(.05, .95, "Bangladesh", transform=ins.transAxes, fontsize=5.5, va="top", color=INK2)
    for s_ in ins.spines.values():
        s_.set_visible(True), s_.set_linewidth(.4), s_.set_color(INK2)
    src(1, "a", pd.DataFrame({"layer": ["training landslides (cleaned Rabby and Li)", "6 August 2023 landslides (cleaned NASA open inventory)"], "points": [len(tr), len(st)]}))
    src(1, "a", pd.DataFrame({"formation_group": [n for n, _, _ in groups], "geology_codes": [", ".join(leg[str(c)] for c in cs) for _, cs, _ in groups]}))

    b_ = fig.add_subplot(fig.add_gridspec(1, 1, left=.39, right=.995, top=.975, bottom=.02)[0])
    b_.set_xlim(0, 100), b_.set_ylim(0, 100), b_.axis("off")

    def tint(c, a):
        r, g, b = matplotlib.colors.to_rgb(c)
        return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)

    def box(x, y, w, h, title, body="", col=None, strong=False):
        fc = tint(col, .13) if col else "#f1f0ec"
        b_.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=col or "none", lw=1.6 if strong else (.9 if col else 0)))
        if col:  # coloured key mark beside the title carries the model's identity; the text stays in ink
            b_.add_patch(Rectangle((x + 2.2, y + h - 5.1), 1.6, 2.6, fc=col, ec="none"))
        b_.text(x + (4.8 if col else 2.4), y + h - 2.6, title, ha="left", va="top", fontweight="bold", fontsize=6.8)
        if body:
            b_.text(x + 2.4, y + h - 8.0, body, ha="left", va="top", fontsize=6, color=INK2, linespacing=1.25)

    def arrow(p, q):
        b_.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.8, shrinkA=0, shrinkB=0, mutation_scale=7))

    def tier(y, s):
        b_.text(0, y, s, ha="left", va="center", fontsize=6, color=INK2, fontweight="bold", rotation=90)

    X0, BW, GAP = 5, 29.5, 3.25  # three columns
    cx = [X0 + i * (BW + GAP) + BW / 2 for i in range(3)]
    tier(88.5, "DATA"), tier(59, "EXPERTS"), tier(33, "GATE"), tier(9, "TESTS")
    box(X0, 79, BW, 19, "Open data", "Cleaned inventories, terrain,\nsoil, land cover, roads,\ngauge-corrected rainfall")
    box(X0 + BW + GAP, 79, BW, 19, "Slope-unit graph", "214,151 slope units linked\nby adjacency, flow\nand channels")
    box(X0 + 2 * (BW + GAP), 79, BW, 19, "Strength calibration", "Soil strengths calibrated\ninside each training fold")
    arrow((X0 + BW, 88.5), (X0 + BW + GAP, 88.5)), arrow((X0 + 2 * BW + GAP, 88.5), (X0 + 2 * (BW + GAP), 88.5))
    box(X0, 48, BW, 22, "XGBoost baseline", "Gradient-boosted trees\non the full factor stack", COL["xgb_full"])
    box(X0 + BW + GAP, 48, BW, 22, "Physics-guided GNN", "Graph network learning\nstrength, depth and\ntransmissivity through a\nfactor-of-safety layer", COL["physics_gnn"])
    box(X0 + 2 * (BW + GAP), 48, BW, 22, "Factor of safety", "Infinite-slope model\nwith calibrated strengths", COL["fos_cal"])
    # the graph feeds the two learners; the fold calibration feeds the factor of safety
    b_.plot([cx[1], cx[1]], [79, 74.5], color=INK2, lw=.8), b_.plot([cx[0], cx[1]], [74.5, 74.5], color=INK2, lw=.8)
    arrow((cx[0], 74.5), (cx[0], 70)), arrow((cx[1], 74.5), (cx[1], 70)), arrow((cx[2], 79), (cx[2], 70))
    box(25, 25, 50, 16, "Physics-gated hybrid", "A sign-constrained gate weighs the\nthree experts at each slope unit", COL["hybrid"], strong=True)
    for x in cx:
        b_.plot([x, x], [48, 44.5], color=INK2, lw=.8)
    b_.plot([cx[0], cx[2]], [44.5, 44.5], color=INK2, lw=.8), arrow((50, 44.5), (50, 41))
    tests = [("Catchments", "Five folds of\nwhole catchments"), ("Districts", "Each district\nwithheld in turn"),
             ("2023 storm", "1727 landslides\nnever in training"), ("Daily hazard", "With the 7-day\nrainfall index")]
    TW, TG = 22.4, 2.13
    for i, (t, d) in enumerate(tests):
        box(X0 + i * (TW + TG), 0, TW, 18, t, d)
    b_.plot([50, 50], [25, 21.5], color=INK2, lw=.8), b_.plot([X0 + TW / 2, X0 + 3 * (TW + TG) + TW / 2], [21.5, 21.5], color=INK2, lw=.8)
    for i in range(4):
        arrow((X0 + i * (TW + TG) + TW / 2, 21.5), (X0 + i * (TW + TG) + TW / 2, 18))
    letters(fig, [(a, "a"), (b_, "b")])
    save(fig, 1, maps=True)


def fig2():
    m = pd.read_csv(T / "metrics_summary.csv")
    co = pd.read_csv(T / "comparability.csv")
    tu = pd.read_csv(T / "robustness_tuners.csv").query("part == 'tuner_seed'")
    fig = plt.figure(figsize=(W2, 150 * MM))
    top = fig.add_gridspec(1, 2, left=.165, right=.985, top=.94, bottom=.47, wspace=.06)
    bot = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], left=.165, right=.985, top=.35, bottom=.065, wspace=.25)
    cv = m[m.scheme == "cv"].set_index("model")
    order = sorted(LADDER, key=lambda k: cv.auc[k])
    axs = []
    for j, (sch, xl) in enumerate((("cv", "ROC-AUC, catchment folds"), ("lodo", "ROC-AUC, each district withheld"))):
        a = fig.add_subplot(top[j], sharey=axs[0] if axs else None)
        x = m[m.scheme == sch].set_index("model")
        bands(a, len(order))
        for i, k in enumerate(order):
            ci(a, i, x.auc[k], x.auc_lo[k], x.auc_hi[k], k)
            if k in COL:
                a.text(x.auc_hi[k] + .012, i, f"{x.auc[k]:.3f}", va="center", fontsize=6.3, color=INK, fontweight="bold")
        a.axvline(.5, color=INK2, lw=.6, ls=(0, (3, 2)), zorder=1)
        a.text(.51, len(order) - 1, "chance", fontsize=6, color=INK2, va="center")
        a.set_xlim(*AUC_LIM), a.set_ylim(-.6, len(order) - .4), a.set_xlabel(xl), a.grid(axis="y", visible=False)
        src(2, "ab"[j], x.loc[order, ["auc", "auc_lo", "auc_hi"]].rename(index=NAME).rename_axis("model").reset_index().assign(scheme=sch))
        axs.append(a)
    axs[0].set_yticks(range(len(order))), axs[0].set_yticklabels([NAME[k] for k in order])
    ladder_labels(axs[0], order, NAME)
    plt.setp(axs[1].get_yticklabels(), visible=False)
    fig.legend(handles=focus_handles() + [Line2D([], [], color="#8f8e88", marker="o", ls="-", lw=.8, ms=2.5, label="Other models")],
               loc="lower center", bbox_to_anchor=(.575, .955), ncol=5, columnspacing=1.4)
    # c: gains over the baseline by fold
    p = co.pivot_table(index=["protocol", "unit"], columns="model", values="auc")
    a = cax = fig.add_subplot(bot[0])
    rows, yt = [], []
    parts = (("cv", "Catchment"), ("lodo", "District"), ("blk", "5 km block"))
    for j, (pa, lab) in enumerate(parts):
        q = p.loc[pa]
        base = 2 * (len(parts) - 1 - j)
        if j % 2 == 0:
            a.axhspan(base - .5, base + 1.5, color=BAND, lw=0, zorder=0)
        for i, (e, m_) in enumerate((("hybrid", "hybrid"), ("expert_G", "physics_gnn"))):
            g = (q[e] - q.expert_X)
            lo = pd.Series({u: g.drop(u).mean() for u in g.index})
            y = base + 1 - i
            yt.append((y, f"{lab}, {'hybrid' if m_ == 'hybrid' else 'GNN'}"))
            a.scatter(g, np.full(len(g), y + .14), s=20, marker="o", color=COL[m_], edgecolor="white", linewidth=.4, zorder=3)
            a.scatter(lo, np.full(len(lo), y - .2), s=12, marker="s", facecolor="white", edgecolor=COL[m_], linewidth=.8, zorder=3)
            rows += [{"partition": lab, "comparison": f"{NAME[m_]} minus XGBoost baseline", "unit": u, "kind": k, "gain": v}
                     for k, s in (("single fold", g), ("fold left out (mean of the rest)", lo)) for u, v in s.items()]
    a.axvline(0, color=INK, lw=.7, zorder=1)
    a.set_yticks([y for y, _ in yt]), a.set_yticklabels([l for _, l in yt]), a.set_ylim(-.6, 2 * len(parts) - .4), a.grid(axis="y", visible=False)
    a.set_xlabel("ROC-AUC minus XGBoost baseline")
    a.text(.006, 1.01, "better than baseline \u2192", transform=a.get_xaxis_transform(), fontsize=6, color=INK2, va="bottom")
    a.text(-.006, 1.01, "\u2190 worse", transform=a.get_xaxis_transform(), fontsize=6, color=INK2, va="bottom", ha="right")
    a.legend(handles=[Line2D([], [], color=INK2, marker="o", ls="", ms=4.5, mec="white", label="Single fold"),
                      Line2D([], [], mfc="white", mec=INK2, marker="s", ls="", ms=3.8, mew=.8, label="Each fold left out (mean of the rest)")],
             loc="lower left", bbox_to_anchor=(0, 1.07), ncol=2, columnspacing=1.2)
    src(2, "c", pd.DataFrame(rows), "derived here from comparability.csv; hybrid rows equal hybrid_gain_partitions.csv")
    # d: tuner and seed on one catchment fold
    a = fig.add_subplot(bot[1])
    meth = [("woa", "Whale\noptimization"), ("tpe", "Tree-structured\nParzen"), ("random", "Random\nsearch")]
    off = {"xgb_full": -.25, "physics_gnn": 0, "hybrid": .25}
    rows = []
    bands(a, 3, horizontal=False)
    for k, o in off.items():
        for j, (me, _) in enumerate(meth):
            v = tu[tu.method == me]
            jit = np.linspace(-.06, .06, len(v))
            a.scatter(j + o + jit, v[k], s=20, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
            a.plot([j + o - .1, j + o + .1], [v[k].median()] * 2, color=INK, lw=.9, zorder=4)
            rows += [{"tuner": me, "seed": s, "model": NAME[k], "auc": z} for s, z in zip(v.seed, v[k])]
    a.set_xticks(range(3)), a.set_xticklabels([n for _, n in meth]), a.grid(axis="x", visible=False), a.set_xlim(-.5, 2.5)
    a.tick_params(axis="x", length=0)
    a.set_ylabel("ROC-AUC, one catchment fold")
    a.legend(handles=focus_handles(list(off)) + [Line2D([], [], color=INK, lw=.9, label="Median of five seeds")],
             loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.0)
    src(2, "d", pd.DataFrame(rows))
    letters(fig, [(axs[0], "a"), (axs[1], "b"), (cax, "c"), (a, "d")])
    save(fig, 2)


def fig3(t, sc):
    fa = pd.read_csv(T / "forward_controls.csv").set_index("model")
    fb = pd.read_csv(T / "forward_a01.csv").set_index("model")
    keep = (t.positive == 0).to_numpy()
    tt = t[keep].reset_index(drop=True)
    pts, area = tt.fwd2023_points.to_numpy(float), tt.area_ha.to_numpy(float)
    fig = plt.figure(figsize=(W2, 166 * MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[.62, 1, .045], left=.06, right=.99, top=.975, bottom=.005, hspace=.17, wspace=.32)
    gm = gs[1, :].subgridspec(1, 2, wspace=.04)
    # a: success-rate curves
    a = fig.add_subplot(gs[0, 0])
    rows, caps = [], {}
    for k in FOCUS:
        o = np.argsort(-sc[k][keep], kind="stable")
        R = C.Ranked(sc[k][keep])
        A, P = R.sums(np.ones(len(tt)), area)[0], R.sums(np.ones(len(tt)), pts)[0]
        xs, ys = np.r_[0, np.cumsum(A) / A.sum()], np.r_[0, np.cumsum(P) / P.sum()]
        c10 = np.interp(.1, xs, ys)
        assert abs(c10 - fb.cap10[k]) < 1e-6, (k, c10, fb.cap10[k])
        a.plot(xs, ys, color=COL[k], lw=1.5)
        a.scatter([.1], [c10], s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.5, zorder=3)
        caps[k] = c10
        g = np.linspace(0, 1, 201)
        rows += [{"model": NAME[k], "share_of_hill_area": x, "share_of_2023_landslides": y} for x, y in zip(g, np.interp(g, xs, ys))]
    lo3, hi3 = min(caps[k] for k in FOCUS[:3]), max(caps[k] for k in FOCUS[:3])
    a.text(.085, caps["fos_cal"], f"{caps['fos_cal']:.0%}", fontsize=6, color=INK, ha="right", va="center", path_effects=HALO)
    a.text(.125, lo3 - .025, f"{lo3:.0%}\u2013{hi3:.0%}", fontsize=6, color=INK, ha="left", va="top", path_effects=HALO)
    a.plot([0, 1], [0, 1], color=INK2, lw=.5, ls="--")
    a.text(.62, .57, "random map", rotation=45, rotation_mode="anchor", fontsize=6, color=INK2, ha="center")
    a.axvline(.1, color=INK2, lw=.4, ls=":")
    a.text(.115, .97, "top 10%\nof hill area", fontsize=6, color=INK2, va="top")
    a.set_xlim(0, 1), a.set_ylim(0, 1), a.set_aspect("equal", adjustable="box")
    a.set_xlabel("Share of hill area, ranked most susceptible first"), a.set_ylabel("Share of 2023 landslides captured")
    a.legend(handles=focus_handles(), loc="lower right")
    src(3, "a", pd.DataFrame(rows), "derived here from the S16 all-data scores; top-10 % capture equals forward_a01.csv cap10")
    # b: ROC-AUC of every model scored on the storm
    b = fig.add_subplot(gs[0, 1])
    ms = [k for k in LADDER if k in fa.index or k in fb.index]
    v = pd.concat([fb.loc[[k for k in ms if k in fb.index], ["auc", "auc_lo", "auc_hi"]], fa.loc[[k for k in ms if k not in fb.index], ["auc", "auc_lo", "auc_hi"]]])
    v = v.sort_values("auc")
    bands(b, len(v))
    for i, k in enumerate(v.index):
        ci(b, i, v.auc[k], v.auc_lo[k], v.auc_hi[k], k)
        if k in COL:
            b.text(v.auc_hi[k] + .007, i, f"{v.auc[k]:.3f}", va="center", fontsize=6.3, color=INK, fontweight="bold")
    b.axvline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    b.text(.505, len(v) - 1, "chance", fontsize=6, color=INK2, va="center")
    b.set_yticks(range(len(v))), b.set_yticklabels([NAME[k] + (" *" if k in ("gcn", "sage", "rgcn") else "") for k in v.index])
    ladder_labels(b, list(v.index), NAME)
    b.set_xlim(.4, .9), b.set_ylim(-.6, len(v) - .4), b.grid(axis="y", visible=False), b.set_xlabel("ROC-AUC on the 2023 inventory (95% interval)")
    b.text(.99, .015, "* settings of the best catchment\nfold, no new search", transform=b.transAxes, ha="right", va="bottom", fontsize=6, color=INK2)
    src(3, "b", v.rename(index=NAME).rename_axis("model").reset_index())
    # c, d: Bandarban, zoomed to the 2023 landslides
    adm, cht = districts()
    bd = cht[cht.district == "Bandarban"]
    ins = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg").query("source == 'nasa_open_2023'")
    inb = ins[ins.within(bd.geometry.iloc[0])]
    gx_, gy_ = ins.geometry.centroid.x, ins.geometry.centroid.y
    px, py = inb.geometry.centroid.x, inb.geometry.centroid.y
    cx_, cy_, half = (px.quantile(.01) + px.quantile(.99)) / 2, (py.quantile(.01) + py.quantile(.99)) / 2, 4000 + max(px.quantile(.99) - px.quantile(.01), py.quantile(.99) - py.quantile(.01)) / 2
    bounds = (cx_ - half, cy_ - half, cx_ + half, cy_ + half)
    f = 2  # 60 m: about 250 dpi at print width, and keeps the PDF small
    nid, _ = nodes_grid(f, bounds)
    nmax = int(t.node.max())
    classes = [(0, .1, "Top 10%"), (.1, .2, "10-20%"), (.2, .5, "20-50%"), (.5, 1.01, "Lower 50%")]
    cm = ListedColormap(["#3f007d", "#807dba", "#bcbddc", "#efedf5"])
    rows = []
    for j, k in enumerate(("xgb_full", "physics_gnn")):
        s = sc[k]
        o = np.argsort(-s[keep], kind="stable")
        cum = np.cumsum(area[o]) / area.sum()
        cuts = [s[keep][o][np.searchsorted(cum, q)] for q in (.1, .2, .5)]
        cls = np.digitize(-s, -np.array(cuts), right=False)  # 0 = top 10 %, ranked over the whole region
        img = by_node(nid, pd.Series(cls, index=t.node.to_numpy()), nmax)
        ax = fig.add_subplot(gm[j])
        ext, _ = basemap(ax, f, bounds, adm=adm)
        rgba = cm(np.nan_to_num(img, nan=0).astype(int))
        rgba[..., 3] = np.where(np.isfinite(img), .82, 0)
        ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=1.5)
        cht.boundary.plot(ax=ax, color="white", lw=1.0, zorder=2.5), cht.boundary.plot(ax=ax, color=INK2, lw=.5, zorder=2.6)
        sel = (gx_ > ext[0]) & (gx_ < ext[1]) & (gy_ > ext[2]) & (gy_ < ext[3])
        ax.scatter(gx_[sel], gy_[sel], s=1.6, color=INK, edgecolor="white", lw=.15, zorder=4)
        mapax(ax, ext)
        label(ax, .03, .97, NAME[k], ha="left", va="top", style="normal", fontweight="bold", color=COL[k], fontsize=6.5)
        rows += [{"model": NAME[k], "class": lab, "hill_area_share_region": min(hi, 1) - lo,
                  "bandarban_2023_points_in_class": int(tt.fwd2023_points[(tt.district == "Bandarban").to_numpy() & (cls[keep] == i)].sum())}
                 for i, (lo, hi, lab) in enumerate(classes)]
        if j == 0:
            c_ = ax
            scalebar(ax, 5, x=.05, y=.04), north(ax, .93, .86)
            lo_ = ax.inset_axes([.73, .02, .25, .36])
            cht.plot(ax=lo_, color="#e8e6e1", edgecolor="white", lw=.4)
            bd.plot(ax=lo_, color="#b9b6ae", edgecolor="white", lw=.4)
            lo_.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fc="none", ec=INK, lw=.8))
            lo_.set_xticks([]), lo_.set_yticks([]), lo_.set_aspect("equal"), lo_.set_facecolor("white")
            lo_.text(.5, .02, "Bandarban", transform=lo_.transAxes, ha="center", va="bottom", fontsize=5, color=INK2, style="italic")
            for s_ in lo_.spines.values():
                s_.set_linewidth(.4), s_.set_color(INK2)
        else:
            d_ = ax
    lg = fig.add_subplot(gs[2, :])
    lg.axis("off")
    lg.legend(handles=[Patch(fc=cm(i), alpha=.82, ec=INK2, lw=.3, label=l) for i, (_, _, l) in enumerate(classes)] +
              [Line2D([], [], color=INK, marker="o", mec="white", mew=.2, ls="", ms=2.6, label="2023 landslide")],
              loc="center", ncol=5, title="Share of hill area over the whole region, most susceptible first", title_fontsize=5.8, handlelength=1.2,
              handleheight=.9, columnspacing=1.4)
    src(3, "cd", pd.DataFrame(rows), "classes ranked over all hill nodes of the region by hill area; points of the cleaned NASA 2023 inventory")
    letters(fig, [(a, "a"), (b, "b"), (c_, "c"), (d_, "d")])
    save(fig, 3, maps=True)


def fig4():
    co = pd.read_csv(T / "comparability.csv")
    m = pd.read_csv(T / "metrics_summary.csv").set_index(["scheme", "model"])
    td = pd.read_csv(T / "transfer_districts.csv")
    ao = pd.read_csv(T / "transfer_aoa.csv").set_index("district")
    fig = plt.figure(figsize=(W2, 80 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.3, .75], left=.06, right=.99, top=.8, bottom=.15, wspace=.32)
    a = fig.add_subplot(gs[0])
    des = [("rnd", "Random\n70:30"), ("blk", "5 km\nblock"), ("cv", "Catchment"), ("lodo", "District")]
    lp = co[co.model == "location_proxy"]
    rows = []
    for i, (p, _) in enumerate(des):
        v = lp[lp.protocol == p].auc
        if i % 2 == 0:
            a.axvspan(i - .5, i + .5, color=BAND, lw=0, zorder=0)
        a.scatter(np.full(len(v), i - .2), v, s=11, facecolor="white", edgecolor="#8f8e88", linewidth=.7, zorder=2)
        a.plot([i - .33, i - .07], [v.mean()] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=3)
        rows += [{"design": p, "model": "location-only control", "unit": u, "auc": z} for u, z in zip(lp[lp.protocol == p].unit, v)]
        rows.append({"design": p, "model": "location-only control", "unit": "mean", "auc": v.mean()})
        for j, k in enumerate(("xgb_full", "physics_gnn", "hybrid")):
            if p == "rnd":
                continue
            z = co[(co.protocol == p) & (co.model == {"xgb_full": "expert_X", "physics_gnn": "expert_G", "hybrid": "hybrid"}[k])].auc.mean() if p == "blk" else m.loc[(p, k), "auc"]
            a.scatter([i + .05 + j * .12], [z], s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
            rows.append({"design": p, "model": NAME[k], "unit": "mean", "auc": z})
    a.axhline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    a.text(1, .505, "chance", transform=a.get_yaxis_transform(), fontsize=6, color=INK2, ha="right", va="bottom")
    a.set_xticks(range(4)), a.set_xticklabels([l for _, l in des]), a.set_ylim(*AUC_LIM), a.set_ylabel("ROC-AUC"), a.grid(axis="x", visible=False)
    a.set_xlim(-.5, 3.5), a.tick_params(axis="x", length=0)
    a.legend(handles=[Line2D([], [], color=INK, ls="-", lw=1.4, label="Location-only control, mean"),
                      Line2D([], [], mfc="white", mec="#8f8e88", marker="o", ls="", ms=3.5, label="Location-only control, single fold")],
             loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1)
    src(4, "a", pd.DataFrame(rows), "block means of the three models from comparability.csv; catchment and district from metrics_summary.csv")
    b = fig.add_subplot(gs[1])
    rows = []
    for j, k in enumerate(FOCUS):
        v = td[td.model == k].set_index("district").auc_lodo.reindex(DISTRICTS)
        b.scatter(np.arange(5) + (j - 1.5) * .17, v, s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
        rows += [{"district": d, "model": NAME[k], "auc": z} for d, z in v.items()]
    bands(b, 5, horizontal=False)
    b.axhline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    b.text(1, .505, "chance", transform=b.get_yaxis_transform(), fontsize=6, color=INK2, ha="right", va="bottom")
    b.set_xticks(range(5)), b.set_xticklabels([d.replace("Khagrachhari", "Khagra-\nchhari").replace("Cox's Bazar", "Cox's\nBazar") for d in DISTRICTS])
    b.set_ylim(*AUC_LIM), b.set_xlim(-.5, 4.5), b.set_ylabel("ROC-AUC, district withheld"), b.grid(axis="x", visible=False), b.tick_params(axis="x", length=0)
    fig.legend(handles=focus_handles(), loc="lower center", bbox_to_anchor=(.6, .9), ncol=4, columnspacing=1.4)
    src(4, "b", pd.DataFrame(rows))
    c = fig.add_subplot(gs[2])
    cb = td[td.district == "Cox's Bazar"].set_index("model")
    rows = []
    for j, k in enumerate(FOCUS):
        x = np.array([0, 1]) + (j - 1.5) * .07
        y = [cb.auc_aoa_in[k], cb.auc_aoa_out[k]]
        c.plot(x, y, color=COL[k], lw=1.2, zorder=2)
        c.scatter(x, y, s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
        rows += [{"model": NAME[k], "inside_auc": y[0], "outside_auc": y[1]}]
    r = ao.loc["Cox's Bazar"]
    c.set_xticks([0, 1]), c.set_xticklabels([f"Inside\n({int(r.pos_inside)} landslide\nunits)", f"Outside\n({int(r.pos_outside)} landslide\nunits)"])
    c.axhline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    c.text(1, .505, "chance", transform=c.get_yaxis_transform(), fontsize=6, color=INK2, ha="right", va="bottom")
    c.set_xlim(-.4, 1.4), c.set_ylim(*AUC_LIM), c.set_ylabel("ROC-AUC, Cox's Bazar withheld"), c.grid(axis="x", visible=False), c.tick_params(axis="x", length=0)
    c.text(.5, .03, f"{1 - r.share_landslides_inside:.0%} of landslide units lie\noutside the area of applicability", transform=c.transAxes, ha="center", fontsize=6, color=INK2)
    src(4, "c", pd.DataFrame(rows).assign(landslide_units_inside=int(r.pos_inside), landslide_units_outside=int(r.pos_outside)))
    letters(fig, [(a, "a"), (b, "b"), (c, "c")])
    save(fig, 4)


def fig5():
    st = stack_cv()
    gsh = pd.read_csv(T / "gate_shares.csv").query("group == 'all'")
    r11 = pd.read_csv(T / "r11_stable_saturated.csv")
    pc = pd.read_csv(T / "physical_consistency.csv").query("scheme == 'cv'").set_index("model")
    f = 3
    nid, _ = nodes_grid(f)
    adm, cht = districts()
    dom = pd.Series(np.argmax(st[["wG", "wX", "wF"]].to_numpy(), 1), index=st.index)
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = fig.add_gridspec(3, 2, width_ratios=[.42, .58], height_ratios=[.5, .95, 1.45], left=.01, right=.985, top=.975, bottom=.075, hspace=.55, wspace=.36)
    a = fig.add_subplot(fig.add_gridspec(1, 1, left=.01, right=.4, top=.975, bottom=.12)[0])
    ext, _ = basemap(a, f, adm=adm)
    img = by_node(nid, dom, int(max(dom.index.max(), nid.max())))
    rgba = ListedColormap([COL[EXPERT[e]] for e in "GXF"])(np.nan_to_num(img, nan=0).astype(int))
    rgba[..., 3] = np.where(np.isfinite(img), .9, 0)
    a.imshow(rgba, extent=ext, interpolation="nearest", zorder=1.5)
    cht.boundary.plot(ax=a, color="white", lw=.9, zorder=2.5), cht.boundary.plot(ax=a, color=INK2, lw=.45, zorder=2.6)
    for d, (dx, dy) in {"Khagrachhari": (0, 6e3), "Rangamati": (14e3, 4e3), "Chattogram": (-14e3, 0), "Bandarban": (14e3, -14e3), "Cox's Bazar": (-6e3, 6e3)}.items():
        p_ = cht[cht.district == d].geometry.iloc[0].representative_point()
        label(a, p_.x + dx, p_.y + dy, d, frac=False)
    label(a, .14, .5, "Bay of\nBengal", color="#6d8597", path_effects=[])
    scalebar(a, 25, x=.06, y=.035), north(a, .92, .9)
    a.legend(handles=[Patch(fc=COL[EXPERT[e]], alpha=.9, label=NAME[EXPERT[e]]) for e in "GXF"], loc="upper left", bbox_to_anchor=(-.01, -.01), borderaxespad=0,
             title="Expert with the largest gate weight", title_fontsize=5.8, handlelength=1, handleheight=.8, alignment="left")
    src(5, "a", dom.map({0: "physics-guided GNN", 1: "XGBoost baseline", 2: "factor of safety"}).value_counts().rename_axis("dominant_expert").rename("catchment_test_nodes").reset_index())
    # b: gate shares
    b = fig.add_subplot(gs[0, 1])
    sets = [("hill area", "Hill area"), ("hybrid top 10 %", "Hybrid's top 10%"), ("landslide nodes", "Landslide units")]
    for i, (s, lab) in enumerate(sets):
        left = 0
        for e in "GXF":
            v = float(gsh[(gsh.set == s) & (gsh.expert == e)].share.iloc[0])
            b.barh(2 - i, v, left=left, height=.66, color=COL[EXPERT[e]], edgecolor="white", linewidth=1.0)
            if v > .06:
                b.text(left + v / 2, 2 - i, f"{v:.0%}", ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK)
            left += v
    b.set_yticks([2, 1, 0]), b.set_yticklabels([l for _, l in sets]), b.set_xlim(0, 1), b.grid(False), b.set_xlabel("Share of slope units, by expert with the largest weight")
    b.spines["left"].set_visible(False)
    b.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    src(5, "b", gsh[["set", "expert", "share", "mean_weight"]].assign(expert=lambda d: d.expert.map(lambda e: NAME[EXPERT[e]])))
    # c: unstable when saturated
    c = fig.add_subplot(gs[1, 1])
    r11 = r11.assign(lab=lambda d: d.road_distance.str.replace(" m", " m") + ", " + d.hill_cutting.str.replace(r" \(>2 m\)", "", regex=True))
    for i, r in enumerate(r11.itertuples()):
        y = len(r11) - 1 - i
        ul, ua = 1 - r.share_landslides_on_stable_saturated, 1 - r.share_nodes_stable_saturated
        if y % 2 == 0:
            c.axhspan(y - .5, y + .5, color=BAND, lw=0, zorder=0)
        c.plot([ua, ul], [y, y], color=GRAY, lw=1.4, zorder=1, solid_capstyle="butt")
        c.scatter([ul], [y], s=FS, color=INK, edgecolor="white", linewidth=.4, zorder=3)
        c.scatter([ua], [y], s=FS, facecolor="white", edgecolor=INK, linewidth=.9, zorder=3)
        c.text(ul + .018, y, f"{ul / ua:.1f}\u00d7", fontsize=6, color=INK2, ha="left", va="center")
    c.set_yticks(range(len(r11))), c.set_yticklabels(r11.lab[::-1].str.replace("<", "< ").str.replace(">", "> ")), c.set_xlim(0, .8), c.grid(axis="y", visible=False)
    c.set_ylim(-.6, len(r11) - .4)
    c.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    c.set_xlabel("Share unstable when saturated (calibrated strengths)"), c.text(-.02, 1.02, "Road distance, hill cutting", transform=c.transAxes, ha="right", fontsize=6, color=INK2)
    c.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", ms=5, mec="white", label="Landslide units"),
                      Line2D([], [], mfc="white", mec=INK, marker="o", ls="", ms=5, label="All slope units"),
                      Line2D([], [], ls="", label="n\u00d7 = ratio")], loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, columnspacing=1.0, handletextpad=.2)
    src(5, "c", r11.assign(share_landslides_unstable=1 - r11.share_landslides_on_stable_saturated, share_nodes_unstable=1 - r11.share_nodes_stable_saturated).drop(columns=["lab"]))
    # d: very safe share and density
    sub = gs[2, 1].subgridspec(1, 2, width_ratios=[1.2, 1], wspace=.07)
    d1, d2 = fig.add_subplot(sub[0]), None
    d2 = fig.add_subplot(sub[1], sharey=d1)
    ks = sorted([k for k in LADDER if k in pc.index], key=lambda k: pc.share_very_safe[k])
    bands(d1, len(ks)), bands(d2, len(ks))
    for i, k in enumerate(ks):
        ci(d1, i, pc.share_very_safe[k], pc.share_lo[k], pc.share_hi[k], k, size=22)
        f_ = k in COL
        c_ = COL[k] if f_ else "#8f8e88"
        a_, b_ = pc.density_very_safe_per_km2[k], pc.density_rest_per_km2[k]
        d2.plot([a_, b_], [i, i], color=c_, lw=.8 if f_ else .5, alpha=.6, zorder=2)
        d2.scatter([a_], [i], s=22 if f_ else OS, color=c_, marker=MK[k] if f_ else "o", edgecolor="white", linewidth=.4, zorder=3)
        d2.scatter([b_], [i], s=22 if f_ else OS, facecolor="white", edgecolor=c_, marker=MK[k] if f_ else "o", linewidth=.8, zorder=3)
    d1.set_yticks(range(len(ks))), d1.set_yticklabels([NAME[k] for k in ks], fontsize=6)
    ladder_labels(d1, ks, NAME)
    d1.set_ylim(-.6, len(ks) - .4), d1.grid(axis="y", visible=False), d2.grid(axis="y", visible=False)
    plt.setp(d2.get_yticklabels(), visible=False)
    d1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}")), d1.set_xlim(0, .75)
    d1.set_xlabel("Top 10% on very safe slopes\n(95% interval)"), d2.set_xlabel("Landslides per km²\nin the top 10%")
    d2.legend(handles=[Line2D([], [], color=INK2, marker="o", ls="", ms=4.5, mec="white", label="Very safe part"), Line2D([], [], mfc="white", mec=INK2, marker="o", ls="", ms=4.5, label="Rest")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=.8)
    src(5, "d", pc.loc[ks, ["share_very_safe", "share_lo", "share_hi", "density_very_safe_per_km2", "density_rest_per_km2"]].rename(index=NAME).rename_axis("model").reset_index())
    letters(fig, [(a, "a"), (b, "b"), (c, "c"), (d1, "d")])
    save(fig, 5, maps=True)


def fig6():
    bt = pd.read_csv(T / "daily_bootstrap.csv")
    cf = pd.read_csv(T / "daily_coefs.csv").set_index("form").loc["comb"]
    ls = pd.read_csv(T / "daily_lead_summary.csv").query("year == '2018-2026'").set_index("model")
    pt = pd.read_csv(T / "daily_published_thresholds.csv").query("period == 'held-out 2024-26' and rain == 'qm'")
    ds = pd.read_csv(T / "daily_scores.csv").query("period == 'held-out 2024-26'").set_index("model")
    dd = pd.read_parquet(sorted(glob.glob(str(ROOT / "runs/*_S19_daily_hazard")))[-1] + "/daily_scores.parquet")  # latest S19 run, as in the tables
    st = stack_cv()
    DN = {"comb": "Coupled model", "ari7": "Rainfall index", "lhasa_max": "LHASA v2", "XGB_r": "XGBoost on rainfall", "XGB_rs": "XGBoost + soil moisture",
          "LR_r": "Logistic on rainfall", "LR_rs": "Logistic + soil moisture"}
    fig = plt.figure(figsize=(W2, 135 * MM))
    g1 = fig.add_gridspec(1, 2, width_ratios=[1, 1], left=.275, right=.985, top=.93, bottom=.6, wspace=.3)
    g2 = fig.add_gridspec(1, 2, width_ratios=[.8, 1.2], left=.12, right=.985, top=.44, bottom=.075, wspace=.25)
    gs = [[g1[0], g1[1]], [g2[0], g2[1]]]
    a = fig.add_subplot(gs[0][0])
    a.axvline(0, color=INK, lw=.7)
    pairs = [("comb", "lhasa_max"), ("ari7", "lhasa_max"), ("comb", "ari7"), ("comb", "XGB_r"), ("XGB_rs", "XGB_r"), ("LR_rs", "LR_r")]
    rows = []
    for j, (p, lab, mk, col) in enumerate((("held-out 2024-26", "Held out, 2024-2026", "o", COL["hybrid"]), ("LOYO 2015-2026", "Year by year, 2015-2026", "s", INK2))):
        q = bt[bt.period == p].set_index(["a", "b"])
        for i, ab in enumerate(pairs):
            r = q.loc[ab]
            y = len(pairs) - i + (.16 if j == 0 else -.16)
            if j == 0 and i % 2 == 0:
                a.axhspan(len(pairs) - i - .5, len(pairs) - i + .5, color=BAND, lw=0, zorder=0)
            a.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.3, solid_capstyle="butt")
            a.scatter([r["diff"]], [y], s=22, marker=mk, color=col, edgecolor="white", linewidth=.4, zorder=3, label=lab if i == 0 else None)
            rows.append({"period": lab, "comparison": f"{DN[ab[0]]} minus {DN[ab[1]]}", "diff": r["diff"], "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "p_holm": r.p_holm})
    a.set_yticks([len(pairs) - i for i in range(len(pairs))]), a.set_yticklabels([f"{DN[x]} − {DN[y]}" for x, y in pairs], fontsize=6.3)
    a.set_ylim(.5, len(pairs) + .5)
    a.grid(axis="y", visible=False), a.set_xlabel("Difference in district-day ROC-AUC (95% interval)")
    a.legend(loc="lower right", bbox_to_anchor=(1, .1))
    a.text(.98, .02, "first model better \u2192", transform=a.transAxes, fontsize=6, color=INK2, ha="right", va="bottom")
    src(6, "a", pd.DataFrame(rows))
    # b: hazard against the rainfall index
    b = fig.add_subplot(gs[0][1])
    lv = st.hybrid.quantile([.5, .9, .99])
    ari = np.linspace(0, 200, 201)
    A = np.log1p(ari)
    rows = []
    for (q, L), col in zip(lv.items(), ("#9ecae1", "#3182bd", "#08306b")):
        h = 1 / (1 + np.exp(-(cf.b0 + cf.A * A + cf.L * L + cf.AL * A * L)))
        b.plot(ari, h, color=col, lw=1.6, label={.5: "Median", .9: "90th percentile", .99: "99th percentile"}[q])
        rows += [{"susceptibility_percentile": q, "hybrid_logit": L, "ari7_mm": x, "hazard": z} for x, z in zip(ari[::10], h[::10])]
    b.legend(loc="lower right", title="Hybrid susceptibility", alignment="left")
    b.set_yscale("log"), b.set_xlim(0, 200), b.set_xlabel("7-day antecedent rainfall index (mm)"), b.set_ylabel("Node-day hazard\n(case-control scale)")
    src(6, "b", pd.DataFrame(rows), f"logit = {cf.b0:.3f} + {cf.A:.3f} A + {cf.L:.3f} L + {cf.AL:.3f} A L, A = log(1 + index), L = catchment-fold hybrid logit (percentiles over catchment test nodes)")
    # c: alert timing
    c = fig.add_subplot(gs[1][0])
    parts = [("ahead", "Ahead", "#08519c"), ("same_day", "Same day", "#6baed6"), ("late", "Late", "#c6dbef"), ("missed", "Missed", "#d9d9d9")]
    ms = ["comb", "ari7", "lhasa_max"]
    rows = []
    for i, k in enumerate(ms):
        left = 0
        for col, lab, co in parts:
            v = ls.loc[k, col]
            c.barh(2 - i, v, left=left, height=.58, color=co, edgecolor="white", linewidth=1.0, label=lab if i == 0 else None)
            if v >= 3:
                c.text(left + v / 2, 2 - i, f"{v:.0f}", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white" if col in ("ahead",) else INK)
            left += v
            rows.append({"model": DN[k], "timing": lab, "events": int(v)})
    c.set_yticks([2, 1, 0]), c.set_yticklabels([DN[k] for k in ms]), c.grid(False), c.set_xlim(0, ls.events["comb"]), c.spines["left"].set_visible(False)
    c.set_xlabel(f"Landslide events, 2018-2026 (n = {int(ls.events['comb'])})")
    c.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1, columnspacing=1.0)
    src(6, "c", pd.DataFrame(rows))
    # d: detection against false alarms, held-out years
    d = fig.add_subplot(gs[1][1])
    h = dd[dd.year >= 2024]
    dy = h.groupby("district").year.nunique().sum()
    y = h.trigger.to_numpy(bool)
    rows = []
    for k, col, lab in (("comb", COL["hybrid"], "Coupled model"), ("lhasa_max", GRAY, "LHASA v2")):
        s = h[k].to_numpy()
        thr = np.unique(s)[::-1]
        det = np.array([(s[y] >= t_).mean() for t_ in thr])
        fa = np.array([(s[~y] >= t_).sum() / dy for t_ in thr])
        k_ = fa <= 30
        d.plot(np.r_[0, fa[k_]], np.r_[0, det[k_]], color=col, lw=1.6 if col != GRAY else 1.2, drawstyle="steps-post")
        up = col == GRAY  # LHASA above its line, the coupled model below its line
        d.text(29.6, det[k_][-1] + .012, lab, fontsize=6.3, color=INK, ha="right", va="bottom", fontweight="bold", path_effects=HALO)
        g = np.unique(np.r_[0, fa[k_]])
        rows += [{"model": lab, "false_alarm_days_per_district_year": x, "share_of_landslide_days_detected": float(np.max(det[k_][fa[k_] <= x], initial=0))} for x in g[::max(1, len(g) // 150)]]
    short = {"Ahmed 2015 r1>=96 or r2>=185": "24 h ≥ 96 or 48 h ≥ 185 mm", "GSB r1>=200": "24 h ≥ 200 mm", "GSB r3>=350": "72 h ≥ 350 mm",
             "Emberson 2021 ARI7>=34": "Index ≥ 34 mm", "Emberson 2021 ARI7>=80": "Index ≥ 80 mm", "Khan 2012 r1>40": "24 h > 40 mm",
             "Roy 2022 r1>=57.4": "24 h ≥ 57.4 mm", "Roy 2022 r3>=130": "72 h ≥ 130 mm", "Roy 2022 r5>=210": "120 h ≥ 210 mm", "Roy 2022 any of three": "Any of three (Roy)"}
    d.scatter(pt.false_alarm_days_per_district_yr, pt.hit_rate, s=20, marker="X", color=INK, edgecolor="white", linewidth=.4, zorder=4, label="Published thresholds")
    off = {"Emberson 2021 ARI7>=34": (-3, 3, "right"), "Roy 2022 any of three": (3, -9, "left"), "GSB r1>=200": (3, 2, "left"), "Khan 2012 r1>40": (3, -8, "left"), "Roy 2022 r5>=210": (-3, -3, "right"), "GSB r3>=350": (3, 1, "left")}
    for r in pt.itertuples():
        dx, dy_, ha = off.get(r.rule, (3, -1, "left"))
        d.annotate(short[r.rule], (r.false_alarm_days_per_district_yr, r.hit_rate), xytext=(dx, dy_), textcoords="offset points", fontsize=5.6, color=INK2, ha=ha, path_effects=HALO)
    d.set_xlim(0, 30), d.set_ylim(0, 1.02), d.set_xlabel("False-alarm days per district-year, 2024-2026"), d.set_ylabel("Share of landslide days detected")
    d.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}")), d.legend(loc="lower right")
    src(6, "d", pd.DataFrame(rows), f"derived here from the S19 district-day scores, held-out 2024-2026 ({int(y.sum())} landslide days, {dy} district-years); coupled model ROC-AUC {ds.auc['comb']:.3f} in daily_scores.csv")
    src(6, "d", pt[["rule", "hit_rate", "false_alarm_days_per_district_yr"]].assign(label=lambda x: x.rule.map(short)))
    letters(fig, [(a, "a"), (b, "b"), (c, "c"), (d, "d")])
    save(fig, 6)


def figS1():
    """Supplementary Fig. S1 (S20 Fig. 5 redrawn): the ten robustness checks. Tuner-and-seed scores are Fig. 2d and the
    fold gains Fig. 2c, so they are not repeated."""
    rb = pd.read_csv(T / "robustness.csv")
    va = pd.read_csv(T / "robustness_variants.csv").query("check != 'K00'")
    tu = pd.read_csv(T / "robustness_tuners.csv")
    en = pd.read_csv(T / "robustness_ensembles.csv")
    fig = plt.figure(figsize=(W2, 150 * MM))
    top = fig.add_gridspec(1, 2, width_ratios=[1, 1.0], left=.01, right=.955, top=.925, bottom=.56, wspace=.4)
    bot = fig.add_gridspec(1, 2, width_ratios=[1, 1], left=.15, right=.99, top=.42, bottom=.075, wspace=.25)
    # a: verdicts
    a = fig.add_subplot(top[0])
    a.axis("off"), a.set_xlim(0, 100), a.set_ylim(-.7, 11)
    cols = [(0, "Check", "left"), (43, "Verdict", "left"), (63, "Hybrid first\nin every\nvariant", "center"), (80, "Gain sign\nkept", "center"), (95, "Intervals\nexcluding 0", "center")]
    for x, h, ha in cols:
        a.text(x, 10.9, h, fontweight="bold", fontsize=5.3, ha=ha, va="top", linespacing=1.1)
    a.plot([0, 100], [9.6, 9.6], color=INK2, lw=.5)
    yes = lambda v: "yes" if v is True or v == "True" or v == 1 else "no"
    for i, r in enumerate(rb.itertuples()):
        y = 9 - i
        run = r.verdict != "Not run"
        col = INK if run else GRAY
        a.text(0, y, f"{i + 1}. {r.name}", fontsize=5.5, va="center", color=col)
        if run:
            a.text(43, y, r.verdict, fontsize=5.5, va="center", color="#B2182B" if r.verdict == "Fail" else INK, fontweight="bold")
            a.text(63, y, yes(r.hybrid_first_all), fontsize=5.5, va="center", ha="center")
            a.text(80, y, yes(r.gain_sign_kept), fontsize=5.5, va="center", ha="center")
            a.text(95, y, f"{r.share_ci_excl_zero:.0%}", fontsize=5.5, va="center", ha="center")
        else:
            a.text(43, y, "Not run", fontsize=5.5, va="center", color=GRAY)
    a.plot([0, 100], [-.55, -.55], color=INK2, lw=.5)
    src("S1", "a", rb.drop(columns=["evidence"]))
    # b: variants of checks 1-3
    b = fig.add_subplot(top[1])
    b.axvline(0, color=INK, lw=.7)
    vs = list(dict.fromkeys(va.sort_values(["check", "variant"]).variant))
    bands(b, len(vs), start=1)
    for j, (sch, lab, mk, col) in enumerate((("cv", "Catchment folds", "o", COL["hybrid"]), ("lodo", "District withheld", "s", INK2))):
        q = va[va.scheme == sch].set_index("variant")
        for i, v in enumerate(vs):
            if v not in q.index:
                continue
            y = len(vs) - 1 - i + (.17 if j == 0 else -.17)
            r = q.loc[v]
            b.plot([r.gain_lo, r.gain_hi], [y, y], color=col, lw=1.3, solid_capstyle="butt")
            b.scatter([r.gain], [y], s=22, marker=mk, color=col, edgecolor="white", linewidth=.4, zorder=3, label=lab if i == 0 else None)
            b.text(1.015, y, f"{int(r.hybrid_rank)}", transform=b.get_yaxis_transform(), va="center", fontsize=6, color=INK)
    b.text(1.015, 1.0, "Hybrid\nrank", transform=b.transAxes, fontsize=6, color=INK2, va="bottom", linespacing=1.1)
    lab = {"steep >= 20 deg": "Steep slopes (≥ 20°)", "natural slopes": "Natural slopes", "modified slopes": "Modified slopes",
           "near negatives 20-200 m": "Negatives 20-200 m away", "far negatives > 200 m": "Negatives > 200 m away",
           "reactivated landslides": "Reactivated landslides", "first-time landslides": "First-time landslides"}
    b.set_yticks(range(len(vs))), b.set_yticklabels([lab.get(v, v) for v in vs[::-1]]), b.grid(axis="y", visible=False), b.set_ylim(-.5, len(vs) - .5)
    b.set_xlabel("Hybrid minus XGBoost baseline, ROC-AUC (95% interval)"), b.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.2)
    src("S1", "b", va.drop(columns=[]).assign(variant=lambda d: d.variant.map(lambda v: lab.get(v, v))))
    # c: tuner, seed and ensemble size on fold cv0
    c = fig.add_subplot(bot[0])
    c.axvline(0, color=INK, lw=.7)
    x = tu.sort_values(["part", "method", "seed", "members"], ascending=[False, True, True, True]).reset_index(drop=True)
    tn = {"woa": "Whale", "tpe": "TPE", "random": "Random"}
    labs = []
    for i, r in enumerate(x.itertuples()):
        y = len(x) - 1 - i
        ens = r.part == "members"
        col = INK2 if ens else COL["hybrid"]
        if i % 2 == 0:
            c.axhspan(y - .5, y + .5, color=BAND, lw=0, zorder=0)
        c.plot([r.gain_lo, r.gain_hi], [y, y], color=col, lw=1.1, solid_capstyle="butt")
        c.scatter([r.gain], [y], s=18, marker="s" if ens else "o", color=col, edgecolor="white", linewidth=.4, zorder=3)
        labs.append(f"{tn[r.method]}, seed {r.seed}" + (f", {r.members} member{'s' if r.members > 1 else ''}" if ens else ""))
    c.set_yticks(range(len(x))), c.set_yticklabels(labs[::-1], fontsize=6), c.grid(axis="y", visible=False), c.set_ylim(-.5, len(x) - .5)
    c.set_xlabel("Hybrid minus XGBoost baseline, ROC-AUC,\none catchment fold (95% interval)")
    c.legend(handles=[Line2D([], [], color=COL["hybrid"], marker="o", ls="", ms=4.5, mec="white", label="Tuner and seed, 10 members"),
                      Line2D([], [], color=INK2, marker="s", ls="", ms=4.5, mec="white", label="Ensemble size")], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    src("S1", "c", x.assign(label=labs))
    # d: single members against the ensemble
    d = fig.add_subplot(bot[1])
    us = [u for u in sorted(en.unit.unique()) if u.startswith("cv")]
    rows = []
    for j, k in enumerate(("xgb_full", "physics_gnn")):
        q = en[en.model == k].set_index("unit")
        for i, u in enumerate(us):
            r = q.loc[u]
            xx = i + (j - .5) * .3
            d.plot([xx, xx], [r.single_min, r.single_max], color=COL[k], lw=2.2, alpha=.35, solid_capstyle="butt")
            d.plot([xx - .07, xx + .07], [r.single_median] * 2, color=INK, lw=.9, zorder=3)
            d.scatter([xx], [r.ens10], s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=4)
            rows.append({"fold": u, "model": NAME[k], **r[["single_min", "single_median", "single_max", "ens1", "ens5", "ens10"]].to_dict()})
    bands(d, len(us), horizontal=False)
    d.set_xticks(range(len(us))), d.set_xticklabels([f"Fold {i + 1}" for i in range(len(us))]), d.grid(axis="x", visible=False)
    d.set_xlim(-.5, len(us) - .5), d.tick_params(axis="x", length=0)
    d.set_ylabel("ROC-AUC, catchment fold")
    d.legend(handles=[Line2D([], [], color=COL[k], marker=MK[k], ls="", ms=5, mec="white", label=f"{NAME[k]}, ensemble") for k in ("xgb_full", "physics_gnn")] +
             [Line2D([], [], color=GRAY, lw=2.2, alpha=.6, label="Single-member range"), Line2D([], [], color=INK, lw=.9, label="Median member")],
             loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, columnspacing=1.0)
    src("S1", "d", pd.DataFrame(rows), "the hybrid is a stack over the experts' ensembles and has no single members")
    letters(fig, [(a, "a"), (b, "b"), (c, "c"), (d, "d")])
    save(fig, "S1")


def workbook():
    with pd.ExcelWriter(OUT / "Figure_Source_Data.xlsx") as w:
        for n in sorted(SRC, key=str):
            r = 0
            for df in SRC[n]:
                df.to_excel(w, sheet_name=f"Fig{n}", startrow=r, index=False)
                r += len(df) + 2


def main(copy, only=None):
    """only: draft a subset (e.g. "2,4,S1") without a run record or workbook; the full build writes both."""
    style()
    if only:
        want = only.split(",")
        for n, f in (("1", fig1), ("2", fig2), ("4", fig4), ("5", fig5), ("6", fig6), ("S1", figS1)):
            if n in want:
                f()
        if "3" in want:
            fig3(*storm_scores())
        return
    run = Run("S24", "ms_figures")
    fig1(), fig2(), fig4(), fig5(), fig6(), figS1()
    t, sc = storm_scores()
    fig3(t, sc)
    workbook()
    if copy:
        for n in (*range(1, 7), "S1"):
            shutil.copy2(OUT / f"fig{n}.pdf", Path(copy) / f"fig{n}.pdf")
    run.finish({"figures": 7}, "six manuscript figures, Supplementary Fig. S1 and Figure_Source_Data.xlsx", "M04")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", default=None)
    ap.add_argument("--only", default=None)
    a_ = ap.parse_args()
    main(a_.copy, a_.only)
