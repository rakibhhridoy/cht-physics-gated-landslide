"""S26 (Dec 2026): figures of the 9 Nov npj draft (master to-do, sheet Figures F1-F9), built from the S24 figure code
(src/report/ms_figures.py, style, helpers and data unchanged).

  Fig. 1   study area and framework          = S24 Fig. 1, with the road network added to panel a
  Fig. 2   regional susceptibility maps      new: XGBoost baseline, physics-guided GNN, hybrid; agreement of top 10 %
  Fig. 3   skill depends on validation design S24 Fig. 2a-b (ladder of 20 models) + S24 Fig. 4a (location-only) + 4c (AOA)
  Fig. 4   the 2023 storm test               S24 Fig. 3 with the full-search graph controls and the unbounded GNN (S25b)
                                             in panel b and the storm by district (rerun R1) as panel e
  Fig. 5   two populations of landslides     new: map, distance to road (rerun R12), unstable when saturated (r11)
  Fig. S1  robustness checks                 S24 Fig. S1 with checks 6-9 removed (not run; the robustness rule was
                                             already not supported), check 10 relabelled 6, ranks among the 20 ladder
                                             models (rerun RC1)
  Fig. S2  where the gate trusts each expert = S24 Fig. 5
  Fig. S3  daily hazard                      = S24 Fig. 6
Every plotted value goes to results/figures/ms_dec/Figure_Source_Data.xlsx.

  python -m src.report.ms_figures_dec [--only 2,4,S1] [--copy DIR]
"""
import argparse
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from src.common.runs import ROOT, Run
from src.report import ms_figures as F
from src.report.ms_figures import (AUC_LIM, BAND, COL, FOCUS, FS, GRAY, INK, INK2, LADDER, MK, MM, NAME, OS, STORM, T, W2,
                                   basemap, bands, by_node, ci, districts, focus_handles, label, ladder_labels, letters,
                                   mapax, nodes_grid, north, scalebar, src)

OUT = ROOT / "results/figures/ms_dec"
F.OUT = OUT
NEW = {1: 1, 5: "S2", 6: "S3", "S1": "S1"}  # S24 number -> new number, for the figures reused as they are
_save, _src = F.save, F.src


def save(fig, n, maps=False):
    _save(fig, n, maps)


def _rename(fn, n_old):
    """Run an S24 figure function, saving and logging its source data under the new number."""
    F.save = lambda fig, n, maps=False: _save(fig, NEW.get(n, n), maps)
    F.src = lambda fig, panel, df, note="": _src(NEW.get(fig, fig), panel, df, note)
    try:
        fn()
    finally:
        F.save, F.src = _save, _src


def _patched(fn, edits, extra=None):
    """An S24 figure function recompiled with exact text edits (each must match once), in the S24 namespace."""
    import inspect
    code = inspect.getsource(fn)
    for a, b in edits:
        assert code.count(a) == 1, (fn.__name__, a)
        code = code.replace(a, b)
    ns = dict(vars(F))
    ns.update(extra or {})
    exec(compile(code, f"<patched {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def roads(bounds=None):
    """OSM roads as used for the distance-to-road layer (footways, paths, steps and similar excluded), UTM 46N."""
    from src.clean.common import E
    r = gpd.read_file(E / "raw/osm/gis_osm_roads_free_1.shp", bbox=(91.3, 20.5, 92.9, 23.9))
    r = r[~r.fclass.isin({"footway", "path", "steps", "pedestrian", "cycleway", "bridleway", "corridor"})].to_crs(32646)
    _, cht = districts()
    return r.clip(cht.union_all())


def storm_scores():
    """Hill-node table and storm scores: S16 all-data models + S25b full-search graph controls and unbounded GNN."""
    import glob
    from src.eval import headline as H
    from src.eval.transfer import all_scores
    from src.models import data as D
    t, sc = all_scores(D.load("r1"))
    for m in ("sage", "gcn", "rgcn", "gat", "physics_gnn_unbounded"):
        f = sorted(glob.glob(str(ROOT / "runs" / f"*_S16_tune_{m}_full_all_woa_stormfull")))
        if f:
            L, _ = H.member_mean(f[-1] + "/predictions.parquet", False)
            sc[m] = L.reindex(t.node).to_numpy()
    return t, sc


# ---- Fig. 1: S24 Fig. 1 with roads -------------------------------------------------------------------------------------
def fig1():
    rd = roads()
    f1 = _patched(F.fig1, [
        ("cht.boundary.plot(ax=a, color=INK2, lw=.55, zorder=3)",
         "rd.plot(ax=a, color='#5f5d58', lw=.12, alpha=.75, zorder=2.2, label='Roads (OpenStreetMap)')\n    cht.boundary.plot(ax=a, color=INK2, lw=.55, zorder=3)"),
        ("left=.01, right=.36, top=.965, bottom=.22", "left=.01, right=.36, top=.965, bottom=.27"),
        ("bbox_to_anchor=(-.01, -.085)", "bbox_to_anchor=(-.01, -.125)")], {"rd": rd})
    _rename(f1, 1)
    src(1, "a", pd.DataFrame({"layer": ["OSM roads (footways, paths and steps excluded)"], "segments": [len(rd)]}))


# ---- Fig. 2: regional susceptibility maps -------------------------------------------------------------------------------
def fig2():
    from src.models import data as D
    st = F.stack_cv()
    d = D.load("r1").set_index("node")
    area = d.area_ha.reindex(st.index).to_numpy(float)
    f = 4
    nid, _ = nodes_grid(f)
    adm, cht = districts()
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    tr, s23 = inv[inv.source == "rabby_li_2020"], inv[inv.source == "nasa_open_2023"]
    classes = [(0, .01, "Top 1%"), (.01, .05, "1-5%"), (.05, .10, "5-10%"), (.10, .20, "10-20%")]
    cm = ListedColormap(["#800026", "#e31a1c", "#fd8d3c", "#fed976"])
    nmax = int(max(st.index.max(), nid.max()))
    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(1, 4, left=.005, right=.995, top=.955, bottom=.115, wspace=.03)
    top10, rows, axs = {}, [], []
    for j, (k, colname) in enumerate((("xgb_full", "expert_X"), ("physics_gnn", "expert_G"), ("hybrid", "hybrid"))):
        s = st[colname].to_numpy(float)
        o = np.argsort(-s, kind="stable")
        cum = np.empty(len(s))
        cum[o] = np.cumsum(area[o]) / area.sum()
        cls = np.full(len(s), np.nan)
        for i, (lo, hi, _) in enumerate(classes):
            cls[(cum > lo) & (cum <= hi)] = i
        cls[cum <= classes[0][1]] = 0
        top10[k] = cum <= .10
        img = by_node(nid, pd.Series(cls, index=st.index), nmax)
        ax = fig.add_subplot(gs[j])
        ext, _ = basemap(ax, f, adm=adm)
        rgba = cm(np.nan_to_num(img, nan=0).astype(int))
        rgba[..., 3] = np.where(np.isfinite(img), 1.0, 0)
        ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=1.5)
        cht.boundary.plot(ax=ax, color="white", lw=.8, zorder=2.5), cht.boundary.plot(ax=ax, color=INK2, lw=.4, zorder=2.6)
        ax.scatter(tr.geometry.centroid.x, tr.geometry.centroid.y, s=.8, color=INK, lw=0, zorder=5)
        mapax(ax, ext)
        label(ax, .04, .985, NAME[k], ha="left", va="top", style="normal", fontweight="bold", color=COL[k], fontsize=6.3)
        axs.append(ax)
        rows += [{"model": NAME[k], "class": lab, "hill_area_share": hi - lo, "training_landslide_nodes": int(d.positive.reindex(st.index).to_numpy()[cls == i].sum())}
                 for i, (lo, hi, lab) in enumerate(classes)]
    # d: agreement of the three top-10 % zones
    n = top10["xgb_full"].astype(int) + top10["physics_gnn"].astype(int) + top10["hybrid"].astype(int)
    agree = np.where(n > 0, n - 1, np.nan)
    img = by_node(nid, pd.Series(agree, index=st.index), nmax)
    acm = ListedColormap(["#6baed6", "#2171b5", "#08306b"])  # blues: Fig. 4 uses purples for its classes
    ax = fig.add_subplot(gs[3])
    ext, _ = basemap(ax, f, adm=adm)
    rgba = acm(np.nan_to_num(img, nan=0).astype(int))
    rgba[..., 3] = np.where(np.isfinite(img), .9, 0)
    ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=1.5)
    cht.boundary.plot(ax=ax, color="white", lw=.8, zorder=2.5), cht.boundary.plot(ax=ax, color=INK2, lw=.4, zorder=2.6)
    ax.scatter(tr.geometry.centroid.x, tr.geometry.centroid.y, s=.8, color=INK, lw=0, zorder=5)
    # box: the Bandarban storm cluster (as in Fig. 4c-d)
    bd = cht[cht.district == "Bandarban"]
    inb = s23[s23.within(bd.geometry.iloc[0])]
    px, py = inb.geometry.centroid.x, inb.geometry.centroid.y
    cx_, cy_ = (px.quantile(.01) + px.quantile(.99)) / 2, (py.quantile(.01) + py.quantile(.99)) / 2
    half = 4000 + max(px.quantile(.99) - px.quantile(.01), py.quantile(.99) - py.quantile(.01)) / 2
    for a_ in axs + [ax]:
        a_.add_patch(Rectangle((cx_ - half, cy_ - half), 2 * half, 2 * half, fc="none", ec=STORM, lw=.9, zorder=6))
    mapax(ax, ext)
    label(ax, .04, .985, "Top-10% agreement", ha="left", va="top", style="normal", fontweight="bold", color=INK, fontsize=6.3)
    scalebar(axs[0], 25, x=.06, y=.03), north(axs[0], .9, .9)
    shares = {c: float(area[n == c + 1].sum() / area[n > 0].sum()) for c in range(3)}
    fig.legend(handles=[Patch(fc=cm(i), label=l) for i, (_, _, l) in enumerate(classes)] +
               [Line2D([], [], color=INK, marker="o", ls="", ms=1.6, label="Training landslide")],
               loc="lower left", bbox_to_anchor=(.005, .02), ncol=5, title="a-c  Share of hill area, ranked over the whole region",
               title_fontsize=5.8, handlelength=1.1, handleheight=.8, columnspacing=1.0, alignment="left")
    fig.legend(handles=[Patch(fc=acm(c), alpha=.9, label=f"{c + 1} of 3 models") for c in range(3)] +
               [Patch(fc="none", ec=STORM, lw=.9, label="2023 storm cluster")],
               loc="lower right", bbox_to_anchor=(.995, .02), ncol=2, title="d  Top 10% in", title_fontsize=5.8,
               handlelength=1.1, handleheight=.8, columnspacing=1.0, alignment="left")
    src(2, "a-c", pd.DataFrame(rows), "catchment-fold out-of-fold scores of the S14 stack (each node scored once); classes by hill area over all scored nodes")
    src(2, "d", pd.DataFrame({"top10_in_n_models": [1, 2, 3], "share_of_union_area": [shares[0], shares[1], shares[2]]}))
    letters(fig, [(axs[0], "a"), (axs[1], "b"), (axs[2], "c"), (ax, "d")])
    save(fig, 2, maps=True)


# ---- Fig. 3: skill depends on validation design ------------------------------------------------------------------------
def fig3():
    m = pd.read_csv(T / "metrics_summary.csv")
    co = pd.read_csv(T / "comparability.csv")
    ms = m.set_index(["scheme", "model"])
    td = pd.read_csv(T / "transfer_districts.csv")
    ao = pd.read_csv(T / "transfer_aoa.csv").set_index("district")
    fig = plt.figure(figsize=(W2, 165 * MM))
    top = fig.add_gridspec(1, 2, left=.165, right=.985, top=.94, bottom=.42, wspace=.06)
    bot = fig.add_gridspec(1, 2, width_ratios=[1.45, .8], left=.07, right=.985, top=.29, bottom=.075, wspace=.3)
    cv = m[m.scheme == "cv"].set_index("model")
    order = sorted([k for k in LADDER if k in cv.index], key=lambda k: cv.auc[k])
    axs = []
    for j, (sch, xl) in enumerate((("cv", "ROC-AUC, catchment folds (95% interval)"), ("lodo", "ROC-AUC, each district withheld (95% interval)"))):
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
        src(3, "ab"[j], x.loc[order, ["auc", "auc_lo", "auc_hi"]].rename(index=NAME).rename_axis("model").reset_index().assign(scheme=sch))
        axs.append(a)
    axs[0].set_yticks(range(len(order))), axs[0].set_yticklabels([NAME[k] for k in order])
    ladder_labels(axs[0], order, NAME)
    plt.setp(axs[1].get_yticklabels(), visible=False)
    fig.legend(handles=focus_handles() + [Line2D([], [], color="#8f8e88", marker="o", ls="-", lw=.8, ms=2.5, label="Other ladder models")],
               loc="lower center", bbox_to_anchor=(.575, .955), ncol=5, columnspacing=1.4)
    # c: location-only control across designs
    a = fig.add_subplot(bot[0])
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
            z = co[(co.protocol == p) & (co.model == {"xgb_full": "expert_X", "physics_gnn": "expert_G", "hybrid": "hybrid"}[k])].auc.mean() if p == "blk" else ms.loc[(p, k), "auc"]
            a.scatter([i + .05 + j * .12], [z], s=FS, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
            rows.append({"design": p, "model": NAME[k], "unit": "mean", "auc": z})
    a.axhline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    a.text(1, .505, "chance", transform=a.get_yaxis_transform(), fontsize=6, color=INK2, ha="right", va="bottom")
    a.set_xticks(range(4)), a.set_xticklabels([l for _, l in des]), a.set_ylim(*AUC_LIM), a.set_ylabel("ROC-AUC"), a.grid(axis="x", visible=False)
    a.set_xlim(-.5, 3.5), a.tick_params(axis="x", length=0)
    a.legend(handles=[Line2D([], [], color=INK, ls="-", lw=1.4, label="Location-only control, mean"),
                      Line2D([], [], mfc="white", mec="#8f8e88", marker="o", ls="", ms=3.5, label="Location-only control, single fold")],
             loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    src(3, "c", pd.DataFrame(rows), "block means of the three models from comparability.csv; catchment and district from metrics_summary.csv")
    # d: inside and outside the area of applicability, Cox's Bazar withheld
    c = fig.add_subplot(bot[1])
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
    c.set_xlim(-.4, 1.4), c.set_ylim(*AUC_LIM), c.set_ylabel("ROC-AUC, Cox's Bazar withheld"), c.grid(axis="x", visible=False), c.tick_params(axis="x", length=0)
    c.text(.5, .03, f"{1 - r.share_landslides_inside:.0%} of landslide units lie\noutside the area of applicability", transform=c.transAxes, ha="center", fontsize=6, color=INK2)
    src(3, "d", pd.DataFrame(rows).assign(landslide_units_inside=int(r.pos_inside), landslide_units_outside=int(r.pos_outside)))
    letters(fig, [(axs[0], "a"), (axs[1], "b"), (a, "c"), (c, "d")])
    save(fig, 3)


# ---- Fig. 4: the 2023 storm test ----------------------------------------------------------------------------------------
def fig4(t, sc):
    fa = pd.read_csv(T / "forward_controls.csv").set_index("model")
    fb = pd.read_csv(T / "forward_a01.csv").set_index("model")
    r1 = pd.read_csv(T / "rerun_R1_storm_by_district.csv").dropna(subset=["model"])
    keep = (t.positive == 0).to_numpy()
    tt = t[keep].reset_index(drop=True)
    pts, area = tt.fwd2023_points.to_numpy(float), tt.area_ha.to_numpy(float)
    fig = plt.figure(figsize=(W2, 178 * MM))
    gs = fig.add_gridspec(3, 1, height_ratios=[.62, 1, .045], left=.06, right=.99, top=.975, bottom=.005, hspace=.17)
    gt = gs[0].subgridspec(1, 5, width_ratios=[1, .62, .95, .42, .62], wspace=0)
    gm = gs[1].subgridspec(1, 2, wspace=.04)
    # a: success-rate curves
    a = fig.add_subplot(gt[0])
    rows, caps = [], {}
    from src.eval import core as C
    for k in FOCUS:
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
    a.plot([0, 1], [0, 1], color=INK2, lw=.5, ls="--")
    a.text(.62, .57, "random map", rotation=45, rotation_mode="anchor", fontsize=6, color=INK2, ha="center")
    a.axvline(.1, color=INK2, lw=.4, ls=":")
    a.text(.115, .97, "top 10%\nof hill area", fontsize=6, color=INK2, va="top")
    a.set_xlim(0, 1), a.set_ylim(0, 1), a.set_aspect("equal", adjustable="box")
    a.set_xlabel("Share of hill area, most susceptible first"), a.set_ylabel("Share of 2023 landslides captured")
    a.legend(handles=focus_handles(), loc="lower right", fontsize=5.8)
    src(4, "a", pd.DataFrame(rows), "derived here from the S16 all-data scores; top-10 % capture equals forward_a01.csv cap10")
    # b: ROC-AUC of every model scored on the storm
    b = fig.add_subplot(gt[2])
    ms = [k for k in LADDER if k in fa.index or k in fb.index]
    v = pd.concat([fb.loc[[k for k in ms if k in fb.index], ["auc", "auc_lo", "auc_hi"]], fa.loc[[k for k in ms if k not in fb.index], ["auc", "auc_lo", "auc_hi"]]])
    v = v.sort_values("auc")
    bands(b, len(v))
    for i, k in enumerate(v.index):
        ci(b, i, v.auc[k], v.auc_lo[k], v.auc_hi[k], k)
        if k in COL:
            b.text(v.auc_hi[k] + .007, i, f"{v.auc[k]:.3f}", va="center", fontsize=6.3, color=INK, fontweight="bold")
    b.axvline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    b.set_yticks(range(len(v))), b.set_yticklabels([NAME[k] for k in v.index], fontsize=6)
    ladder_labels(b, list(v.index), NAME)
    b.set_xlim(.4, .9), b.set_ylim(-.6, len(v) - .4), b.grid(axis="y", visible=False), b.set_xlabel("ROC-AUC, 2023 inventory (95% interval)")
    src(4, "b", v.rename(index=NAME).rename_axis("model").reset_index(), "graph controls and unbounded GNN: full search on all training data (S25b)")
    # e: by district
    e = fig.add_subplot(gt[4])
    dl = [("Bandarban", 862), ("Rangamati", 153), ("Chattogram", 5)]
    bands(e, len(dl))
    rows = []
    for i, (dn, n) in enumerate(dl[::-1]):
        q = r1[r1.district == dn].set_index("model")
        for j, k in enumerate(FOCUS):
            y = i + (j - 1.5) * .17
            e.scatter([q.auc[k]], [y], s=22, marker=MK[k], color=COL[k], edgecolor="white", linewidth=.4, zorder=3)
            rows.append({"district": dn, "storm_landslide_nodes": int(q.storm_nodes[k]), "model": NAME[k], "auc": q.auc[k], "ap": q.ap[k], "lift_top10": q.lift_top10[k]})
    e.axvline(.5, color=INK2, lw=.6, ls=(0, (3, 2)))
    e.set_yticks(range(len(dl))), e.set_yticklabels([f"{d}\n({n} nodes)" for d, n in dl[::-1]], fontsize=6)
    e.set_xlim(.1, .85), e.set_ylim(-.6, len(dl) - .4), e.grid(axis="y", visible=False), e.set_xlabel("ROC-AUC within district")
    src(4, "e", pd.DataFrame(rows), "rerun R1 (results/tables/rerun_R1_storm_by_district.csv)")
    # c, d: Bandarban, zoomed to the 2023 landslides
    adm, cht = districts()
    bd = cht[cht.district == "Bandarban"]
    ins = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg").query("source == 'nasa_open_2023'")
    inb = ins[ins.within(bd.geometry.iloc[0])]
    gx_, gy_ = ins.geometry.centroid.x, ins.geometry.centroid.y
    px, py = inb.geometry.centroid.x, inb.geometry.centroid.y
    cx_, cy_ = (px.quantile(.01) + px.quantile(.99)) / 2, (py.quantile(.01) + py.quantile(.99)) / 2
    half = 4000 + max(px.quantile(.99) - px.quantile(.01), py.quantile(.99) - py.quantile(.01)) / 2
    bounds = (cx_ - half, cy_ - half, cx_ + half, cy_ + half)
    f = 2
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
        cls = np.digitize(-s, -np.array(cuts), right=False)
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
            for s_ in lo_.spines.values():
                s_.set_linewidth(.4), s_.set_color(INK2)
        else:
            d_ = ax
    lg = fig.add_subplot(gs[2])
    lg.axis("off")
    lg.legend(handles=[Patch(fc=cm(i), alpha=.82, ec=INK2, lw=.3, label=l) for i, (_, _, l) in enumerate(classes)] +
              [Line2D([], [], color=INK, marker="o", mec="white", mew=.2, ls="", ms=2.6, label="2023 landslide")],
              loc="center", ncol=5, title="c-d  Share of hill area over the whole region, most susceptible first", title_fontsize=5.8,
              handlelength=1.2, handleheight=.9, columnspacing=1.4)
    src(4, "cd", pd.DataFrame(rows), "classes ranked over all hill nodes of the region by hill area; points of the cleaned NASA 2023 inventory")
    letters(fig, [(a, "a"), (b, "b"), (e, "e"), (c_, "c"), (d_, "d")])
    save(fig, 4, maps=True)


# ---- Fig. 5: two populations of landslides ------------------------------------------------------------------------------
def fig5(t):
    r12 = pd.read_csv(T / "rerun_R12_road_distance.csv")
    r11 = pd.read_csv(T / "r11_stable_saturated.csv")
    rd_node = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet", columns=["node", "dist_roads_mean"]).set_index("node").dist_roads_mean
    keep = (t.positive == 0).to_numpy()
    groups = {"train": (t.positive > 0).to_numpy(), "storm": keep & (t.fwd2023 > 0).to_numpy(), "hill": np.ones(len(t), bool)}
    dist = rd_node.reindex(t.node).to_numpy(float)
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    tr, s23 = inv[inv.source == "rabby_li_2020"], inv[inv.source == "nasa_open_2023"]
    rd = roads()
    adm, cht = districts()
    fig = plt.figure(figsize=(W2, 120 * MM))
    a = fig.add_subplot(fig.add_gridspec(1, 1, left=.005, right=.33, top=.975, bottom=.13)[0])
    ext, _ = basemap(a, 4, adm=adm)
    rd.plot(ax=a, color="#6f6c66", lw=.16, zorder=2.2)
    cht.boundary.plot(ax=a, color=INK2, lw=.5, zorder=3)
    a.scatter(tr.geometry.centroid.x, tr.geometry.centroid.y, s=3, color=INK, edgecolor="white", lw=.15, zorder=5)
    a.scatter(s23.geometry.centroid.x, s23.geometry.centroid.y, s=2.4, color=STORM, edgecolor="white", lw=.12, zorder=5)
    scalebar(a, 25, x=.06, y=.035), north(a, .9, .9)
    a.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", ms=2.6, mec="white", mew=.2, label="Training landslides, 2001-2017"),
                      Line2D([], [], color=STORM, marker="o", ls="", ms=2.4, mec="white", mew=.2, label="Storm landslides, August 2023"),
                      Line2D([], [], color="#6f6c66", lw=.8, label="Roads (OpenStreetMap)")],
             loc="upper left", bbox_to_anchor=(-.01, -.01), borderaxespad=0, handlelength=1.2)
    src(5, "a", pd.DataFrame({"layer": ["training landslides", "storm landslides", "road segments"], "count": [len(tr), len(s23), len(rd)]}))
    # b: distance to road
    b = fig.add_subplot(fig.add_gridspec(1, 1, left=.42, right=.69, top=.86, bottom=.17)[0])
    bins = np.logspace(0, np.log10(20000), 40)
    cols = {"train": INK, "storm": STORM, "hill": GRAY}
    names = {"train": "Training landslide nodes", "storm": "Storm landslide nodes", "hill": "All hill nodes"}
    med = {r.a: r.median_a_m for r in r12.itertuples()}
    med.update({r.b: r.median_b_m for r in r12.itertuples()})
    rows = []
    for k in ("hill", "train", "storm"):
        x = dist[groups[k] & np.isfinite(dist)]
        h, e_ = np.histogram(np.clip(x, 1, 20000), bins=bins, density=False)
        h = h / h.sum()
        b.step(e_[:-1], h, where="post", color=cols[k], lw=1.4 if k != "hill" else 1.0, label=f"{names[k]} (median {med[k]:,.0f} m)")
        b.axvline(med[k], color=cols[k], lw=.7, ls=(0, (3, 2)))
        rows += [{"group": names[k], "bin_left_m": l, "share": s} for l, s in zip(e_[:-1], h)]
    b.set_xscale("log"), b.set_xlim(1, 20000), b.set_xlabel("Distance to nearest road (m, node mean)"), b.set_ylabel("Share of nodes")
    r = r12.set_index(["a", "b"]).loc[("storm", "train")]
    h, l = b.get_legend_handles_labels()
    h.append(Line2D([], [], ls="", label=""))
    l.append(f"Storm minus training {r.diff_m:,.0f} m (95% {r.lo:,.0f}-{r.hi:,.0f}; P = {r.p_boot:.3f})")
    b.legend(h, l, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=5.8, handlelength=1.6)
    src(5, "b", pd.DataFrame(rows), "rerun R12 medians and catchment-bootstrap interval in results/tables/rerun_R12_road_distance.csv")
    # c: unstable when saturated (as S24 Fig. 5c)
    c = fig.add_subplot(fig.add_gridspec(1, 1, left=.82, right=.975, top=.9, bottom=.17)[0])
    r11 = r11.assign(lab=lambda d: d.road_distance + ", " + d.hill_cutting.str.replace(r" \(>2 m\)", "", regex=True))
    for i, rr in enumerate(r11.itertuples()):
        y = len(r11) - 1 - i
        ul, ua = 1 - rr.share_landslides_on_stable_saturated, 1 - rr.share_nodes_stable_saturated
        if y % 2 == 0:
            c.axhspan(y - .5, y + .5, color=BAND, lw=0, zorder=0)
        c.plot([ua, ul], [y, y], color=GRAY, lw=1.4, zorder=1, solid_capstyle="butt")
        c.scatter([ul], [y], s=FS, color=INK, edgecolor="white", linewidth=.4, zorder=3)
        c.scatter([ua], [y], s=FS, facecolor="white", edgecolor=INK, linewidth=.9, zorder=3)
    c.set_yticks(range(len(r11))), c.set_yticklabels(r11.lab[::-1].str.replace("<", "< ").str.replace(">", "> "), fontsize=5.8), c.set_xlim(0, .8), c.set_xticks([0, .2, .4, .6, .8])
    c.grid(axis="y", visible=False), c.set_ylim(-.6, len(r11) - .4)
    c.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    c.set_xlabel("Unstable when saturated")
    c.legend(handles=[Line2D([], [], color=INK, marker="o", ls="", ms=4.5, mec="white", label="Landslide nodes"),
                      Line2D([], [], mfc="white", mec=INK, marker="o", ls="", ms=4.5, label="All nodes")], loc="lower left", bbox_to_anchor=(-.6, 1.0), ncol=2, fontsize=5.8)
    src(5, "c", r11.assign(share_landslides_unstable=1 - r11.share_landslides_on_stable_saturated, share_nodes_unstable=1 - r11.share_nodes_stable_saturated).drop(columns=["lab"]))
    letters(fig, [(a, "a"), (b, "b"), (c, "c")])
    save(fig, 5, maps=True)


# ---- Fig. S1: robustness checks 1-6 -------------------------------------------------------------------------------------
def figS1():
    rb = pd.read_csv(T / "robustness.csv")
    rb = rb[~rb.check.isin(["K06", "K07", "K08", "K09"])].copy()  # not run (pod budget; the rule was already not supported)
    rb["name"] = rb.name  # K10 is listed sixth below
    rc = pd.read_csv(T / "rerun_RC1_robustness_ranks.csv")
    va = pd.read_csv(T / "robustness_variants.csv").query("check != 'K00'").copy()
    rk = rc[rc.check.isin(["K01", "K02", "K03"])].set_index(["variant", "scheme"]).rank_all
    va["hybrid_rank"] = [int(rk[(v, s)]) for v, s in zip(va.variant, va.scheme)]
    k6 = rc[rc.check.str.startswith("K10")]
    rb.loc[rb.check == "K10", "hybrid_first_all"] = bool((k6.rank_all == 1).all())
    k5 = rc[rc.check == "K05"]
    rb.loc[rb.check == "K05", "hybrid_first_all"] = bool((k5.rank_all == 1).all())
    orig_read = pd.read_csv

    def read(p, *a, **kw):
        p = Path(p)
        if p.name == "robustness.csv":
            return rb.reset_index(drop=True)
        if p.name == "robustness_variants.csv":
            return pd.concat([orig_read(p).query("check == 'K00'"), va], ignore_index=True)
        return orig_read(p, *a, **kw)
    pd.read_csv = read
    s1 = _patched(F.figS1, [("a.axis(\"off\"), a.set_xlim(0, 100), a.set_ylim(-.7, 11)", "a.axis(\"off\"), a.set_xlim(0, 100), a.set_ylim(3.3, 11)"),
                            ("a.plot([0, 100], [-.55, -.55], color=INK2, lw=.5)", "a.plot([0, 100], [3.45, 3.45], color=INK2, lw=.5)")])
    try:
        _rename(s1, "S1")
    finally:
        pd.read_csv = orig_read


def workbook():
    with pd.ExcelWriter(OUT / "Figure_Source_Data.xlsx") as w:
        for n in sorted(F.SRC, key=str):
            r = 0
            for df in F.SRC[n]:
                df.to_excel(w, sheet_name=f"Fig{n}", startrow=r, index=False)
                r += len(df) + 2


def main(copy, only):
    F.style()
    want = only.split(",") if only else ["1", "2", "3", "4", "5", "S1", "S2", "S3"]
    run = None if only else Run("S26", "ms_figures_dec")
    t = sc = None
    for n in want:
        if n in ("4", "5") and t is None:
            t, sc = storm_scores()
        {"1": fig1, "2": fig2, "3": fig3, "S1": figS1,
         "S2": lambda: _rename(F.fig5, 5), "S3": lambda: _rename(F.fig6, 6),
         "4": lambda: fig4(t, sc), "5": lambda: fig5(t)}[n]()
        print("built", n, flush=True)
    if not only:
        workbook()
    if copy:
        for n in want:
            shutil.copy2(OUT / f"fig{n}.pdf", Path(copy) / f"fig{n}.pdf")
    if run:
        run.finish({"figures": len(want)}, "Dec 2026 figures: Figs 1-5, Supplementary Figs S1-S3, Figure_Source_Data.xlsx", "F1-F9")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", default=None)
    ap.add_argument("--only", default=None)
    a_ = ap.parse_args()
    main(a_.copy, a_.only)
