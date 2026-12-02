"""S20 (M04, M05, C02): Tables 1-2, six main figures and manuscript/supplement.md, built from results/ only. Figure 5 is the
robustness figure (Taiwan deferred; author decision C02, 2 Nov). One colour per model; slots validated with the data-viz palette
validator (CVD-adjacent pass; relief for low-contrast slots by direct labels and results/figures/source_data.csv as the table view).

Every plotted or printed number goes through rec(), which writes results/figures/source_data.csv and a row of results_log.csv
with the run ID of the table it came from. check() re-reads the source tables independently and reports orphans: a number with
no log row, a log value that differs, a run ID with no directory, or a value that is not in its source table.

  python -m src.report.figures build
  python -m src.report.figures check
"""
import argparse
import glob
import textwrap
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

from src.clean.common import E
from src.common.runs import ROOT, Run
from src.eval import headline as H

T, FIG = ROOT / "results/tables", ROOT / "results/figures"
INK, INK2, GRID, GRAY, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#a3a29c", "#fcfcfb"
COL = {"hybrid": "#2a78d6", "xgb_full": "#eb6834", "physics_gnn": "#1baf7a", "fos_cal": "#eda100", "lhasa_max": "#e87ba4", "ari7": "#008300", "comb": "#6250d6"}
NAME = {"hybrid": "Hybrid", "xgb_full": "XGB (full)", "physics_gnn": "Physics GNN", "fos_cal": "Calibrated FoS", "fos_pub": "Published FoS", "slope": "Slope", "logreg_b16": "Logistic (16)",
        "rf_b16": "RF (16)", "mlp_b16": "MLP (16)", "xgb_b16": "XGB (16)", "logreg_full": "Logistic (full)", "rf_full": "RF (full)", "mlp_full": "MLP (full)", "gcn": "GCN", "sage": "GraphSAGE",
        "gat": "GAT", "rgcn": "R-GCN", "physics_gnn_unbounded": "GNN, unbounded", "mean": "Unweighted mean", "nn_logistic": "Logistic stacking", "comb": "Daily model", "ari7": "ari7 alone",
        "lhasa_max": "LHASA v2 (max)", "lhasa_mean": "LHASA v2 (mean)", "LR_r": "Learned logistic", "XGB_r": "Learned XGB", "LR_rs": "Learned logistic + SM", "XGB_rs": "Learned XGB + SM",
        "noint": "No interaction", "rain": "Rain only"}
FOCUS = ["hybrid", "xgb_full", "physics_gnn", "fos_cal"]
LADDER = ["slope", "fos_pub", "fos_cal", "logreg_b16", "rf_b16", "mlp_b16", "xgb_b16", "logreg_full", "mlp_full", "rf_full", "xgb_full", "physics_gnn", "physics_gnn_unbounded", "gcn", "sage", "gat", "rgcn", "mean", "nn_logistic", "hybrid"]
OWNER = {"metrics_summary": "S15_headline", "physical_consistency": "S15_headline", "gate_shares": "S15_headline", "hybrid_gain_partitions": "S15_k04_partitions", "transfer_loss": "S16_transfer_r07",
         "transfer_districts": "S16_transfer_r07", "forward_a01": "S16_forward_tests", "forward_years": "S16_forward_tests", "robustness": "S17_robust_tuners", "robustness_variants": "S17_robust_eval",
         "robustness_tuners": "S17_robust_tuners", "robustness_ensembles": "S17_robust_ensembles", "daily_scores": "S19_daily_hazard", "daily_bootstrap": "S19_daily_hazard", "daily_coefs": "S19_daily_hazard", "daily_lead_summary": "S19_daily_hazard",
         "daily_storms": "S19_storm_hindcast", "cleaning_ledger": None}
LEDGER_RUN = "S05@e94aa53"
REC = []


def run_of(table):
    if OWNER[table] is None:
        return LEDGER_RUN
    fs = sorted(glob.glob(str(ROOT / "runs" / f"*_{OWNER[table]}")))
    return fs[-1].split("/")[-1]


def rec(fig, panel, label, value, table, column):
    """Register one number with its source table and column; returns it."""
    REC.append({"figure": fig, "panel": panel, "label": label, "value": float(value), "table": table, "column": column, "run_id": run_of(table)})
    return float(value)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK2, "axes.linewidth": .6, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2, "ytick.major.size": 2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 6.5, "figure.facecolor": SURF, "axes.facecolor": SURF,
                         "savefig.facecolor": SURF, "pdf.fonttype": 42})


def save(fig, n):
    fig.savefig(FIG / f"fig{n}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"fig{n}.pdf", bbox_inches="tight")
    plt.close(fig)


def c(m):
    return COL.get(m, GRAY)


def dots(ax, y, x, lo, hi, m, size=14):
    ax.plot([lo, hi], [y, y], color=c(m), lw=1.1, solid_capstyle="round", zorder=2)
    ax.scatter([x], [y], s=size, color=c(m), edgecolor=SURF, linewidth=.6, zorder=3)


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 100), ax.set_ylim(0, 60), ax.axis("off")

    def box(x, y, w, h, title, body="", col=GRAY):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=SURF, ec=col, lw=1.1))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontweight="bold", fontsize=6.8)
        if body:
            ax.text(x + w / 2, y + h - 5.0, textwrap.fill(body, int(w * 1.12)), ha="center", va="top", fontsize=5.8, color=INK2, linespacing=1.15)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.8, shrinkA=0, shrinkB=0))
    box(1, 40, 21, 18, "Data", "Cleaned inventories; terrain, soil, land cover, human modification; gauge-corrected IMERG")
    box(27, 40, 21, 18, "Slope-unit graph", "Nodes with adjacency, flow and channel edges; catchment, district and block folds")
    box(53, 40, 21, 18, "Physics calibration", "FoS strengths calibrated inside each training fold, with a completeness likelihood")
    arrow((22.5, 49), (26.5, 49)), arrow((48.5, 49), (52.5, 49))
    box(1, 20, 21, 15, "G: physics GNN", "Bounded physics layer on the graph", COL["physics_gnn"])
    box(27, 20, 21, 15, "X: boosted trees", "XGBoost on 30 m cells, P90 per node", COL["xgb_full"])
    box(53, 20, 21, 15, "F: calibrated FoS", "Posterior probability of failure", COL["fos_cal"])
    box(79, 20, 20, 15, "Physics-gated hybrid", "Sign-constrained softmax gate, fitted out of fold", COL["hybrid"])
    arrow((37.5, 39.5), (11.5, 35.5)), arrow((37.5, 39.5), (37.5, 35.5)), arrow((63.5, 39.5), (63.5, 35.5))
    ax.annotate("", xy=(78.5, 27.5), xytext=(74.5, 27.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.8))
    ax.plot([11.5, 11.5, 76], [19.5, 17.5, 17.5], color=INK2, lw=.8), ax.plot([37.5, 37.5], [19.5, 17.5], color=INK2, lw=.8)
    ax.plot([76, 76], [17.5, 27.5], color=INK2, lw=.8)
    labels = [("Accuracy", "Nested ladder on catchment folds; 5 km blocks"), ("Transfer", "Withheld districts; later years; frozen model; 2023 forward test"),
              ("Robustness", "Checks 1-5 and 10; checks 6-9 not run"), ("Daily hazard", "ari7 x hybrid against rain alone, LHASA v2, published rules")]
    for i, (a, b) in enumerate(labels):
        box(1 + i * 25, 1, 23, 13, a, b)
    ax.plot([89, 89], [19.5, 15.8], color=INK2, lw=.8), ax.plot([12.5, 89], [15.8, 15.8], color=INK2, lw=.8)
    for i in range(4):
        arrow((12.5 + i * 25, 15.8), (12.5 + i * 25, 14.5))
    save(fig, 1)


def fig2():
    m = pd.read_csv(T / "metrics_summary.csv")
    p = pd.read_csv(T / "hybrid_gain_partitions.csv").query("metric == 'auc'")
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=.12)
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharey=a0)
    for ax, sch, t, pn in ((a0, "cv", "a) Catchment folds", "a"), (a1, "lodo", "b) Withheld districts", "b")):
        x = m[m.scheme == sch].set_index("model")
        for i, k in enumerate(LADDER[::-1]):
            dots(ax, i, rec(2, pn, f"{k} {sch} auc", x.auc[k], "metrics_summary", "auc"), rec(2, pn, f"{k} {sch} lo", x.auc_lo[k], "metrics_summary", "auc_lo"), rec(2, pn, f"{k} {sch} hi", x.auc_hi[k], "metrics_summary", "auc_hi"), k)
        ax.set_title(t), ax.set_xlabel("Outer AUC (95 % interval)"), ax.set_xlim(.45, .95)
    a0.set_yticks(range(len(LADDER))), a0.set_yticklabels([NAME[k] for k in LADDER[::-1]])
    plt.setp(a1.get_yticklabels(), visible=False)
    a2 = fig.add_subplot(gs[2])
    a2.axvline(0, color=INK2, lw=.7)
    rows = [("cv", "Catchment"), ("lodo", "District"), ("blk", "5 km block")]
    for j, (pa, lab) in enumerate(rows):
        f = p[(p.partition == pa) & (p.kind == "fold")]
        l = p[(p.partition == pa) & (p.kind == "left_out")]
        y1, y2 = 3 * (2 - j) + 1, 3 * (2 - j)
        a2.scatter([rec(2, "c", f"{pa} {u} fold", v, "hybrid_gain_partitions", "gain") for u, v in zip(f.unit, f.gain)], np.full(len(f), y1), s=10, color=COL["hybrid"], alpha=.75, edgecolor=SURF, linewidth=.4, label="Single fold" if j == 0 else None)
        a2.scatter([rec(2, "c", f"{pa} {u} left out", v, "hybrid_gain_partitions", "gain") for u, v in zip(l.unit, l.gain)], np.full(len(l), y2), s=10, marker="s", color=INK2, edgecolor=SURF, linewidth=.4, label="Fold left out (mean of the rest)" if j == 0 else None)
    a2.set_yticks([7.5, 4.5, 1.5]), a2.set_yticklabels([r[1] for r in rows], rotation=90, va="center")
    a2.set_xticks([-.06, -.03, 0, .03]), a2.set_ylim(-1, 8.5), a2.set_title("c) Hybrid minus XGB, by fold"), a2.set_xlabel("AUC gain"), a2.legend(loc="lower center", bbox_to_anchor=(.5, -.28))
    save(fig, 2)


def fig3():
    tl = pd.read_csv(T / "transfer_loss.csv").set_index("model")
    td = pd.read_csv(T / "transfer_districts.csv")
    fy = pd.read_csv(T / "forward_years.csv")
    fa = pd.read_csv(T / "forward_a01.csv").set_index("model")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)
    a = ax[0, 0]
    a.axvline(0, color=INK2, lw=.7)
    ks = [k for k in LADDER if k in tl.index]
    ks = sorted(ks, key=lambda k: tl.loss[k])[::-1]
    for i, k in enumerate(ks):
        dots(a, i, rec(3, "a", f"{k} loss", tl.loss[k], "transfer_loss", "loss"), rec(3, "a", f"{k} loss lo", tl.loss_lo[k], "transfer_loss", "loss_lo"), rec(3, "a", f"{k} loss hi", tl.loss_hi[k], "transfer_loss", "loss_hi"), k)
    a.set_yticks(range(len(ks))), a.set_yticklabels([NAME[k] for k in ks], fontsize=5.8), a.set_xticks([-.2, -.1, 0, .1, .2]), a.set_title("a) Transfer loss (catchment - district)"), a.set_xlabel("AUC loss (95 % interval)")
    a = ax[0, 1]
    ds = list(td.district.unique())
    for j, k in enumerate(FOCUS):
        v = td[td.model == k].set_index("district").auc_lodo.reindex(ds)
        a.scatter(np.arange(len(ds)) + (j - 1.5) * .13, [rec(3, "b", f"{k} {d}", v[d], "transfer_districts", "auc_lodo") for d in ds], s=22, color=c(k), edgecolor=SURF, linewidth=.5, label=NAME[k], zorder=3)
    a.grid(axis="x", visible=False), a.set_ylim(.5, .97)
    a.set_xticks(range(len(ds))), a.set_xticklabels([d.replace("Khagrachhari", "Khagra.") for d in ds], fontsize=5.8), a.set_ylabel("AUC, district withheld"), a.set_title("b) Each district withheld"), a.legend(ncol=2, loc="upper center")
    a = ax[1, 0]
    y = fy[fy.set.astype(str).str.len() == 4]
    for k in FOCUS:
        v = y[y.model == k].sort_values("set")
        a.plot(v.set.astype(int), [rec(3, "c", f"{k} {s}", z, "forward_years", "capture10") for s, z in zip(v.set, v.capture10)], "o-", color=c(k), lw=1.4, ms=3, mec=SURF, mew=.5, label=NAME[k])
    a.axhline(.1, color=INK2, lw=.7, ls="--")
    a.text(2026.45, .1, "random", ha="left", va="center", color=INK2, fontsize=5.8)
    a.set_xlim(2017.6, 2026.4), a.set_ylim(0, .37)
    a.set_ylabel("Share of news events in top 10 % of hill area"), a.set_title("c) Frozen 2017 models, upazila scale"), a.set_xlabel("Year"), a.legend(ncol=2, loc="upper center")
    a = ax[1, 1]
    ks = sorted([k for k in LADDER if k in fa.index], key=lambda k: fa.auc[k])
    for i, k in enumerate(ks):
        dots(a, i, rec(3, "d", f"{k} 2023", fa.auc[k], "forward_a01", "auc"), rec(3, "d", f"{k} 2023 lo", fa.auc_lo[k], "forward_a01", "auc_lo"), rec(3, "d", f"{k} 2023 hi", fa.auc_hi[k], "forward_a01", "auc_hi"), k)
    a.set_yticks(range(len(ks))), a.set_yticklabels([NAME[k] for k in ks], fontsize=5.8), a.set_title("d) 2023 forward test (NASA, 6 Aug 2023)"), a.set_xlabel("AUC (95 % interval)")
    save(fig, 3)


def fig4():
    pc = pd.read_csv(T / "physical_consistency.csv").query("scheme == 'cv'").set_index("model")
    gs_ = pd.read_csv(T / "gate_shares.csv").query("set == 'hill area' and group == 'all'").set_index("expert")
    st = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    st = st[st.unit.str.startswith("cv")]
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
        f = 4
        nid = s.read(1, out_shape=(s.height // f, s.width // f), resampling=rasterio.enums.Resampling.nearest)
    n = int(max(st.node.max(), nid.max())) + 2
    cm = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
    cm.set_bad(SURF)
    fig = plt.figure(figsize=(7.2, 4.5), constrained_layout=True)
    g = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5])
    for i, (e, col, t) in enumerate((("G", "wG", "a) GNN weight"), ("X", "wX", "b) XGB weight"), ("F", "wF", "c) FoS weight"))):
        a = fig.add_subplot(g[i])
        v = np.full(n, np.nan, np.float32)
        v[st.node.to_numpy()] = st[col].to_numpy()
        im = a.imshow(np.where(nid >= 0, v[np.clip(nid, 0, n - 1)], np.nan), vmin=0, vmax=1, cmap=cm, interpolation="nearest")
        a.set_axis_off(), a.set_title(t)
        a.text(.02, .02, f"mean {rec(4, 'abc'[i], f'{e} mean weight', gs_.mean_weight[e], 'gate_shares', 'mean_weight'):.2f}", transform=a.transAxes, fontsize=6, color=INK2)
    fig.colorbar(im, ax=fig.axes, location="bottom", shrink=.45, label="Gate weight (catchment-fold test nodes)", pad=.02)
    a = fig.add_subplot(g[3])
    ks = sorted([k for k in LADDER if k in pc.index and k not in ("slope", "fos_pub")], key=lambda k: pc.share_very_safe[k])
    for i, k in enumerate(ks):
        dots(a, i, rec(4, "d", f"{k} very safe", pc.share_very_safe[k], "physical_consistency", "share_very_safe"), rec(4, "d", f"{k} lo", pc.share_lo[k], "physical_consistency", "share_lo"), rec(4, "d", f"{k} hi", pc.share_hi[k], "physical_consistency", "share_hi"), k)
    a.set_yticks(range(len(ks))), a.set_yticklabels([NAME[k] for k in ks], fontsize=5.8), a.set_title("d) Top 10 % area on very safe slopes"), a.set_xlabel("Share (95 % interval)")
    save(fig, 4)


def fig5():
    rb = pd.read_csv(T / "robustness.csv")
    va = pd.read_csv(T / "robustness_variants.csv").query("scheme == 'cv' and check != 'K00'")
    tu = pd.read_csv(T / "robustness_tuners.csv")
    fig = plt.figure(figsize=(7.2, 6.0), constrained_layout=True)
    g = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    a = fig.add_subplot(g[0, 0])
    a.axis("off"), a.set_title("a) The ten checks")
    a.set_xlim(0, 100), a.set_ylim(-.6, 10.5)
    for x, h in ((0, "Check"), (58, "Verdict"), (78, "Intervals excl. 0")):
        a.text(x, 10, h, fontweight="bold", fontsize=6.3)
    for i, r in enumerate(rb.itertuples()):
        y = 9 - i
        a.text(0, y, f"{i + 1}  {r.name}", fontsize=6.3, va="center")
        run = r.verdict != "Not run"
        a.text(58, y, ("✕ " if run else "– ") + r.verdict, fontsize=6.3, va="center", color=INK if run else INK2)
        if run:
            a.text(78, y, f"{rec(5, 'a', f'{r.check} share', r.share_ci_excl_zero, 'robustness', 'share_ci_excl_zero'):.0%}", fontsize=6.3, va="center", color=INK2)
    a = fig.add_subplot(g[0, 1])
    a.axvline(0, color=INK2, lw=.7)
    va = va.sort_values(["check", "variant"], ascending=False).reset_index(drop=True)
    for i, r in enumerate(va.itertuples()):
        dots(a, i, rec(5, "b", f"{r.variant} gain", r.gain, "robustness_variants", "gain"), rec(5, "b", f"{r.variant} lo", r.gain_lo, "robustness_variants", "gain_lo"), rec(5, "b", f"{r.variant} hi", r.gain_hi, "robustness_variants", "gain_hi"), "hybrid")
        a.text(1.01, i, f"rank {rec(5, 'b', f'{r.variant} rank', r.hybrid_rank, 'robustness_variants', 'hybrid_rank'):.0f}", transform=a.get_yaxis_transform(), va="center", fontsize=5.8, color=INK2)
    a.set_yticks(range(len(va))), a.set_yticklabels([x.replace(" 20-200 m", "").replace(" > 200 m", "").replace("steep >= 20 deg", "steep") for x in va.variant], fontsize=5.8), a.set_title("b) Hybrid minus XGB, catchment folds"), a.set_xlabel("AUC gain (95 % interval)")
    a = fig.add_subplot(g[1, 0])
    ts = tu[tu.part == "tuner_seed"]
    meth = ["woa", "tpe", "random"]
    off = {"hybrid": -.22, "xgb_full": 0, "physics_gnn": .22}
    for k in off:
        for j, me in enumerate(meth):
            v = ts[ts.method == me]
            a.scatter(np.full(len(v), j + off[k]), [rec(5, "c", f"{k} {me} s{s}", z, "robustness_tuners", k) for s, z in zip(v.seed, v[k])], s=13, color=c(k), edgecolor=SURF, linewidth=.5, label=NAME[k] if j == 0 else None)
    a.set_xticks(range(3)), a.set_xticklabels(["WOA", "TPE", "Random"]), a.grid(axis="x", visible=False), a.set_ylim(.797, .88), a.set_ylabel("Outer AUC, fold cv0"), a.set_title("c) Tuner and seed, one fold"), a.legend(ncol=3, loc="lower center")
    a = fig.add_subplot(g[1, 1])
    a.axvline(0, color=INK2, lw=.7)
    x = tu.sort_values("gain").reset_index(drop=True)
    for i, r in enumerate(x.itertuples()):
        lb = f"{r.method} s{r.seed}" + (f", {r.members} member{'s' if r.members > 1 else ''}" if r.part == "members" else "")
        dots(a, i, rec(5, "d", f"{lb} gain", r.gain, "robustness_tuners", "gain"), rec(5, "d", f"{lb} lo", r.gain_lo, "robustness_tuners", "gain_lo"), rec(5, "d", f"{lb} hi", r.gain_hi, "robustness_tuners", "gain_hi"), "hybrid", 10)
    a.set_yticks(range(len(x))), a.set_yticklabels([f"{r.method.upper() if r.method != 'random' else 'Random'} s{r.seed}" + (f" ({r.members}m)" if r.part == "members" else "") for r in x.itertuples()], fontsize=5.3)
    a.set_title("d) Hybrid minus XGB by tuner and seed, cv0"), a.set_xlabel("AUC gain (95 % interval)")
    save(fig, 5)


def fig6():
    sc = pd.read_csv(T / "daily_scores.csv").query("period == 'held-out 2024-26'").set_index("model")
    bt = pd.read_csv(T / "daily_bootstrap.csv")
    cf = pd.read_csv(T / "daily_coefs.csv").set_index("form").loc["comb"]
    ls = pd.read_csv(T / "daily_lead_summary.csv").query("year == '2018-2026'").set_index("model")
    st = pd.read_csv(T / "daily_storms.csv")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    a = ax[0, 0]
    a.axvline(0, color=INK2, lw=.7)
    pairs = [("comb", "lhasa_max"), ("ari7", "lhasa_max"), ("comb", "ari7"), ("comb", "XGB_r"), ("XGB_rs", "XGB_r"), ("LR_rs", "LR_r")]
    yt, yl = [], []
    for j, p in enumerate(("held-out 2024-26", "LOYO 2015-2026")):
        q = bt[bt.period == p].set_index(["a", "b"])
        for i, ab in enumerate(pairs):
            y = (len(pairs) - i) * 2 + (0.45 if j == 0 else -.45)
            r = q.loc[ab]
            lab = f"{ab[0]}-{ab[1]} {p}"
            xx, lo, hi = rec(6, "a", lab, r["diff"], "daily_bootstrap", "diff"), rec(6, "a", lab + " lo", r.ci_lo, "daily_bootstrap", "ci_lo"), rec(6, "a", lab + " hi", r.ci_hi, "daily_bootstrap", "ci_hi")
            col = "comb" if j == 0 else "x"
            a.plot([lo, hi], [y, y], color=c(col), lw=1.1)
            a.scatter([xx], [y], s=13, color=c(col), edgecolor=SURF, linewidth=.5, marker="o" if j == 0 else "s", label=p if i == 0 else None, zorder=3)
            if j == 0:
                yt.append((len(pairs) - i) * 2)
                yl.append(f"{NAME[ab[0]]} - {NAME[ab[1]]}")
    a.set_yticks(yt), a.set_yticklabels(yl, fontsize=5.5), a.set_xlabel("AUC difference (95 % interval, district-years)"), a.set_title("a) Paired tests"), a.legend(loc="lower right")
    a = ax[0, 1]
    ari = np.linspace(0, 150, 200)
    A = np.log1p(ari)
    b0, bA, bL, bAL = (rec(6, "b", f"coef {n}", cf[n], "daily_coefs", n) for n in ("b0", "A", "L", "AL"))
    for L, col, lab in ((-2, "#0d366b", "hybrid logit -2"), (-6, "#2a78d6", "hybrid logit -6"), (-10, "#86b6ef", "hybrid logit -10")):
        a.plot(ari, 1 / (1 + np.exp(-(b0 + bA * A + bL * L + bAL * A * L))), color=col, lw=1.4, label=lab)
    a.set_yscale("log"), a.set_xlabel("ari7 (mm)"), a.set_ylabel("Node-day hazard (case-control scale)"), a.set_title("b) Frozen daily model, ari7 x hybrid"), a.legend(loc="lower right")
    a = ax[1, 0]
    parts = [("ahead", "Ahead", "#184f95"), ("same_day", "Same day", "#5598e7"), ("late", "Late", "#b7d3f6"), ("missed", "Missed", GRAY)]
    ms = ["ari7", "comb", "lhasa_max"]
    for i, k in enumerate(ms):
        left = 0
        for col, lab, co in parts:
            v = rec(6, "c", f"{k} {col}", ls.loc[k, col], "daily_lead_summary", col)
            a.barh(2 - i, v - .3, left=left + .15, height=.55, color=co, label=lab if i == 0 else None)
            if v >= 3:
                a.text(left + v / 2, 2 - i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white" if col in ("ahead", "same_day") else INK)
            left += v
    a.set_yticks([2, 1, 0]), a.set_yticklabels([NAME[k] for k in ms]), a.grid(axis="y", visible=False), a.set_xlabel(f"Events 2018-2026 (n = {rec(6, 'c', 'events', ls.events['ari7'], 'daily_lead_summary', 'events'):.0f})")
    a.set_title("c) Alert timing, frozen thresholds"), a.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, -.42), columnspacing=.8, handlelength=1)
    a = ax[1, 1]
    mm = {"combined": "comb", "rain (pixel ari7)": "ari7", "static (hybrid)": "hybrid", "LHASA (own run)": "lhasa_max"}
    ss = list(st.storm.unique())
    for j, (k, mk) in enumerate(mm.items()):
        v = st[st.model == k].set_index("storm")
        a.scatter(np.arange(2) + (j - 1.5) * .1, [rec(6, "d", f"{k} {s}", v.upazila_auc[s], "daily_storms", "upazila_auc") for s in ss], s=24, color=c(mk), edgecolor=SURF, linewidth=.5, zorder=3, label={"comb": "Daily model", "ari7": "Rain (pixel ari7)", "hybrid": "Static hybrid", "lhasa_max": "LHASA v2"}[mk])
    a.grid(axis="x", visible=False)
    a.axhline(.5, color=INK2, lw=.7, ls="--")
    n = st.drop_duplicates("storm").set_index("storm").n_pos
    a.set_xticks(range(2)), a.set_xticklabels([f"{s} ({rec(6, 'd', f'{s} positives', n[s], 'daily_storms', 'n_pos'):.0f} upazilas)" for s in ss]), a.set_xlim(-.5, 1.5), a.set_ylabel("Upazila AUC"), a.set_title("d) Storm hindcasts (descriptive)"), a.legend(loc="lower center", ncol=2, fontsize=5.8)
    a.set_ylim(.25, .78)
    save(fig, 6)


def tables():
    l = pd.read_csv(T / "cleaning_ledger.csv")
    inv = l[l.part == "inventory"]
    rows = []
    for s, g in inv[inv.source != "all"].groupby("source", sort=False):
        i, o = g.records_in.iloc[0], g.records_out.iloc[-1]
        rows.append({"source": s, "records_in": int(rec("T1", "-", f"{s} in", i, "cleaning_ledger", "records_in")), "records_out": int(rec("T1", "-", f"{s} out", o, "cleaning_ledger", "records_out")), "last_step": g.step.iloc[-1]})
    t1 = pd.DataFrame(rows)
    t1.to_csv(T / "table1_data.csv", index=False)
    m = pd.read_csv(T / "metrics_summary.csv").query("model in @LADDER")
    rows = []
    for k in LADDER:
        r = {"model": NAME[k], "tier": m[m.model == k].tier.iloc[0]}
        for sc, nm in (("cv", "catchment"), ("lodo", "district")):
            x = m[(m.model == k) & (m.scheme == sc)].iloc[0]
            for me, lo, hi in (("auc", "auc_lo", "auc_hi"), ("sr_auc", "sr_auc_lo", "sr_auc_hi"), ("cap10", "cap10_lo", "cap10_hi")):
                r[f"{nm}_{me}"] = f"{rec('T2', '-', f'{k} {sc} {me}', x[me], 'metrics_summary', me):.3f} [{rec('T2', '-', f'{k} {sc} {lo}', x[lo], 'metrics_summary', lo):.3f}, {rec('T2', '-', f'{k} {sc} {hi}', x[hi], 'metrics_summary', hi):.3f}]"
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(T / "table2_ladder.csv", index=False)
    return t1, t2


def md(df, dec=3):
    d = df.copy()
    for c_ in d.columns:
        if pd.api.types.is_float_dtype(d[c_]):
            d[c_] = d[c_].map(lambda v: "" if pd.isna(v) else f"{v:.{dec}f}")
    d = d.fillna("").astype(str).apply(lambda s: s.str.replace("|", "/", regex=False).str.replace("\n", " "))
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.to_numpy()])


def convergence():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "runs/*S17_tune_*_full_cv0_*_k10s[0-9]/history.csv"))):
        name = f.split("/")[-2]
        m = "physics_gnn" if "physics_gnn" in name else "xgb_full"
        h = pd.read_csv(f)
        b = h.auc.fillna(0).cummax().to_numpy()
        rows.append({"model": m, "tuner": name.split("_cv0_")[1].split("_")[0], "seed": int(name[-1]), "evals": len(h), "best": b[-1], "at_25pct": b[len(b) // 4 - 1], "at_50pct": b[len(b) // 2 - 1], "evals_to_99pct": int(np.argmax(b >= .99 * b[-1]) + 1)})
    r = pd.DataFrame(rows)
    return r.groupby(["model", "tuner"]).agg(searches=("seed", "size"), evals=("evals", "median"), best_inner_mean=("best", "mean"), at_25pct=("at_25pct", "mean"), at_50pct=("at_50pct", "mean"), evals_to_99pct=("evals_to_99pct", "median")).reset_index()


def search_ranges():
    c = yaml.safe_load(open(ROOT / "config/tuner.yaml"))
    return pd.DataFrame([{"model": m, "parameter": p, **{k: str(x) for k, x in v.items()}} for m, ps in c["spaces"].items() for p, v in ps.items()])


def supplement(t1, t2):
    L = pd.read_csv(T / "cleaning_ledger.csv")
    co = pd.read_csv(T / "comparability.csv")
    cs = co.groupby(["model", "protocol"]).auc.mean().unstack().reset_index()
    pr = pd.read_csv(T / "daily_published_thresholds.csv").query("rain == 'qm' and period == 'held-out 2024-26'")
    secs = [("Table 1. Data and inventory after cleaning", md(t1)), ("Table 2. Accuracy ladder (mean outer value, 95 % catchment-bootstrap interval)", md(t2)),
            ("Supplementary Table 1. Robustness checks", "Rule: the hybrid ranks first and its gain over the best expert keeps its sign in every variant. Checks 6-9 were not run (author choice, pod budget). Check 10 ran on fold cv0 only, a fold with a stage-3 gain of +0.001; the catchment mean is +0.015.\n\n" + md(pd.read_csv(T / "robustness.csv").drop(columns=["run_id", "date"]))),
            ("Supplementary Table 2. Robustness variants, checks 1-3", md(pd.read_csv(T / "robustness_variants.csv"))), ("Supplementary Table 3. Tuner and seed, fold cv0", md(pd.read_csv(T / "robustness_tuners.csv"))),
            ("Supplementary Table 4. Ensemble size, every model and unit", md(pd.read_csv(T / "robustness_ensembles.csv"))), ("Supplementary Table 5. Tuner convergence, fold cv0 (best inner AUC so far, mean over seeds)", md(convergence())),
            ("Supplementary Table 6. Cleaning ledger", md(L, 0)), ("Supplementary Table 7. Comparability: mean AUC per protocol (cv catchment, lodo district, blk 5 km blocks, rnd random split)", md(cs)),
            ("Supplementary Table 8. Published thresholds, held-out 2024-26 (gauge-corrected IMERG)", md(pr)),
            ("Supplementary Table 9. Factor list", md(pd.read_csv(T / "factor_list.csv").drop(columns=["path"]))),
            ("Supplementary Table 10. Whale-optimiser search ranges", md(search_ranges())),
            ("Supplementary Table 11. Data manifest", md(pd.read_csv(ROOT / "data/raw/manifest.csv").groupby("dataset", sort=False).agg(source=("url_or_doi", "first"), licence=("licence", "first"), access=("access_date", "first"), files=("sha256", "size")).reset_index())),
            ("Sampling", "Check 6 (negative mixes, buffers, minimum polygon size) was not run, so no sampling table exists. All rungs share the same negatives and folds (Table 2).")]
    out = "# Supplementary Information\n\nGenerated by src/report/figures.py from results/tables. Do not edit by hand.\n\n" + "\n\n".join(f"## {a}\n\n{b}" for a, b in secs) + "\n"
    (ROOT / "manuscript").mkdir(exist_ok=True)
    (ROOT / "manuscript/supplement.md").write_text(out)


def build():
    r = Run("S20", "figures")
    style()
    FIG.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
        print(f.__name__, "done", flush=True)
    t1, t2 = tables()
    supplement(t1, t2)
    s = pd.DataFrame(REC)
    assert not s.duplicated(["figure", "panel", "label"]).any(), s[s.duplicated(["figure", "panel", "label"])].head().to_string()
    s["quantity"] = "fig" + s.figure.astype(str) + "_" + s.panel + "_" + s.label.str.replace(" ", "_")
    s.to_csv(FIG / "source_data.csv", index=False)
    today = date.today().isoformat()
    new = pd.DataFrame({"quantity": s.quantity, "value": s.value, "ci_low": np.nan, "ci_high": np.nan, "run_id": s.run_id, "source_file": "results/tables/" + s.table + ".csv", "task_id": "M04", "date": today})
    f = ROOT / "results/results_log.csv"
    old = pd.read_csv(f)
    pd.concat([old[~old.quantity.str.match(r"^fig\d_|^figT\d_")], new], ignore_index=True)[old.columns].to_csv(f, index=False)
    r.finish({"numbers": len(s)}, f"six figures, two tables, supplement; {len(s)} numbers registered", "M04 M05 C02")


def check():
    s = pd.read_csv(FIG / "source_data.csv")
    lg_ = pd.read_csv(ROOT / "results/results_log.csv").set_index("quantity")
    orphans = []
    cache = {}
    for r in s.itertuples():
        t = cache.setdefault(r.table, pd.read_csv(T / f"{r.table}.csv"))
        if r.quantity not in lg_.index:
            orphans.append((r.quantity, "no log row"))
            continue
        q = lg_.loc[r.quantity]
        if abs(float(q.value) - r.value) > 1e-9:
            orphans.append((r.quantity, "log value differs"))
        if pd.isna(q.run_id) or (r.table != "cleaning_ledger" and not glob.glob(str(ROOT / "runs" / str(q.run_id)))):
            orphans.append((r.quantity, "no run directory"))
        if not np.isclose(pd.to_numeric(t[r.column], errors="coerce"), r.value, rtol=1e-9, atol=1e-12).any():
            orphans.append((r.quantity, f"not in {r.table}.{r.column}"))
    print(f"{len(s)} numbers checked, {len(orphans)} orphans")
    for o in orphans[:30]:
        print(" ", o)
    missing = [f"fig{i}.png" for i in range(1, 7) if not (FIG / f"fig{i}.png").exists()] + [t for t in ("table1_data.csv", "table2_ladder.csv") if not (T / t).exists()]
    print("missing outputs:", missing or "none")
    return len(orphans) + len(missing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check"])
    a = ap.parse_args()
    if a.what == "build":
        build()
    else:
        raise SystemExit(1 if check() else 0)
