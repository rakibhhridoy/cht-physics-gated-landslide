"""December 2026 reruns for the npj NH draft of 9 Nov (master to-do: Landslide_TO_DO_list.xlsx, sheet Reruns).

Mac-only reruns that reuse the saved S16 all-data predictions and the storm test set of src.eval.storm_controls
(hill nodes of the 'all' unit minus training-landslide nodes; label = landslide mapped after 6 Aug 2023; 2,000
paired draws of whole HydroBASINS catchments). No model is refitted here.

  R12  distance to the nearest road (2024 OSM layer, node mean): training vs storm landslide nodes vs all hill
       nodes; catchment-bootstrap interval of the difference in medians and a Mann-Whitney U test (exploratory)
  R1   storm test by district: ROC-AUC, average precision and top-10 % lift per district for the GNN, baseline,
       hybrid and calibrated factor of safety; ROC-AUC split into within-district and between-district pairs;
       catchments holding storm landslides
  R4   storm ROC-AUC of each of the 10 ensemble members of the physics-guided GNN and the XGBoost baseline

  python -m src.eval.reruns_dec R12 R1 R4 [--draws 2000]
Writes results/tables/rerun_<id>*.csv and rows of results/results_log.csv (task ids R12, R1, R4).
"""
import argparse
import glob
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H
from src.eval.transfer import all_scores
from src.models import data as D

T = ROOT / "results/tables"
MAIN = {"physics_gnn": "physics-guided GNN", "xgb_full": "XGBoost baseline", "hybrid": "physics-gated hybrid",
        "fos_cal": "calibrated factor of safety"}
TODAY = date.today().isoformat()


def storm_set():
    d = D.load("r1")
    t, sc = all_scores(d)
    keep = (t.positive == 0).to_numpy()
    return t, sc, keep


def log_rows(rows):
    f = ROOT / "results/results_log.csv"
    old, new = pd.read_csv(f), pd.DataFrame(rows)
    pd.concat([old[~old.quantity.isin(new.quantity)], new], ignore_index=True)[old.columns].to_csv(f, index=False)


def row(q, v, run, src, task, lo=np.nan, hi=np.nan):
    return {"quantity": q, "value": float(v), "ci_low": lo, "ci_high": hi, "run_id": run.id, "source_file": src,
            "task_id": task, "date": TODAY}


# ---------------------------------------------------------------------------------------------------------- R12
def r12(draws):
    run = Run("S25", "R12_road_distance")
    t, _, keep = storm_set()
    rd = pd.read_parquet(ROOT / "data/processed/graph_r1/features.parquet", columns=["node", "dist_roads_mean"]) \
        .set_index("node").dist_roads_mean.reindex(t.node).to_numpy(np.float64)
    groups = {"train": (t.positive > 0).to_numpy(), "storm": keep & (t.fwd2023 > 0).to_numpy(),
              "hill": np.ones(len(t), bool)}
    groups = {k: v & np.isfinite(rd) for k, v in groups.items()}
    med = {k: float(np.median(rd[v])) for k, v in groups.items()}
    rng = np.random.default_rng(25)
    hb = t.hybas.to_numpy()
    bm = {k: np.full(draws, np.nan) for k in groups}
    for b0 in range(0, draws, 50):
        W = C.cluster_weights(hb, min(50, draws - b0), rng)
        for j, w in enumerate(W):
            for k, g in groups.items():
                x, ww = rd[g], w[g]
                if ww.sum() == 0:
                    continue
                o = np.argsort(x)
                cw = np.cumsum(ww[o])
                bm[k][b0 + j] = x[o][np.searchsorted(cw, cw[-1] / 2)]
    rows, out = [], []
    for a, z in (("storm", "train"), ("hill", "train"), ("hill", "storm")):
        dv = bm[a] - bm[z]
        u = mannwhitneyu(rd[groups[a]], rd[groups[z]], alternative="two-sided")
        out.append({"a": a, "b": z, "median_a_m": med[a], "median_b_m": med[z], "diff_m": med[a] - med[z],
                    "lo": np.nanquantile(dv, .025), "hi": np.nanquantile(dv, .975), "p_boot": C.boot_p(dv),
                    "mwu_p": float(u.pvalue), "n_a": int(groups[a].sum()), "n_b": int(groups[z].sum())})
    res = pd.DataFrame(out)
    res.to_csv(T / "rerun_R12_road_distance.csv", index=False)
    res.to_csv(run.dir / "rerun_R12_road_distance.csv", index=False)
    src = "results/tables/rerun_R12_road_distance.csv"
    for k, v in med.items():
        rows.append(row(f"R12_dist_roads_median_{k}_nodes_m", v, run, src, "R12"))
    for r in res.itertuples():
        rows.append(row(f"R12_dist_roads_median_{r.a}_minus_{r.b}_m", r.diff_m, run, src, "R12", r.lo, r.hi))
        rows.append(row(f"R12_dist_roads_{r.a}_vs_{r.b}_mwu_p", r.mwu_p, run, src, "R12"))
    log_rows(rows)
    print(res.round(4).to_string(index=False))
    run.finish({"medians": med}, f"R12 road distance medians train {med['train']:.0f} m, storm {med['storm']:.0f} m, "
               f"hill {med['hill']:.0f} m", "R12")


# ----------------------------------------------------------------------------------------------------------- R1
def pair_auc(s, y, g):
    """ROC-AUC over all positive-negative pairs, and over pairs within the same group / in different groups."""
    s = np.asarray(s, np.float64)
    tot = roc_auc_score(y, s)
    num_w = den_w = 0.0
    for k in np.unique(g):
        i = g == k
        npos, nneg = int(y[i].sum()), int((1 - y[i]).sum())
        if npos and nneg:
            num_w += roc_auc_score(y[i], s[i]) * npos * nneg
            den_w += npos * nneg
    P, N = int(y.sum()), int((1 - y).sum())
    den_b = P * N - den_w
    num_b = tot * P * N - num_w
    return tot, num_w / den_w, num_b / den_b, den_w / (P * N)


def r1(draws):
    run = Run("S25", "R1_storm_by_district")
    t, sc, keep = storm_set()
    tt = t[keep].reset_index(drop=True)
    y = (tt.fwd2023 > 0).to_numpy(int)
    dist = tt.district.to_numpy()
    out = []
    for dname in ["all", *sorted(np.unique(dist))]:
        i = np.ones(len(tt), bool) if dname == "all" else dist == dname
        if y[i].sum() == 0:
            out.append({"district": dname, "storm_nodes": 0, "hill_nodes": int(i.sum())})
            continue
        for m, lab in MAIN.items():
            s = sc[m][keep][i]
            o = np.argsort(-s)
            k10 = max(1, int(round(.10 * i.sum())))
            lift = y[i][o][:k10].mean() / y[i].mean()
            out.append({"district": dname, "model": m, "storm_nodes": int(y[i].sum()), "hill_nodes": int(i.sum()),
                        "auc": roc_auc_score(y[i], s), "ap": average_precision_score(y[i], s), "lift_top10": lift,
                        "base_rate": y[i].mean()})
    per = pd.DataFrame(out)
    dec = []
    for m in MAIN:
        tot, wi, be, share = pair_auc(sc[m][keep], y, dist)
        dec.append({"model": m, "auc_all": tot, "auc_within_district": wi, "auc_between_district": be,
                    "share_pairs_within": share})
    dec = pd.DataFrame(dec)
    g, x = dec.set_index("model").loc["physics_gnn"], dec.set_index("model").loc["xgb_full"]
    split = {"diff_all": g.auc_all - x.auc_all,
             "within_part": g.share_pairs_within * (g.auc_within_district - x.auc_within_district),
             "between_part": (1 - g.share_pairs_within) * (g.auc_between_district - x.auc_between_district)}
    ncat = int(tt.loc[y == 1, "hybas"].nunique())
    per.to_csv(T / "rerun_R1_storm_by_district.csv", index=False)
    dec.to_csv(T / "rerun_R1_within_between.csv", index=False)
    for f in ("rerun_R1_storm_by_district.csv", "rerun_R1_within_between.csv"):
        (run.dir / f).write_text((T / f).read_text())
    src = "results/tables/rerun_R1_storm_by_district.csv"
    rows = [row(f"R1_storm_{r.district}_{r.model}_{k}", getattr(r, k), run, src, "R1")
            for r in per.dropna(subset=["model"]).itertuples() for k in ("auc", "ap", "lift_top10")]
    rows += [row(f"R1_storm_{r.district}_storm_nodes", r.storm_nodes, run, src, "R1")
             for r in per.drop_duplicates("district").itertuples()]
    src2 = "results/tables/rerun_R1_within_between.csv"
    rows += [row(f"R1_storm_{r.model}_{k}", getattr(r, k), run, src2, "R1") for r in dec.itertuples()
             for k in ("auc_within_district", "auc_between_district", "share_pairs_within")]
    rows += [row(f"R1_storm_gnn_minus_xgb_{k}", v, run, src2, "R1") for k, v in split.items()]
    rows.append(row("R1_storm_catchments_with_storm_landslides", ncat, run, src, "R1"))
    log_rows(rows)
    pd.set_option("display.width", 250)
    print(per.round(3).to_string(index=False))
    print(dec.round(4).to_string(index=False))
    print({k: round(v, 4) for k, v in split.items()}, "catchments with storm landslides:", ncat)
    run.finish({**split, "catchments": ncat}, f"R1 GNN-XGB storm AUC {split['diff_all']:+.3f}: within-district "
               f"{split['within_part']:+.3f}, between {split['between_part']:+.3f}", "R1")


# ----------------------------------------------------------------------------------------------------------- R4
def r4(draws):
    run = Run("S25", "R4_member_spread")
    t, _, keep = storm_set()
    tt = t[keep].reset_index(drop=True)
    y = (tt.fwd2023 > 0).to_numpy(int)
    out = []
    for m, pat in (("physics_gnn", "S16_tune_physics_gnn_full_all_woa"), ("xgb_full", "S16_tune_xgb_full_all_woa")):
        f = sorted(glob.glob(str(ROOT / "runs" / f"*_{pat}" / "predictions.parquet")))[-1]
        pr = pd.read_parquet(f)
        pr = pr[pr.part == "outer"]
        for mem, g in pr.groupby("member"):
            s = g.set_index("node").score.reindex(tt.node).to_numpy(np.float64)
            ok = np.isfinite(s)
            out.append({"model": m, "member": int(mem), "auc": roc_auc_score(y[ok], s[ok]), "n_missing": int((~ok).sum()),
                        "run": f.split("/")[-2]})
    res = pd.DataFrame(out)
    summ = res.groupby("model").auc.agg(["median", "min", "max", "count"])
    gmin, xmed, xmax = summ.loc["physics_gnn", "min"], summ.loc["xgb_full", "median"], summ.loc["xgb_full", "max"]
    res.to_csv(T / "rerun_R4_member_auc.csv", index=False)
    res.to_csv(run.dir / "rerun_R4_member_auc.csv", index=False)
    src = "results/tables/rerun_R4_member_auc.csv"
    rows = [row(f"R4_storm_member_auc_{m}_{k}", summ.loc[m, k], run, src, "R4") for m in summ.index
            for k in ("median", "min", "max")]
    rows.append(row("R4_gnn_members_above_xgb_median", int((res[res.model == "physics_gnn"].auc > xmed).sum()), run, src, "R4"))
    rows.append(row("R4_gnn_members_above_xgb_max", int((res[res.model == "physics_gnn"].auc > xmax).sum()), run, src, "R4"))
    log_rows(rows)
    print(res.round(4).to_string(index=False))
    print(summ.round(4))
    run.finish(summ.to_dict(), f"R4 storm member AUC GNN {summ.loc['physics_gnn', 'min']:.3f}-{summ.loc['physics_gnn', 'max']:.3f}, "
               f"XGB {summ.loc['xgb_full', 'min']:.3f}-{xmax:.3f}; GNN min vs XGB median {gmin:.3f} vs {xmed:.3f}", "R4")


# ---------------------------------------------------------------------------------------------------------- R20
def r20(draws):
    """NASA global landslide susceptibility map (Stanley & Kirschbaum 2017, 2-27-23 release, 1 km, classes 1-5)
    as a node score: area-weighted mean class over each node's 30 m cells (class 127 = no data). Scored with no
    training under the three designs: mean ROC-AUC over the five catchment folds and the five district folds (test
    nodes as in metrics_outer), and on the storm test set. Slope (node P90) is scored the same way for reference."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window, from_bounds
    from src.common.runs import REUSE
    run = Run("S25", "R20_global_map_nodes")
    E = REUSE / "data"
    f = sorted(x for x in glob.glob(str(E / "raw/nasa_susceptibility/*.tif")) if "/._" not in x)[0]
    W_, S_, E_, N_ = 91.6, 20.6, 92.75, 23.8
    with rasterio.open(f) as s:
        win = from_bounds(W_, S_, E_, N_, s.transform).round_offsets().round_lengths()
        m = s.read(1, window=win).astype(np.float64)
        Tr = s.window_transform(win)
    m[m == 127] = np.nan
    Hh, Wd = m.shape
    d = D.load("r1")
    n = int(d.node.max()) + 1
    ssum, cnt = np.zeros(n), np.zeros(n)
    tf = Transformer.from_crs(32646, 4326, always_xy=True)
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as a:
        at = a.transform
        for y0 in range(0, a.height, 500):
            nd = a.read(1, window=Window(0, y0, a.width, min(500, a.height - y0)))
            rr, cc = np.nonzero(nd >= 0)
            if not len(rr):
                continue
            lo, la = tf.transform(at.c + (cc + .5) * at.a, at.f + (rr + y0 + .5) * at.e)
            ci, ri = np.floor((lo - Tr.c) / Tr.a).astype(int), np.floor((la - Tr.f) / Tr.e).astype(int)
            ok = (ci >= 0) & (ci < Wd) & (ri >= 0) & (ri < Hh)
            v = np.full(len(rr), np.nan)
            v[ok] = m[ri[ok], ci[ok]]
            g = nd[rr, cc].astype(np.int64)
            fin = np.isfinite(v)
            np.add.at(ssum, g[fin], v[fin])
            np.add.at(cnt, g[fin], 1)
    gmap = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    node_idx = d.node.to_numpy()
    d = d.assign(nasa_map=gmap[node_idx])
    rows_out = []
    for scheme, units in (("catchment", [f"cv{i}" for i in range(5)]), ("district", [f"lodo{i}" for i in range(5)])):
        per = {"nasa_map": [], "slope": []}
        for u in units:
            _, te, _ = D.outer_split(d, u)
            tt = d[te]
            y = (tt.positive > 0).to_numpy(int)
            for k, col in (("nasa_map", "nasa_map"), ("slope", "slope_p90")):
                s = tt[col].to_numpy(np.float64)
                ok = np.isfinite(s)
                per[k].append(roc_auc_score(y[ok], s[ok]))
        for k, v in per.items():
            rows_out.append({"design": scheme, "score": k, "auc_mean": float(np.mean(v)), "auc_min": float(np.min(v)),
                             "auc_max": float(np.max(v)), "folds": ",".join(f"{x:.3f}" for x in v)})
    t, sc, keep = storm_set()
    tt = t[keep].reset_index(drop=True)
    y = (tt.fwd2023 > 0).to_numpy(int)
    gm = pd.Series(gmap[t.node.to_numpy()][keep])
    for k, s in (("nasa_map", gm.to_numpy()), ("slope", sc["slope"][keep]), ("physics_gnn", sc["physics_gnn"][keep]),
                 ("xgb_full", sc["xgb_full"][keep]), ("hybrid", sc["hybrid"][keep])):
        ok = np.isfinite(s)
        rows_out.append({"design": "storm", "score": k, "auc_mean": roc_auc_score(y[ok], s[ok])})
    res = pd.DataFrame(rows_out)
    res["nodes_without_map"] = int(np.isnan(gmap[node_idx][d.hill.to_numpy()]).sum())
    res.to_csv(T / "rerun_R20_global_map_nodes.csv", index=False)
    res.to_csv(run.dir / "rerun_R20_global_map_nodes.csv", index=False)
    src = "results/tables/rerun_R20_global_map_nodes.csv"
    log_rows([row(f"R20_{r.design}_{r.score}_auc", r.auc_mean, run, src, "R20") for r in res.itertuples()])
    print(res.round(4).to_string(index=False))
    g = res.set_index(["design", "score"]).auc_mean
    run.finish({f"{a}_{b}": float(v) for (a, b), v in g.items()},
               f"R20 node-level global map AUC catchment {g['catchment', 'nasa_map']:.3f}, district "
               f"{g['district', 'nasa_map']:.3f}, storm {g['storm', 'nasa_map']:.3f}", "R20")


# ----------------------------------------------------------------------------------------------------------- R8
def r8(draws):
    """Node area (all 214,151 nodes of graph r1, and hill nodes) and the shift of points moved to the steepest cell
    within their location accuracy (<= 60 m) in step 3 of the cleaning, per inventory."""
    import geopandas as gpd
    run = Run("S25", "R8_node_area_snapping")
    d = D.load("r1")
    out = []
    for name, m in (("all_nodes", np.ones(len(d), bool)), ("hill_nodes", d.hill.to_numpy())):
        a = d.area_ha.to_numpy()[m]
        out.append({"item": f"node_area_ha_{name}", "n": int(m.sum()), "median": np.median(a),
                    "q25": np.quantile(a, .25), "q75": np.quantile(a, .75)})
    # inventory_clean.gpkg stores moved_m = 0 for every point (screen() never fills it), so replay cleaning steps
    # 1-3 in memory (read-only) and measure the shift of each moved point
    from src.clean import inventory as CI
    inv0, _ = CI.dedup(CI.harmonise(False))
    before = inv0.copy()
    after, _, moved, _ = CI.screen(inv0)
    shift = pd.Series({i: before.at[i, "geometry"].distance(after.at[i, "geometry"]) for i in moved})
    src_of = before.loc[moved, "source"]
    for src_ in ("rabby_li_2020", "nasa_open_2023"):
        mv = shift[src_of == src_].to_numpy(np.float64)
        out.append({"item": f"moved_m_{src_}", "n": len(mv), "median": np.median(mv), "q25": np.quantile(mv, .25),
                    "q75": np.quantile(mv, .75), "max": mv.max()})
    res = pd.DataFrame(out)
    res.to_csv(T / "rerun_R8_node_area_snapping.csv", index=False)
    res.to_csv(run.dir / "rerun_R8_node_area_snapping.csv", index=False)
    src = "results/tables/rerun_R8_node_area_snapping.csv"
    log_rows([row(f"R8_{r.item}_{k}", getattr(r, k), run, src, "R8") for r in res.itertuples() for k in ("n", "median", "q25", "q75")])
    print(res.round(2).to_string(index=False))
    run.finish({}, "R8 " + "; ".join(f"{r.item} median {r.median:.1f} (IQR {r.q25:.1f}-{r.q75:.1f}, n {r.n})" for r in res.itertuples()), "R8")


# ------------------------------------------------------------------------------------------------------ R9, R21
DAILY = "*_S19_daily_hazard"


def _daily():
    f = sorted(x for x in glob.glob(str(ROOT / "runs" / DAILY)) if glob.glob(x + "/daily_scores.parquet"))[-1]
    s = pd.read_parquet(f + "/daily_scores.parquet")
    s["date"] = pd.to_datetime(s.date)
    return s, f.split("/")[-1]


def r9(draws):
    """District-day skill restricted to the monsoon season (June-September): held-out 2024-26 (frozen fits, as in
    S19) and all years by leave-one-year-out. Hit rate = share of trigger days in the top 5 % of the period's scores;
    false-alarm days per district-year at that cut (src.daily.hazard.ops)."""
    from src.daily.hazard import ops
    run = Run("S25", "R9_monsoon_daily")
    s, src_run = _daily()
    out = []
    for period, k, col in (("held-out 2024-26", s.year >= 2024, {"comb": "comb_frozen", "ari7": "ari7", "lhasa_v2": "lhasa_max"}),
                           ("LOYO all years", s.year <= 2026, {"comb": "comb_loyo", "ari7": "ari7", "lhasa_v2": "lhasa_max"})):
        for season, mm in (("all months", s.date.dt.month > 0), ("June-September", s.date.dt.month.between(6, 9))):
            for m, c in col.items():
                q = s[k & mm & s[c].notna()]
                y = q.trigger.astype(int).to_numpy()
                if not y.sum():
                    continue
                out.append({"period": period, "season": season, "model": m, "n_days": len(q), "n_trig": int(y.sum()),
                            "auc": roc_auc_score(y, q[c]), "ap": average_precision_score(y, q[c]), **ops(y, q[c].to_numpy(), q)})
    res = pd.DataFrame(out)
    res.to_csv(T / "rerun_R9_monsoon_daily.csv", index=False)
    res.to_csv(run.dir / "rerun_R9_monsoon_daily.csv", index=False)
    src = "results/tables/rerun_R9_monsoon_daily.csv"
    log_rows([row(f"R9_{r.period}_{r.season}_{r.model}_{k}".replace(" ", "_"), getattr(r, k), run, src, "R9")
              for r in res.itertuples() for k in ("auc", "hit_top5pct", "false_alarm_days_per_dist_yr", "n_trig")])
    print(res.round(3).to_string(index=False))
    h = res[(res.period == "held-out 2024-26") & (res.season == "June-September")].set_index("model").auc
    run.finish({"source_run": src_run, **h.round(4).to_dict()}, "R9 held-out Jun-Sep AUC " + ", ".join(f"{k} {v:.3f}" for k, v in h.items()), "R9")


def r21(draws):
    """Original LHASA rule (Kirschbaum et al. 2015): alert when the 7-day antecedent rainfall index exceeds its 95th
    percentile on terrain of moderate or higher global susceptibility. At district level: every district holds such
    terrain, so a district-day alerts when its quantile-mapped ari7 >= the district's 95th percentile of all days
    2001-2017 (the training years used for every alert threshold in S19). Events and lead days use the S19 rule
    (trigger days within 3 days form one event; 2018-2026: 58 events); false-alarm days per district-year 2018-2026;
    held-out 2024-26 hit rate and false-alarm days per district-year for Supplementary Table S6."""
    run = Run("S25", "R21_lhasa_v1_rule")
    s, src_run = _daily()
    leads, fa, hold = [], [], []
    for dname, g in s.groupby("district"):
        g = g.set_index("date").sort_index()
        th = float(np.nanquantile(g.loc[g.index.year <= 2017, "ari7"], .95))
        al = g.ari7 >= th
        late = g[g.index.year >= 2018]
        fa.append({"district": dname, "threshold_mm": th,
                   "false_alarm_days_per_year_2018_26": float((al[late.index] & (late.trigger == 0)).sum() / late.index.year.nunique())})
        h = g[g.index.year >= 2024]
        hold.append({"district": dname, "trig": int(h.trigger.sum()), "hit": int((al[h.index] & (h.trigger == 1)).sum()),
                     "fa": int((al[h.index] & (h.trigger == 0)).sum()), "years": h.index.year.nunique()})
        trig = g.index[g.trigger == 1]
        ev = [trig[0]] + [b for a, b in zip(trig[:-1], trig[1:]) if (b - a).days > 3]
        for e in ev:
            if e.year < 2018:
                continue
            a = al.loc[:e]
            if a.iloc[-1] or a.iloc[-2]:
                k = len(a) - 1 if a.iloc[-1] else len(a) - 2
                while k > 0 and a.iloc[k - 1]:
                    k -= 1
                lead = (e - a.index[k]).days
            else:
                x = al.loc[e + pd.Timedelta(days=1): e + pd.Timedelta(days=2)]
                lead = -(x[x].index[0] - e).days if x.any() else np.nan
            leads.append({"district": dname, "event_start": e.date(), "lead_days": lead})
    L, F, Hd = pd.DataFrame(leads), pd.DataFrame(fa), pd.DataFrame(hold)
    summ = {"events": len(L), "ahead": int((L.lead_days > 0).sum()), "same_day": int((L.lead_days == 0).sum()),
            "late": int((L.lead_days < 0).sum()), "missed": int(L.lead_days.isna().sum()),
            "false_alarm_days_per_district_year_2018_26": float(F.false_alarm_days_per_year_2018_26.mean()),
            "heldout_trigger_days": int(Hd.trig.sum()), "heldout_hit_rate": float(Hd.hit.sum() / Hd.trig.sum()),
            "heldout_false_alarm_days_per_district_year": float(Hd.fa.sum() / Hd.years.sum())}
    for n, x in (("events", L), ("thresholds", F)):
        x.to_csv(T / f"rerun_R21_lhasa_v1_{n}.csv", index=False)
        x.to_csv(run.dir / f"rerun_R21_lhasa_v1_{n}.csv", index=False)
    pd.DataFrame([summ]).to_csv(T / "rerun_R21_lhasa_v1_summary.csv", index=False)
    src = "results/tables/rerun_R21_lhasa_v1_summary.csv"
    log_rows([row(f"R21_lhasa_v1_{k}", v, run, src, "R21") for k, v in summ.items()])
    print(F.round(2).to_string(index=False))
    print(summ)
    run.finish({"source_run": src_run, **summ}, f"R21 original LHASA rule: {summ['ahead']} ahead, {summ['same_day']} same day, "
               f"{summ['late']} late, {summ['missed']} missed of {summ['events']}; "
               f"{summ['false_alarm_days_per_district_year_2018_26']:.1f} false-alarm days per district-year", "R21")


# ----------------------------------------------------------------------------------------------------------- R6
ROAD_COLS = ("dist_roads", "road_cells")  # road-derived columns of the 'full' cell stack (2024 OSM layer)


def r6(draws, smoke=False):
    """XGBoost baseline and the hybrid without road features (exploratory). XGBoost is refitted on the 'full' cell
    stack minus dist_roads and road_cells with each unit's tuned settings (S11 per fold, S16 for 'all'; no new
    search), 10 members, outer and inner parts as in the original runs; the GNN and factor-of-safety experts are
    unchanged; the gate is refitted with its road input held at zero (its distance-to-road term drops out).
    Scores: mean outer ROC-AUC over catchment and district folds, and the storm test from the all-data stack."""
    import json
    from src.models import cells as CM
    from src.models import stack as St
    run = Run("S25", "R6_no_roads" + ("_smoke" if smoke else ""))
    C = CM.Cells("r1")
    C.meta["full_noroad"] = [c for c in C.meta["full"] if c not in ROAD_COLS]
    assert len(C.meta["full_noroad"]) == len(C.meta["full"]) - len(ROAD_COLS)
    d = D.load("r1")
    f = pd.read_parquet(St.G_DIR / "features.parquet", columns=["node", "hillcut_nf_mean", "dist_roads_mean", "buildings_2016_mean"])
    dg = d.merge(f, on="node", how="left").assign(dist_roads_mean=0.0)  # gate road input constant -> 0 after scaling
    units = ["cv0"] if smoke else [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)] + ["all"]
    members = 1 if smoke else 10
    res, storm = [], None
    for u in units:
        pat = "*_S16_tune_xgb_full_all_woa" if u == "all" else f"*_S11_tune_xgb_full_{u}_woa"
        best = json.load(open(H._one(pat) + "/best.json"))["best"]
        pr = CM.final(C, d, "xgb", "full_noroad", best, u, members=members, inner_oof=True)  # 'all': catchment-fold inner parts
        pr.to_parquet(run.dir / f"xgb_noroad_{u}.parquet", index=False)
        ex = St.expert_logits(u)
        ex["X"] = St.member_logit(pr, True)
        r, sp = St.unit_stack(dg, u, run, ex=ex)
        r["unit"] = u
        res.append(r)
        if u == "all":
            storm = sp
        print(r[["unit", "variant", "auc"]].round(3).to_string(index=False), flush=True)
    res = pd.concat(res, ignore_index=True)
    res["scheme"] = res.unit.str.rstrip("0123456789")
    out = [{"design": {"cv": "catchment", "lodo": "district"}[s], "model": m, "auc": res[(res.scheme == s) & (res.variant == v)].auc.mean()}
           for s in ("cv", "lodo") if (res.scheme == s).any() for m, v in (("xgb_noroad", "expert_X"), ("hybrid_noroad", "hybrid"))]
    if storm is not None:
        t, sc, keep = storm_set()
        st = storm.set_index("node").reindex(t.node[keep])
        y = (t[keep].fwd2023 > 0).to_numpy(int)
        for m, v in (("xgb_noroad", "expert_X"), ("hybrid_noroad", "hybrid")):
            out.append({"design": "storm", "model": m, "auc": roc_auc_score(y, st[v].to_numpy())})
        for m in ("xgb_full", "hybrid", "physics_gnn"):
            out.append({"design": "storm", "model": m + " (original)", "auc": roc_auc_score(y, sc[m][keep])})
    out = pd.DataFrame(out)
    tag = "_smoke" if smoke else ""
    res.to_csv(run.dir / "rerun_R6_units.csv", index=False)
    out.to_csv(run.dir / "rerun_R6_no_roads.csv", index=False)
    if not smoke:
        out.to_csv(T / "rerun_R6_no_roads.csv", index=False)
        res.to_csv(T / "rerun_R6_units.csv", index=False)
        log_rows([row(f"R6_{r.design}_{r.model}_auc".replace(" ", "_").replace("(", "").replace(")", ""), r.auc, run,
                      "results/tables/rerun_R6_no_roads.csv", "R6") for r in out.itertuples()])
    print(out.round(4).to_string(index=False))
    run.finish({f"{r.design}_{r.model}": float(r.auc) for r in out.itertuples()},
               "R6 no road features: " + "; ".join(f"{r.design} {r.model} {r.auc:.3f}" for r in out.itertuples()) + tag, "R6")


# ----------------------------------------------------------------------------------------------------------- R7
class _CutX:
    """Read-only view of the cell matrix in which the hill-cutting column keeps only changes of at least `thr` m
    (|SRTM - GLO-30| >= thr; smaller changes set to 0, missing values kept). The cache on disk is not modified."""

    def __init__(self, X, j, thr):
        self.X, self.j, self.thr = X, j, thr
        self.shape, self.dtype = X.shape, X.dtype

    def __getitem__(self, idx):
        a = np.array(self.X[idx])
        c = a[:, self.j].astype(np.float32)
        a[:, self.j] = np.where(np.isnan(c) | (np.abs(c) >= self.thr), c, 0)
        return a


def r7(draws, smoke=False):
    """Hill-cutting index threshold (exploratory). The main analysis uses the continuous index (SRTM - GLO-30 on
    non-forest cells, no threshold). Here cell changes smaller than 2, 3, 5 or 10 m are set to zero, both in the
    XGBoost cell stack and in the node-mean hill-cutting input of the gate; XGBoost is refitted with each catchment
    fold's tuned settings (no new search, 10 members, outer and inner parts) and the hybrid restacked. Catchment folds
    only (workbook R7)."""
    import copy
    import json
    from src.models import cells as CM
    from src.models import stack as St
    run = Run("S25", "R7_hillcut_threshold" + ("_smoke" if smoke else ""))
    C = CM.Cells("r1")
    j = C.col["hillcut_nf"]
    d = D.load("r1")
    f = pd.read_parquet(St.G_DIR / "features.parquet", columns=["node", "hillcut_nf_mean", "dist_roads_mean", "buildings_2016_mean"])
    d0 = d.merge(f, on="node", how="left")
    n = int(C.node.max()) + 1
    units = ["cv0"] if smoke else [f"cv{i}" for i in range(5)]
    thrs = [3] if smoke else [2, 3, 5, 10]
    members = 1 if smoke else 10
    res = []
    for thr in thrs:
        s, c = np.zeros(n), np.zeros(n)
        for a in range(0, len(C.node), 5_000_000):
            v = np.asarray(C.X[a:a + 5_000_000, j], np.float64)
            ok = np.isfinite(v)
            v = np.where(np.abs(v) >= thr, v, 0)
            nd = C.node[a:a + 5_000_000]
            np.add.at(s, nd[ok], v[ok])
            np.add.at(c, nd[ok], 1)
        hm = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        dg = d0.assign(hillcut_nf_mean=hm[d0.node.to_numpy()])
        Ct = copy.copy(C)
        Ct.X = _CutX(C.X, j, thr)
        for u in units:
            best = json.load(open(H._one(f"*_S11_tune_xgb_full_{u}_woa") + "/best.json"))["best"]
            pr = CM.final(Ct, d, "xgb", "full", best, u, members=members, inner_oof=True)
            ex = St.expert_logits(u)
            ex["X"] = St.member_logit(pr, True)
            r, _ = St.unit_stack(dg, u, run, ex=ex)
            r = r.assign(unit=u, threshold_m=thr)
            res.append(r)
            print(r[["unit", "threshold_m", "variant", "auc"]].round(3).to_string(index=False), flush=True)
    res = pd.concat(res, ignore_index=True)
    out = res[res.variant.isin(["expert_X", "hybrid"])].groupby(["threshold_m", "variant"]).auc.mean().unstack().reset_index()
    base = pd.read_csv(T / "metrics_outer.csv")
    base = base[base.scheme == "cv"].groupby("model").auc.mean()
    out = pd.concat([pd.DataFrame([{"threshold_m": 0, "expert_X": base["xgb_full"], "hybrid": base["hybrid"]}]), out], ignore_index=True)
    out = out.rename(columns={"expert_X": "xgb_auc", "hybrid": "hybrid_auc"})
    res.to_csv(run.dir / "rerun_R7_units.csv", index=False)
    out.to_csv(run.dir / "rerun_R7_hillcut_threshold.csv", index=False)
    if not smoke:
        out.to_csv(T / "rerun_R7_hillcut_threshold.csv", index=False)
        res.to_csv(T / "rerun_R7_units.csv", index=False)
        log_rows([row(f"R7_catchment_{m}_thr{int(r.threshold_m)}m", getattr(r, m), run, "results/tables/rerun_R7_hillcut_threshold.csv", "R7")
                  for r in out.itertuples() for m in ("xgb_auc", "hybrid_auc")])
    print(out.round(4).to_string(index=False))
    run.finish({f"thr{int(r.threshold_m)}": [float(r.xgb_auc), float(r.hybrid_auc)] for r in out.itertuples()},
               "R7 catchment AUC by hill-cut threshold (xgb/hybrid): " + "; ".join(
                   f"{int(r.threshold_m)} m {r.xgb_auc:.3f}/{r.hybrid_auc:.3f}" for r in out.itertuples()) + ("_smoke" if smoke else ""), "R7")


# ------------------------------------------------------------------------------------------------------ R3, R5
def _member_mean(glob_pat, is_prob):
    f = sorted(glob.glob(str(ROOT / "runs" / glob_pat / "predictions.parquet")))
    if not f:
        return None
    L, _ = H.member_mean(f[-1], is_prob)
    return L


def r35(draws):
    """Score R3 (physics GNN with physics-loss weights 0, tag r3nophys) and R5 (random negatives, tag r5rand, GNN
    and XGBoost) against the original runs: mean outer ROC-AUC on the five catchment folds (test nodes as in
    metrics_outer) and the storm test from the all-data unit, with the paired catchment-bootstrap difference to the
    original model on the storm (exploratory, unadjusted)."""
    run = Run("S25", "R3_R5_scores")
    d = D.load("r1")
    variants = {"physics_gnn_r3nophys": ("tune_physics_gnn_full_{u}_woa_r3nophys", False),
                "physics_gnn_r5rand": ("tune_physics_gnn_full_{u}_woa_r5rand", False),
                "xgb_full_r5rand": ("tune_xgb_full_{u}_woa_r5rand", True)}
    orig = {"physics_gnn": ("tune_physics_gnn_full_{u}_woa", False), "xgb_full": ("tune_xgb_full_{u}_woa", True)}
    t, sc, keep = storm_set()
    tt = t[keep].reset_index(drop=True)
    y = (tt.fwd2023 > 0).to_numpy(float)
    out, storm_scores = [], {}
    for name, (pat, prob) in {**variants, **orig}.items():
        aucs = []
        for k in range(5):
            L = _member_mean("*_S1[12]_" + pat.format(u=f"cv{k}"), prob)
            if L is None:
                break
            _, te, _ = D.outer_split(d, f"cv{k}")
            tk = d[te]
            aucs.append(roc_auc_score(tk.positive.to_numpy(), L.reindex(tk.node).to_numpy()))
        La = _member_mean("*_S16_" + pat.format(u="all"), prob)
        s = None if La is None else La.reindex(t.node).to_numpy()[keep]
        if s is not None:
            storm_scores[name] = s
        out.append({"model": name, "catchment_auc": np.mean(aucs) if len(aucs) == 5 else np.nan,
                    "storm_auc": roc_auc_score(y, s) if s is not None else np.nan})
    res = pd.DataFrame(out)
    cmp = []
    pairs = [("physics_gnn_r3nophys", "physics_gnn"), ("physics_gnn_r5rand", "physics_gnn"), ("xgb_full_r5rand", "xgb_full"),
             ("physics_gnn_r5rand", "xgb_full_r5rand"), ("physics_gnn", "xgb_full")]
    rng = np.random.default_rng(35)
    R = {m: C.Ranked(s) for m, s in storm_scores.items()}
    pts, a = tt.fwd2023_points.to_numpy(float), tt.area_ha.to_numpy()
    bt = {m: np.full(draws, np.nan) for m in R}
    for b0 in range(0, draws, 100):
        W = C.cluster_weights(tt.hybas.to_numpy(), min(100, draws - b0), rng)
        ok = (W * y).sum(1) > 0
        for m in R:
            bt[m][b0:b0 + len(W)] = np.where(ok, C.metrics(R[m], W, y, pts, a)["auc"], np.nan)
    for x, z in pairs:
        if x in R and z in R:
            dv = bt[x] - bt[z]
            cmp.append({"a": x, "b": z, "diff": roc_auc_score(y, storm_scores[x]) - roc_auc_score(y, storm_scores[z]),
                        "lo": np.nanquantile(dv, .025), "hi": np.nanquantile(dv, .975), "p_unadj": C.boot_p(dv)})
    cmp = pd.DataFrame(cmp)
    for n, x in (("rerun_R3_R5_scores", res), ("rerun_R3_R5_storm_comparisons", cmp)):
        x.to_csv(T / f"{n}.csv", index=False)
        x.to_csv(run.dir / f"{n}.csv", index=False)
    rows = [row(f"R35_{r.model}_{k}", getattr(r, k), run, "results/tables/rerun_R3_R5_scores.csv", "R3 R5")
            for r in res.itertuples() for k in ("catchment_auc", "storm_auc") if np.isfinite(getattr(r, k))]
    rows += [row(f"R35_storm_{r.a}_minus_{r.b}", r.diff, run, "results/tables/rerun_R3_R5_storm_comparisons.csv", "R3 R5", r.lo, r.hi)
             for r in cmp.itertuples()]
    log_rows(rows)
    print(res.round(4).to_string(index=False))
    print(cmp.round(4).to_string(index=False))
    run.finish({}, "R3/R5: " + "; ".join(f"{r.model} cv {r.catchment_auc:.3f} storm {r.storm_auc:.3f}" for r in res.itertuples()), "R3 R5")


# ---------------------------------------------------------------------------------------------------------- RC1
LADDER17 = ["slope", "fos_pub", "fos_cal", "logreg_b16", "rf_b16", "mlp_b16", "xgb_b16", "xgb_full", "gcn", "sage",
            "gat", "rgcn", "physics_gnn_unbounded", "physics_gnn", "mean", "nn_logistic", "hybrid"]


def _rank(aucs, among):
    s = pd.Series({m: v for m, v in aucs.items() if m in among}).sort_values(ascending=False)
    return int(list(s.index).index("hybrid") + 1), s.index[0], float(s.iloc[0]), len(s)


def rc1(draws):
    """Rank of the hybrid among the 17 ladder models of Table 2 in robustness checks 1-3 (K01-K03, variants of the
    test set), 5 (frozen model by year, top-10 % capture as in robust.py) and 6 (old check 10: tuner, seed and
    ensemble size on catchment fold cv0). Same AUCs as src.eval.robust; only the comparison set changes. The rank
    among every scored model (which adds the full-stack logistic regression, random forest and MLP) is kept too."""
    from src.eval import robust as Rb
    run = Run("S25", "RC1_robustness_ranks")
    d = D.load("r1")
    units = [f"cv{i}" for i in range(5)] + [f"lodo{i}" for i in range(5)]
    r, _ = Rb.evaluate(d, units, Rb.node_context(d), 0, False)
    r = r.assign(scheme=r.unit.str.rstrip("0123456789"))
    out = []
    for (chk, name, sch), g in r[~r.model.str.startswith("ablate")].groupby(["check", "variant", "scheme"], sort=False):
        m = g.groupby("model").auc.mean()
        k17, f17, a17, n17 = _rank(m, LADDER17)
        kall, fall, aall, nall = _rank(m, list(m.index))
        out.append({"check": chk, "variant": name, "scheme": sch, "hybrid_auc": m["hybrid"], "rank_ladder17": k17,
                    "first_ladder17": f17, "first_auc_ladder17": a17, "n_ladder": n17, "rank_all": kall, "first_all": fall,
                    "first_auc_all": aall, "n_all": nall})
    fy = pd.read_csv(T / "forward_years.csv")
    fy = fy[(fy.set.str.len() == 4) & ~fy.model.str.startswith("ablate")]
    for yr, g in fy.groupby("set"):
        m = g.set_index("model").capture10
        k17, f17, a17, n17 = _rank(m, LADDER17)
        kall, fall, aall, nall = _rank(m, list(m.index))
        out.append({"check": "K05", "variant": f"year {yr} (top-10 % capture)", "scheme": "frozen", "hybrid_auc": m["hybrid"],
                    "rank_ladder17": k17, "first_ladder17": f17, "first_auc_ladder17": a17, "n_ladder": n17,
                    "rank_all": kall, "first_all": fall, "first_auc_all": aall, "n_all": nall})
    stack = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    t, sc, _, _ = H.unit_scores(d, "cv0", stack)
    y = t.positive.to_numpy()
    fixed = {m: roc_auc_score(y, s) for m, (s, _) in sc.items()
             if m not in {"hybrid", "xgb_full", "physics_gnn", "mean", "nn_logistic", "fos_cal"} and not m.startswith("ablate")}
    tu = pd.read_csv(T / "robustness_tuners.csv")
    for x in tu.itertuples():
        here = {"hybrid": x.hybrid, "xgb_full": x.xgb_full, "physics_gnn": x.physics_gnn, "fos_cal": x.fos_cal, "mean": x.mean,
                "nn_logistic": x.nn_logistic, **fixed}
        k17, f17, a17, n17 = _rank(here, LADDER17)
        kall, fall, aall, nall = _rank(here, list(here))
        out.append({"check": "K10 (check 6)", "variant": f"{x.part} {x.method} s{x.seed} k{x.members}", "scheme": "cv0",
                    "hybrid_auc": x.hybrid, "rank_ladder17": k17, "first_ladder17": f17, "first_auc_ladder17": a17,
                    "n_ladder": n17, "rank_all": kall, "first_all": fall, "first_auc_all": aall, "n_all": nall,
                    "check_old_rank": x.hybrid_rank})
    res = pd.DataFrame(out)
    res.to_csv(T / "rerun_RC1_robustness_ranks.csv", index=False)
    res.to_csv(run.dir / "rerun_RC1_robustness_ranks.csv", index=False)
    src = "results/tables/rerun_RC1_robustness_ranks.csv"
    rows = [row(f"RC1_{r.check.split()[0]}_{r.variant}_{r.scheme}_rank_ladder17".replace(" ", "_"), r.rank_ladder17, run, src, "RC1")
            for r in res.itertuples()]
    k6 = res[res.check.str.startswith("K10")]
    rows.append(row("RC1_check6_runs_hybrid_first_ladder17", int((k6.rank_ladder17 == 1).sum()), run, src, "RC1"))
    log_rows(rows)
    pd.set_option("display.width", 250)
    print(res.drop(columns=[c for c in ("check_old_rank",) if c in res]).round(3).to_string(index=False))
    run.finish({"check6_first": int((k6.rank_ladder17 == 1).sum()), "check6_runs": len(k6)},
               f"RC1 hybrid first among the 17 ladder models in {int((k6.rank_ladder17 == 1).sum())} of {len(k6)} check-6 runs", "RC1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    F = {"R12": r12, "R1": r1, "R4": r4, "R20": r20, "RC1": rc1, "R8": r8, "R9": r9, "R21": r21, "R6": r6, "R7": r7, "R35": r35}
    for i in a.ids:
        F[i](a.draws, smoke=True) if (a.smoke and i in ("R6", "R7")) else F[i](a.draws)
