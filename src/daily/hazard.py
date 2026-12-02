"""S19 (D01-D07, module 9 of the framework): daily hazard, ported from the earlier project's 62, 63, 48, 49, 54, 67 and 50
(read-only; the rainfall columns of district_day.parquet and our LHASA v2 run, 34_lhasa_own.py, are reused; its trigger column is
replaced by district-days of the frozen cleaned inventory, day-dated with no other trigger). No Taiwan (Gaemi deferred).

D01 node-day model: logit P(n, t) = b0 + b1 A + b2 L + b3 A L, A = log(1 + ari7) of node n's district on day t (exponent 2,
gauge-corrected IMERG), L = catchment out-of-fold hybrid logit of node n (S14; nodes in fold borders have none and are left
out). Positives: day-dated Rabby & Li and GLC points with a rain trigger on node n and date t (all <= 2017, the inventory's
end). Controls: 100 random hill node x day pairs per positive. District hazard = area-weighted mean of P over hill nodes
(200 quantile bins of L). Forms: comb, noint (b3 = 0), rain (A only). Frozen: fitted on years <= 2017 and scored on every
later day. LOYO: every year with a trigger left out; L is spatially, not temporally, out of fold, so inventory years share
static positives and only the years after 2017 are a clean test.
Comparisons on the same district-days: ari7 alone; learned models on 1, 3, 7, 30-day rain (+ district, day of year; logistic
and monotone XGBoost, LOYO and fitted on <= 2023), with and without ERA5-Land soil moisture of the day before; LHASA v2.
D03 paired district-year bootstrap (2,000 draws), Holm within each period. D04 published thresholds. D05 isotonic and Platt
fitted on LOYO scores of the training years <= 2023, tested on 2024-26. Alert levels and lead times: per-district threshold at
a budget of 5 false-alarm days per district-year on May-Oct non-trigger days of years <= 2017 (LHASA: 2015-2017), frozen and
scored on 2018-2026. D02 storm hindcasts at upazila scale, descriptive. D06 NASA map at its native 1 km.

  python -m src.daily.hazard run [--draws 2000]     D01, D03, D04, D05, lead times
  python -m src.daily.hazard storms                 D02
  python -m src.daily.hazard nasa                   D06
  python -m src.daily.hazard close                  decision rule, results log
"""
import argparse
import glob
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.clean.common import E
from src.common.runs import ROOT, Run
from src.eval import core as C
from src.eval import headline as H
from src.models import data as D

T = ROOT / "results/tables"
LHASA = E.parent / "results/models/lhasa_district_day.parquet"
FORMS = {"comb": ["A", "L", "AL"], "noint": ["A", "L"], "rain": ["A"]}
BUDGET = 5
RAIN = ["r1", "r3", "r7", "r30"]
STORMS = {"Aug 2024": ("2024-08-16", "2024-08-20"), "Jul 2026": ("2026-07-05", "2026-07-11")}
PAIRS = [("comb", "ari7"), ("comb", "lhasa_max"), ("comb", "lhasa_mean"), ("ari7", "lhasa_max"), ("ari7", "lhasa_mean"), ("comb", "noint"),
         ("comb", "rain"), ("comb", "LR_r"), ("comb", "XGB_r"), ("ari7", "XGB_r"), ("LR_rs", "LR_r"), ("XGB_rs", "XGB_r")]


def district_days():
    """Rain table with trigger = a day-dated record without another trigger in the cleaned inventory (S05, frozen)."""
    t = pd.read_parquet(E / "processed/district_day.parquet")
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    x = inv[(inv.date_precision == "day") & inv.date.notna() & ~inv.other_trigger]
    lab = pd.DataFrame({"district": x.district, "date": pd.to_datetime(x.date).dt.normalize()}).drop_duplicates().assign(lab=True)
    t = t.drop(columns="trigger").merge(lab, on=["district", "date"], how="left")
    t["trigger"] = t.lab.fillna(False).astype(bool)
    assert t.trigger.sum() == len(lab), "a cleaned district-day has no row in the rain table"
    return t.drop(columns="lab")


def oof_stack():
    s = pd.read_parquet(H._one("*_S14_hybrid_stack") + "/predictions.parquet")
    return s[s.unit.str.startswith("cv")].set_index("node")


def soil_moisture():
    sm = xr.open_mfdataset(sorted(f for f in glob.glob(str(E / "interim/rain/era5l_sm_*.nc")) if "/._" not in f), combine="by_coords").load()
    lat, lon = sm.lat.values, sm.lon.values
    dist = gpd.read_file(E / "processed/domains.gpkg", layer="districts").to_crs(4326)
    f = 10
    tr = from_origin(lon[0] - 0.05, lat[0] + 0.05, 0.01, 0.01)
    fine = rasterize(((g, i + 1) for i, g in enumerate(dist.geometry)), out_shape=(len(lat) * f, len(lon) * f), transform=tr)
    rows = []
    for i, name in enumerate(dist.district):
        w = (fine == i + 1).reshape(len(lat), f, len(lon), f).mean(axis=(1, 3))
        for v in ("sm1", "sm2"):
            a = sm[v].values
            ok = np.isfinite(a)
            rows.append(pd.DataFrame({"district": name, "date": sm.time.values, "var": v,
                                      "val": np.nansum(np.where(ok, a, 0) * w, axis=(1, 2)) / np.maximum(np.sum(ok * w, axis=(1, 2)), 1e-9)}))
    s = pd.concat(rows).pivot_table(index=["district", "date"], columns="var", values="val").reset_index().sort_values(["district", "date"])
    for v in ("sm1", "sm2"):
        s[f"{v}_lag1"] = s.groupby("district")[v].shift(1)  # no same-day information
    return s[["district", "date", "sm1_lag1", "sm2_lag1"]]


def fit(df, cols):
    X = pd.DataFrame({"A": df.A, "L": df.L}).assign(AL=df.A * df.L)[cols].to_numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=100.0, max_iter=5000).fit((X - mu) / sd, df.y)
    b = m.coef_[0] / sd
    return m.intercept_[0] - (b * mu).sum(), dict(zip(cols, b))


def district_score(tt, b0, b, bins):
    out = np.empty(len(tt))
    for dist, idx in tt.groupby("district").indices.items():
        lm, wt = bins[dist]
        A = tt.A.to_numpy()[idx][:, None]
        eta = b0 + b.get("A", 0) * A + b.get("L", 0) * lm[None, :] + b.get("AL", 0) * A * lm[None, :]
        out[idx] = (1 / (1 + np.exp(-eta)) * wt[None, :]).sum(1)
    return out


def learned(t, name, cols):
    """LOYO and <= 2023 fits of a district-day model on the rows that have every column."""
    k = t[cols].notna().all(axis=1).to_numpy()
    X, y, yr = t.loc[k, cols], t.trigger[k].astype(int).to_numpy(), t.year[k].to_numpy()

    def mk(yy):
        if name == "LR":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
        mono = tuple(1 if c in RAIN or c.startswith("sm") else 0 for c in cols)
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, monotone_constraints=mono,
                             scale_pos_weight=(yy == 0).sum() / (yy == 1).sum(), n_jobs=6, random_state=0)
    lo = np.full(len(X), np.nan)
    for v in sorted(set(yr[y == 1])):
        te = yr == v
        lo[te] = mk(y[~te]).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    tr, te = yr <= 2023, yr >= 2024
    ho = np.full(len(X), np.nan)
    ho[te] = mk(y[tr]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    a, b = np.full(len(t), np.nan), np.full(len(t), np.nan)
    a[k], b[k] = lo, ho
    return a, b


def ops(y, s, sub):
    f = s >= np.quantile(s, 0.95)
    fa = sub.assign(f=f, y=y).groupby(["district", sub.date.dt.year]).apply(lambda q: (q.f & (q.y == 0)).sum(), include_groups=False).mean()
    return {"hit_top5pct": float(f[y == 1].mean()), "false_alarm_days_per_dist_yr": float(fa)}


def boot(sub, a, b, draws):
    rng = np.random.default_rng(19)
    sub = sub.reset_index(drop=True)
    gr = sub.groupby("dy").indices
    keys = np.array(list(gr))
    y, sa, sb = sub.trigger.to_numpy().astype(int), sub[a].to_numpy(), sub[b].to_numpy()
    out = np.full(draws, np.nan)
    for i in range(draws):
        ix = np.concatenate([gr[k] for k in rng.choice(keys, len(keys))])
        if 0 < y[ix].sum() < len(ix):
            out[i] = roc_auc_score(y[ix], sa[ix]) - roc_auc_score(y[ix], sb[ix])
    return out[np.isfinite(out)]


def lg(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def calibration(s):
    rows, rel = [], []
    y = s.trigger.astype(int)
    tr, te = (s.year <= 2023) & s.comb.notna() & s.ari7_l.notna(), s.year >= 2024
    for m, lo, ho in (("comb", "comb_loyo", "comb_frozen"), ("ari7", "ari7_l", "ari7_h")):
        trn, tst = s.loc[tr, lo].to_numpy(), s.loc[te, ho].to_numpy()
        yt, ye = y[tr].to_numpy(), y[te].to_numpy()
        pl = LogisticRegression(C=1e4, max_iter=2000).fit(lg(trn)[:, None], yt)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(trn, yt)
        P = {"platt": pl.predict_proba(lg(tst)[:, None])[:, 1], "isotonic": iso.predict(tst)}
        for k, p in P.items():
            cs = LogisticRegression(C=1e6).fit(lg(p)[:, None], ye)
            rows.append({"model": m, "calibration": k, "n_days": len(ye), "observed": int(ye.sum()), "expected": float(p.sum()),
                         "obs_over_exp": float(ye.sum() / p.sum()), "brier": brier_score_loss(ye, p), "auc": roc_auc_score(ye, p),
                         "cal_slope": float(cs.coef_[0][0]), "cal_intercept": float(cs.intercept_[0])})
            q = pd.qcut(p, 10, duplicates="drop", labels=False)
            rel.append(pd.DataFrame({"p": p, "y": ye, "b": q}).groupby("b").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index().assign(model=m, calibration=k))
    return pd.DataFrame(rows), pd.concat(rel, ignore_index=True)


def lead_times(s):
    rows, thr_rows = [], []
    for col, name in (("comb_frozen", "comb"), ("ari7", "ari7"), ("lhasa_max", "lhasa_max")):
        for d, g in s.groupby("district"):
            g = g.set_index("date").sort_index()
            q = g[(g.trigger == 0) & (g.index.month >= 5) & (g.index.month <= 10) & (g.index.year <= 2017) & g[col].notna()][col]
            th = np.sort(q.to_numpy())[::-1][BUDGET * q.index.year.nunique() - 1]
            al = g[col] >= th
            late = g[g.index.year >= 2018]
            n_y = late.index.year.nunique()
            thr_rows.append({"model": name, "district": d, "threshold": th, "train_years": q.index.year.nunique(),
                             "false_alarm_days_per_year_2018_26": float((al[late.index] & (late.trigger == 0)).sum() / n_y), "budget": BUDGET})
            trig = g.index[g.trigger == 1]
            ev = [trig[0]] + [b for a, b in zip(trig[:-1], trig[1:]) if (b - a).days > 3]  # within 3 days: one event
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
                rows.append({"model": name, "district": d, "event_start": e.date(), "year": e.year, "lead_days": lead})
    r = pd.DataFrame(rows)
    f = lambda z: z.assign(ahead=z.lead_days > 0, same=z.lead_days == 0, late=z.lead_days < 0, missed=z.lead_days.isna())
    a = lambda g: g.agg(events=("lead_days", "size"), ahead=("ahead", "sum"), same_day=("same", "sum"), late=("late", "sum"),
                        missed=("missed", "sum"), median_lead=("lead_days", "median"), max_lead=("lead_days", "max"))
    s1 = a(f(r).groupby(["model", "year"])).reset_index()
    s2 = a(f(r).groupby("model")).reset_index().assign(year="2018-2026")
    return r, pd.concat([s2, s1], ignore_index=True), pd.DataFrame(thr_rows)


def published(t):
    t = t.sort_values(["district", "date"])
    for r in ("raw", "qm"):
        t[f"r2_{r}"] = t.groupby("district")[f"r1_{r}"].transform(lambda v: v.rolling(2, min_periods=1).sum())
        t[f"r5_{r}"] = t.groupby("district")[f"r1_{r}"].transform(lambda v: v.rolling(5, min_periods=1).sum())
    R = [("Ahmed 2015 r1>=96 or r2>=185", lambda x, r: (x[f"r1_{r}"] >= 96) | (x[f"r2_{r}"] >= 185), "r1"),
         ("GSB r1>=200", lambda x, r: x[f"r1_{r}"] >= 200, "r1"), ("GSB r3>=350", lambda x, r: x[f"r3_{r}"] >= 350, "r3"),
         ("Emberson 2021 ARI7>=34", lambda x, r: x[f"ari7_{r}"] >= 34, "ari7"), ("Emberson 2021 ARI7>=80", lambda x, r: x[f"ari7_{r}"] >= 80, "ari7"),
         ("Khan 2012 r1>40", lambda x, r: x[f"r1_{r}"] > 40, "r1"), ("Roy 2022 r1>=57.4", lambda x, r: x[f"r1_{r}"] >= 57.4, "r1"),
         ("Roy 2022 r3>=130", lambda x, r: x[f"r3_{r}"] >= 130, "r3"), ("Roy 2022 r5>=210", lambda x, r: x[f"r5_{r}"] >= 210, "r5"),
         ("Roy 2022 any of three", lambda x, r: (x[f"r1_{r}"] >= 57.4) | (x[f"r3_{r}"] >= 130) | (x[f"r5_{r}"] >= 210), "r3")]
    rows = []
    for period, sub in (("all 2001-2026", t), ("held-out 2024-26", t[t.date.dt.year >= 2024]), ("Cox's Bazar, held-out 2024-26", t[(t.date.dt.year >= 2024) & (t.district == "Cox's Bazar")])):
        y = sub.trigger.to_numpy().astype(bool)
        dy = sub.groupby("district").date.apply(lambda v: v.dt.year.nunique()).sum()
        for rain in ("qm", "raw"):
            for name, f, var in R:
                if period.startswith("Cox") and not name.startswith("Roy"):
                    continue
                a = f(sub, rain).to_numpy()
                rows.append({"period": period, "rain": rain, "rule": name, "n_trig": int(y.sum()), "hit_rate": a[y].mean(),
                             "false_alarm_days_per_district_yr": a[~y].sum() / dy, "precision": a[y].sum() / max(a.sum(), 1),
                             "auc_variable": roc_auc_score(y, sub[f"{var}_{rain}"].fillna(0))})
    return pd.DataFrame(rows)


def run(draws):
    r = Run("S19", "daily_hazard")
    rng = np.random.default_rng(0)
    t0 = district_days()
    t = t0.dropna(subset=["ari7_qm", "r30_qm"]).reset_index(drop=True)
    t["A"] = np.log1p(t.ari7_qm.clip(lower=0))
    t["year"] = t.date.dt.year
    d = D.load("r1")
    d = d[d.hill][["node", "district", "area_ha"]].copy()
    d["L"] = d.node.map(oof_stack().hybrid).clip(-15, 10)
    share = float(d.L.notna().mean())
    d = d.dropna(subset=["L"]).reset_index(drop=True)
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    inv = inv[inv.source.isin(["rabby_li_2020", "nasa_glc"]) & (inv.date_precision == "day") & ~inv.other_trigger & inv.date.notna()].copy()
    inv["date"] = pd.to_datetime(inv.date).dt.normalize()
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as s:
        inv["node"] = [v[0] for v in s.sample(zip(inv.geometry.x, inv.geometry.y))]
    pos = inv[["node", "date"]].merge(d[["node", "district", "L"]], on="node").merge(t[["district", "date", "A", "year"]], on=["district", "date"])
    pos = pos[["node", "district", "date", "year", "A", "L"]].assign(y=1)
    assert pos.year.max() <= 2017, "node-day positives must end with the inventory"
    w = d.area_ha.to_numpy() / d.area_ha.sum()
    ctrl = d.iloc[rng.choice(len(d), 100 * len(pos), p=w)][["node", "district", "L"]].reset_index(drop=True)
    days = {k: g.index.to_numpy() for k, g in t.groupby("district")}
    ctrl = pd.concat([ctrl, t.loc[[rng.choice(days[x]) for x in ctrl.district], ["date", "year", "A"]].reset_index(drop=True)], axis=1).assign(y=0)
    nd = pd.concat([pos, ctrl], ignore_index=True)
    print(f"node-day positives {len(pos)} of {len(inv)} day-dated points; OOF hybrid on {share:.1%} of hill nodes", flush=True)
    bins = {}
    for k, g in d.groupby("district"):
        q = np.quantile(g.L, np.linspace(0, 1, 201))
        b = np.clip(np.searchsorted(q, g.L, side="right") - 1, 0, 199)
        cw = np.bincount(b, g.area_ha, 200)
        lm = np.bincount(b, g.L * g.area_ha, 200) / np.maximum(cw, 1e-9)
        bins[k] = (lm[cw > 0], cw[cw > 0] / cw.sum())
    s = t[["district", "date", "trigger", "year"]].copy()
    s["ari7"] = t.ari7_qm
    years = sorted(t.year[t.trigger].unique())
    coefs = []
    for form, cols in FORMS.items():
        v = np.full(len(t), np.nan)
        for yr in years:
            b0, b = fit(nd[nd.year != yr], cols)
            m = (t.year == yr).to_numpy()
            v[m] = district_score(t[m], b0, b, bins)
        s[f"{form}_loyo"] = v
        b0, b = fit(nd[nd.year <= 2017], cols)
        s[f"{form}_frozen"] = district_score(t, b0, b, bins)
        coefs.append({"form": form, "b0": b0, **b, "positives": len(pos)})
    coefs = pd.DataFrame(coefs)
    # learned district-day models with and without soil moisture
    t = t.merge(soil_moisture(), on=["district", "date"], how="left")
    t["doy_s"], t["doy_c"] = np.sin(2 * np.pi * t.date.dt.dayofyear / 365.25), np.cos(2 * np.pi * t.date.dt.dayofyear / 365.25)
    dm = pd.get_dummies(t.district, prefix="d", dtype=float)
    t = pd.concat([t, dm], axis=1)
    for v in RAIN:
        t[v] = np.log1p(t[f"{v}_qm"].clip(lower=0))
    base = RAIN + list(dm.columns) + ["doy_s", "doy_c"]
    for tag, cols in (("r", base), ("rs", base + ["sm1_lag1", "sm2_lag1"])):
        for name in ("LR", "XGB"):
            s[f"{name}_{tag}_loyo"], s[f"{name}_{tag}_hold"] = learned(t, name, cols)
            print(f"{name}_{tag} done", flush=True)
    # ari7 alone as a one-slope logistic, for calibration
    x = t[["A"]]
    y = t.trigger.astype(int)
    s["ari7_l"] = np.nan
    for yr in sorted(t.year[(t.year <= 2023) & t.trigger].unique()):
        m = t.year == yr
        s.loc[m, "ari7_l"] = LogisticRegression(C=1e4, max_iter=2000).fit(x[~m & (t.year <= 2023)], y[~m & (t.year <= 2023)]).predict_proba(x[m])[:, 1]
    s["ari7_h"] = LogisticRegression(C=1e4, max_iter=2000).fit(x[t.year <= 2023], y[t.year <= 2023]).predict_proba(x)[:, 1]
    s = s.merge(pd.read_parquet(LHASA), on=["district", "date"], how="left")
    s["comb"] = s.comb_loyo
    s.to_parquet(r.dir / "daily_scores.parquet", index=False)
    # scores and paired tests
    def view(period):
        """Period table with one column per model: LOYO scores, or on the held-out years frozen / <= 2023 fits."""
        hold = period == "held-out 2024-26"
        k = (s.year >= 2024) if hold else (s.date >= "2015-04-10") if period == "LOYO 2015-2026" else s.year.isin(years)
        v = s[k].copy()
        sx = "_frozen" if hold else "_loyo"
        for f in FORMS:
            v[f] = v[f + sx]
        for mdl in ("LR_r", "XGB_r", "LR_rs", "XGB_rs"):
            v[mdl] = v[mdl + ("_hold" if hold else "_loyo")]
        v["dy"] = v.district + "_" + v.year.astype(str)
        return v
    sc, bt = [], []
    for period in ("LOYO all years", "LOYO 2015-2026", "held-out 2024-26"):
        v = view(period)
        for m in list(FORMS) + ["ari7", "LR_r", "XGB_r", "LR_rs", "XGB_rs", "lhasa_max", "lhasa_mean"]:
            q = v[v[m].notna()]
            if len(q) and q.trigger.sum():
                yy = q.trigger.astype(int).to_numpy()
                sc.append({"period": period, "model": m, "n_days": len(q), "n_trig": int(yy.sum()), "auc": roc_auc_score(yy, q[m]),
                           "ap": average_precision_score(yy, q[m]), **ops(yy, q[m].to_numpy(), q)})
        if period == "LOYO all years":
            continue
        one = []
        for a, b in PAIRS:
            q = v.dropna(subset=[a, b])
            yy = q.trigger.astype(int).to_numpy()
            dl = boot(q, a, b, draws)
            one.append({"period": period, "a": a, "b": b, "n_trig": int(yy.sum()), "n_district_years": q.dy.nunique(), "auc_a": roc_auc_score(yy, q[a]),
                        "auc_b": roc_auc_score(yy, q[b]), "diff": roc_auc_score(yy, q[a]) - roc_auc_score(yy, q[b]), "ci_lo": np.quantile(dl, .025),
                        "ci_hi": np.quantile(dl, .975), "p_boot": C.boot_p(dl)})
            print(one[-1], flush=True)
        one = pd.DataFrame(one)
        one["p_holm"] = C.holm(one.p_boot.to_numpy())
        bt.append(one)
    sc, bt = pd.DataFrame(sc), pd.concat(bt, ignore_index=True)
    cal, rel = calibration(s)
    lr, ls, lt = lead_times(s)
    pb = published(t0.dropna(subset=["ari7_qm", "r30_qm"]).copy())
    for n, x in (("daily_scores", sc), ("daily_bootstrap", bt), ("daily_coefs", coefs), ("daily_calibration", cal), ("daily_reliability", rel),
                 ("daily_lead_times", lr), ("daily_lead_summary", ls), ("daily_alert_thresholds", lt), ("daily_published_thresholds", pb)):
        x.to_csv(T / f"{n}.csv", index=False)
        x.to_csv(r.dir / f"{n}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print(coefs.round(3).to_string(index=False))
    print(sc.round(3).to_string(index=False))
    print(bt.drop(columns=["n_district_years"]).round(3).to_string(index=False))
    print(cal.round(4).to_string(index=False))
    print(ls[ls.year == "2018-2026"].to_string(index=False))
    print(lt.groupby("model").false_alarm_days_per_year_2018_26.mean().round(2).to_string())
    print(pb[(pb.rain == "qm") & (pb.period == "held-out 2024-26")].round(3).to_string(index=False))
    h = sc[sc.period == "held-out 2024-26"].set_index("model").auc
    r.finish({"held_out_auc": h.round(4).to_dict()}, "daily held-out 2024-26 AUC " + ", ".join(f"{k} {v:.3f}" for k, v in h.items()), "D01 D03 D04 D05")


def storms():
    r = Run("S19", "storm_hindcast")
    d = D.load("r1")
    d = d[d.hill][["node", "x", "y", "area_ha"]].copy()
    d["L"] = d.node.map(oof_stack().hybrid).clip(-15, 10)
    d = d.dropna(subset=["L"]).reset_index(drop=True)
    u = gpd.read_file(E / "processed/domains.gpkg", layer="upazilas").to_crs(32646)
    pts = gpd.GeoDataFrame(d[["node"]], geometry=gpd.points_from_xy(d.x, d.y), crs=32646)
    d["upazila"] = gpd.sjoin(pts, u[["upazila", "geometry"]], how="left").drop_duplicates("node").upazila.values
    d = d.dropna(subset=["upazila"]).reset_index(drop=True)
    lon, lat = Transformer.from_crs(32646, 4326, always_xy=True).transform(d.x.to_numpy(), d.y.to_numpy())
    cf = pd.read_csv(T / "daily_coefs.csv").set_index("form").loc["comb"]
    e = pd.read_csv(E / "processed/news_events_merged.csv", parse_dates=["event_date"])
    e = e[(e.rain_trigger == True) & (e.confidence != "low") & ~e.date_basis.str.contains("publication", na=False)]  # noqa: E712
    qm = xr.open_dataset(E / "interim/rain/imerg_daily_qm.nc").precip_qm
    kern = 1 / (np.arange(7) + 1) ** 2
    kern = kern / kern.sum()
    ilat, ilon = xr.DataArray(lat, dims="n"), xr.DataArray(lon, dims="n")
    rs = np.random.default_rng(0)
    rows, ups = [], []
    for storm, (a, b) in STORMS.items():
        days = pd.date_range(a, b)
        win = qm.sel(time=slice(days[0] - pd.Timedelta(days=6), days[-1])).sel(lat=ilat, lon=ilon, method="nearest").values
        ari = np.stack([np.tensordot(kern, win[i:i + 7][::-1], axes=(0, 0)) for i in range(len(days))])
        A = np.log1p(np.clip(ari, 0, None))
        L = d.L.to_numpy()
        comb = 1 / (1 + np.exp(-(cf.b0 + cf.A * A + cf.L * L[None] + cf.AL * A * L[None])))
        lh = xr.open_dataset(E / f"interim/lhasa/lhasa_own_{days[0].year}.nc").p_landslide
        lhv = lh.sel(time=days).sel(lat=ilat, lon=ilon, method="nearest").values
        F = {"combined": comb.max(0), "rain (pixel ari7)": A.max(0), "static (hybrid)": L, "LHASA (own run)": np.nan_to_num(lhv, nan=0).max(0)}
        ev = e[(e.event_date >= days[0]) & (e.event_date <= days[-1])]
        pos = sorted(set(ev.upazila) & set(d.upazila))
        for name, f in F.items():
            o = np.argsort(-f)
            ca = np.cumsum(d.area_ha.to_numpy()[o]) / d.area_ha.sum()
            top = np.zeros(len(d), bool)
            top[o[: np.searchsorted(ca, 0.10) + 1]] = True
            x = d.assign(top=top, s=f, w=d.area_ha)
            up = x.groupby("upazila").apply(lambda q: pd.Series({"hot": (q.w * q.top).sum() / q.w.sum(), "mean": np.average(q.s, weights=q.w), "area": q.w.sum()}), include_groups=False)
            up["pos"] = up.index.isin(pos).astype(int)
            up = up.sort_values(["hot", "mean"], ascending=False)
            up["rank"] = np.arange(1, len(up) + 1)
            sel = (np.cumsum(up.area) / up.area.sum()) <= 0.25
            sc = up.hot + 1e-6 * up["mean"].rank()
            auc = roc_auc_score(up.pos, sc)
            perm = [roc_auc_score(np.isin(np.arange(len(up)), rs.choice(len(up), up.pos.sum(), replace=False)).astype(int), sc) for _ in range(10_000)]
            rows.append({"storm": storm, "model": name, "n_upazilas": len(up), "n_pos": int(up.pos.sum()), "upazila_auc": auc, "perm_p": float((np.array(perm) >= auc).mean()),
                         "pos_in_top25pct_area": int(up.pos[sel].sum()), "upazilas_in_top25pct_area": int(sel.sum()), "median_rank_pos": float(up["rank"][up.pos == 1].median()),
                         "pos_ranks": ";".join(f"{i}:{k}" for i, k in up["rank"][up.pos == 1].items())})
            ups.append(up.assign(storm=storm, model=name).reset_index())
        print(storm, "positives:", pos, "not on hill nodes:", sorted(set(ev.upazila) - set(d.upazila)), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(T / "daily_storms.csv", index=False)
    res.to_csv(r.dir / "daily_storms.csv", index=False)
    pd.concat(ups).to_csv(r.dir / "daily_storm_upazilas.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.drop(columns="pos_ranks").round(3).to_string(index=False))
    r.finish({}, "storm hindcast upazila AUC " + "; ".join(f"{x.storm} {x.model} {x.upazila_auc:.2f} (p {x.perm_p:.2f}, {x.n_pos} pos)" for x in res.itertuples()), "D02")


def nasa():
    r = Run("S19", "nasa_native")
    W, S, EE, N = 91.6, 20.6, 92.75, 23.8
    f = sorted(x for x in glob.glob(str(E / "raw/nasa_susceptibility/*.tif")) if "/._" not in x)[0]
    with rasterio.open(f) as s:
        win = from_bounds(W, S, EE, N, s.transform).round_offsets().round_lengths()
        m = s.read(1, window=win).astype(float)
        Tr = s.window_transform(win)
        info = {"crs": str(s.crs), "res_deg": s.res[0], "nodata": s.nodata}
    m[m == 127] = np.nan
    v, c = np.unique(m[~np.isnan(m)], return_counts=True)
    info["classes"] = dict(zip(v.astype(int).tolist(), c.tolist()))
    Hh, Wd = m.shape
    d = D.load("r1")
    n = int(d.node.max()) + 1
    hill = np.zeros(n, bool)
    hill[d.node[d.hill]] = True
    st = oof_stack()
    MODELS = {"hybrid": "hybrid", "XGB full": "expert_X", "physics GNN": "expert_G", "calibrated FoS": "expert_F"}
    lut = {k: np.full(n, -np.inf, np.float32) for k in MODELS}
    for k, cn in MODELS.items():
        lut[k][st.index.to_numpy()] = st[cn].to_numpy()
    size = Hh * Wd
    cnt, hc, sl = np.zeros(size), np.zeros(size), np.zeros(size)
    mx = {k: np.full(size, -np.inf) for k in MODELS}
    tf = Transformer.from_crs(32646, 4326, always_xy=True)
    with rasterio.open(E / "interim/graph/nodes_r1.tif") as a, rasterio.open(E / "interim/terrain/slope.tif") as b:
        at = a.transform
        for y0 in range(0, a.height, 500):
            w = rasterio.windows.Window(0, y0, a.width, min(500, a.height - y0))
            nd, sp = a.read(1, window=w), b.read(1, window=w)
            rr, cc = np.nonzero(nd >= 0)
            if not len(rr):
                continue
            lo, la = tf.transform(at.c + (cc + .5) * at.a, at.f + (rr + y0 + .5) * at.e)
            ci, ri = np.floor((lo - Tr.c) / Tr.a).astype(int), np.floor((la - Tr.f) / Tr.e).astype(int)
            ok = (ci >= 0) & (ci < Wd) & (ri >= 0) & (ri < Hh)
            cell, no, sv = (ri * Wd + ci)[ok], nd[rr, cc][ok], sp[rr, cc][ok].astype(float)
            fin = np.isfinite(sv)
            np.add.at(cnt, cell, 1)
            np.add.at(hc, cell, hill[no])
            np.add.at(sl, cell[fin], sv[fin])
            for k in MODELS:
                np.maximum.at(mx[k], cell, lut[k][no])
    idx = np.flatnonzero(cnt > 0)
    c = pd.DataFrame({"n": cnt[idx], "hill": hc[idx] / cnt[idx], "slope": sl[idx] / cnt[idx], "nasa": m.ravel()[idx], **{k: mx[k][idx] for k in MODELS}}, index=idx)
    shift = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            sh = np.roll(np.roll(m, dr, 0), dc, 1).ravel()[idx]
            k = ~np.isnan(sh) & (c.n.to_numpy() > 500)
            shift.append({"drow": dr, "dcol": dc, "spearman_slope": spearmanr(sh[k], c.slope[k])[0]})
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    inv = inv[inv.source == "rabby_li_2020"].to_crs(4326)
    pi = (np.floor((inv.geometry.y.values - Tr.f) / Tr.e) * Wd + np.floor((inv.geometry.x.values - Tr.c) / Tr.a)).astype(int)
    c["positive"] = c.index.isin(pi).astype(int)
    h = c[(c.hill >= 0.5) & c.nasa.notna()]

    def cap10(y, s):
        o = np.argsort(-s + 1e-9 * np.random.default_rng(0).random(len(s)))
        return y[o][: int(np.ceil(.1 * len(o)))].sum() / max(y.sum(), 1)
    rows = [{"model": "NASA class", "n_cells": len(h), "n_pos_cells": int(h.positive.sum()), "auc": roc_auc_score(h.positive, h.nasa), "cap10": cap10(h.positive.to_numpy(), h.nasa.to_numpy())},
            {"model": "slope mean", "n_cells": len(h), "n_pos_cells": int(h.positive.sum()), "auc": roc_auc_score(h.positive, h.slope), "cap10": cap10(h.positive.to_numpy(), h.slope.to_numpy())}]
    for k in MODELS:  # cells with an out-of-fold node
        q = h[np.isfinite(h[k])]
        rows.append({"model": f"{k} (max over cell)", "n_cells": len(q), "n_pos_cells": int(q.positive.sum()), "auc": roc_auc_score(q.positive, q[k]), "cap10": cap10(q.positive.to_numpy(), q[k].to_numpy())})
    res, shift = pd.DataFrame(rows), pd.DataFrame(shift).assign(**{k: str(x) for k, x in info.items()})
    res.to_csv(T / "daily_nasa_native.csv", index=False)
    shift.to_csv(T / "daily_nasa_check.csv", index=False)
    print(info)
    print(shift[["drow", "dcol", "spearman_slope"]].round(3).to_string(index=False))
    print(res.round(3).to_string(index=False))
    r.finish({}, "NASA map at native 1 km: " + ", ".join(f"{x.model} AUC {x.auc:.3f} cap10 {x.cap10:.2f}" for x in res.itertuples()), "D06")


def close():
    r = Run("S19", "daily_close")
    bt = pd.read_csv(T / "daily_bootstrap.csv")
    sc = pd.read_csv(T / "daily_scores.csv")
    st = pd.read_csv(T / "daily_storms.csv")
    na = pd.read_csv(T / "daily_nasa_native.csv")
    ls = pd.read_csv(T / "daily_lead_summary.csv")
    h = bt[bt.period == "held-out 2024-26"].set_index(["a", "b"])
    x = h.loc[("comb", "lhasa_max")]
    sig = bool((x.ci_lo > 0) & (x.p_holm < .05))
    ev = (f"held-out 2024-26, {int(x.n_trig)} trigger days: daily model (ari7 x hybrid) {x.auc_a:.3f}, LHASA v2 {x.auc_b:.3f}, difference {x['diff']:+.3f} [{x.ci_lo:+.3f},{x.ci_hi:+.3f}] p_holm {x.p_holm:.3f}; "
          f"ari7 alone {h.loc[('ari7', 'lhasa_max'), 'auc_a']:.3f}; daily model - ari7 {h.loc[('comb', 'ari7'), 'diff']:+.3f}. Gaemi (Taiwan) deferred, so only the held-out half of the test applies")
    today = date.today().isoformat()
    f = ROOT / "results/decision_rules.csv"
    dr = pd.read_csv(f)
    name = "Daily model beats LHASA on held-out years and on Gaemi"
    dr = pd.concat([dr[dr.test != name], pd.DataFrame([{"test": name, "result": "Supported" if sig else "Not supported",
                    "branch_taken": "Exceeds LHASA" if sig else "Matches or exceeds LHASA", "evidence": ev, "run_id": r.id, "date": today}])], ignore_index=True)
    dr.to_csv(f, index=False)
    log = []
    for q in sc.itertuples():
        log.append({"quantity": f"daily_auc_{q.model}_{q.period.replace(' ', '_')}", "value": q.auc, "ci_low": np.nan, "ci_high": np.nan, "source_file": "results/tables/daily_scores.csv", "task_id": "D01"})
    for q in bt.itertuples():
        log.append({"quantity": f"daily_diff_{q.a}_{q.b}_{q.period.replace(' ', '_')}", "value": q.diff, "ci_low": q.ci_lo, "ci_high": q.ci_hi, "source_file": "results/tables/daily_bootstrap.csv", "task_id": "D03"})
    for q in st.itertuples():
        log.append({"quantity": f"storm_auc_{q.storm.replace(' ', '_')}_{q.model.split()[0]}", "value": q.upazila_auc, "ci_low": np.nan, "ci_high": np.nan, "source_file": "results/tables/daily_storms.csv", "task_id": "D02"})
    for q in na.itertuples():
        log.append({"quantity": f"nasa_1km_auc_{q.model.split(' (')[0].replace(' ', '_')}", "value": q.auc, "ci_low": np.nan, "ci_high": np.nan, "source_file": "results/tables/daily_nasa_native.csv", "task_id": "D06"})
    for q in ls[ls.year == "2018-2026"].itertuples():
        log.append({"quantity": f"lead_ahead_or_same_share_{q.model}", "value": (q.ahead + q.same_day) / q.events, "ci_low": np.nan, "ci_high": np.nan, "source_file": "results/tables/daily_lead_summary.csv", "task_id": "D01"})
    fl = ROOT / "results/results_log.csv"
    old = pd.read_csv(fl)
    nl = pd.DataFrame(log).assign(run_id=r.id, date=today)
    pd.concat([old[~old.quantity.isin(nl.quantity)], nl], ignore_index=True)[old.columns].to_csv(fl, index=False)
    r.finish({"rule": "Supported" if sig else "Not supported"}, f"daily rule: {ev}", "D03")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "storms", "nasa", "close"])
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    {"run": lambda: run(a.draws), "storms": storms, "nasa": nasa, "close": close}[a.what]()
