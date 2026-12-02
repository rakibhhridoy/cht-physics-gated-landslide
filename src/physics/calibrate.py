"""S09: infinite-slope physics with published priors and the Bayesian strength calibration (framework "Slope physics
and strength calibration"), on the slope-unit graph.

Prior physics (pi_pub). Node inputs (90th-percentile slope, median D-inf specific catchment area, formation shares,
Hansen tree cover, SoilGrids texture, Pelletier thickness) come from the earlier project's physics table for the same
node raster (checked: identical node ids and cell counts). 500 Monte Carlo draws per node: a formation drawn from the
node's shares, c', phi', gamma uniform in its strength-table range, z ~ U(0.5, 1.5) x Pelletier thickness clipped to
0.5-5 m, Ks log-uniform between the SoilKsatDB 5th and 95th percentiles of the texture class, root cohesion U(1, 5)
kPa where tree cover > 50 % else U(0, 2). Design recharge R = district 99th-percentile 3-day gauge rainfall / 3 days
(BMD gauges after the S05 QC). Outputs fos_design, pf_design, fos_dry, fos_sat and pi_pub = P(FS < 1) saturated.

Calibration (NumPyro NUTS, 2 chains). Per formation k: c'_k ~ TruncNormal(mid, half-range, >= 0), phi'_k ~
TruncNormal(mid, half-range, 5-45 deg), depth multiplier lambda_k ~ LogNormal(0, 0.35); sigma ~ HalfNormal(1).
Node values are formation-share weighted; z = zP x lambda; Ks = texture-class median; gamma = range midpoint.
Two likelihoods, both fitted (README; choice at G3):
  literal        P(landslide_i) = Phi((1 - FS_i) / sigma)
  completeness   P(landslide_i) = q Phi((1 - FS_i) / sigma), q ~ Beta(1, 1)
Data: all hill nodes of the training folds (slope_p90 >= 5 deg, < 50 % water), label = holds a cleaned initiation
point. Not the matched negatives: those are selected with the prior FoS, so fitting to them would be circular.
Splits: catchment folds 0-4 (fit without the fold, score it), withheld districts 0-4, and 'all' (maps only).
'inner' (S14): for every outer unit o and inner unit v of the same scheme, fit without both ('cv0i1', 'lodo3i0') and
score v, so the hybrid's FoS expert and gate feature pi_cal are out-of-fold for every training node; tables go to
calibration_inner*.csv and the S09 tables and physics.parquet are left as they are.
'blk' and 'blkinner' (S15 comparability, R12): the same for the 10 folds of 5 km blocks ('blk3', 'blk3i7'), tables
calibration_blk*.csv.
R-hat and ESS for every parameter; refit with twice the draws while max R-hat > 1.01 (up to two refits).
Outputs per likelihood and split: node pi_cal, fs_cal, p_like, stability class; posterior table; draws.
Writes results/tables/calibration.csv, results/tables/calibration_posteriors.csv and results/tables/r11_stable_saturated.csv.

  python -m src.physics.calibrate [--key r1] [--likelihood literal completeness] [--splits cv lodo all inner blk blkinner] [--smoke]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.clean.common import E, ROOT
from src.common.runs import Run

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

numpyro.set_host_device_count(2)
GW, N_DRAW, SEED = 9.81, 500, 42
ST = pd.read_csv(E / "processed/strength_table.csv").set_index("class").reindex(range(1, 11))
KB = pd.read_csv(E / "processed/ksat_bounds_by_texture.csv").set_index("texture")
STATIONS = {"Rangamati": ["Rangamati"], "Khagrachhari": ["Rangamati"], "Chattogram": ["Chittagong"],
            "Cox's Bazar": ["Coxsbazar"], "Bandarban": ["Rangamati", "Chittagong"]}
TABLES = ROOT / "results/tables"


def design_recharge():
    flags = pd.read_csv(TABLES / "gauge_qc_flags.csv")
    p99 = {}
    for s in {x for v in STATIONS.values() for x in v}:
        d = pd.read_csv(E / f"raw/bmd_mendeley/{s}.csv")
        d.index = pd.to_datetime(d[["Year", "Month", "Day"]])
        r = d.Rainfall["2001":"2023"].drop(index=pd.to_datetime(flags.loc[flags.station == s, "date"]), errors="ignore")
        p99[s] = float(r.rolling(3).sum().quantile(0.99))
    return {k: float(np.mean([p99[s] for s in v])) for k, v in STATIONS.items()}, p99


def node_table(key):
    g = ROOT / f"data/processed/graph_{key}"
    inp = pd.read_parquet(E / f"processed/graph_{key}/physics.parquet",
                          columns=["node", "slope_p90", "sca_med", "tree_mean", "clay_mean", "sand_mean", "zP_med",
                                   "texture"] + [f"geo_{i}" for i in range(12)])
    nodes = pd.read_parquet(g / "nodes.parquet", columns=["node", "district", "cells"])
    assert (inp.node.values == nodes.node.values).all()
    feat = pd.read_parquet(g / "features.parquet", columns=["node", "worldcover_80_frac", "dist_roads_mean",
                                                            "hillcut_nf_mean", "hillcut_nf_p90"])
    lab = pd.read_parquet(g / "labels.parquet", columns=["node", "positive"])
    folds = pd.read_parquet(g / "folds.parquet", columns=["node", "fold_catchment", "fold_district", "fold_block"])
    d = nodes.merge(inp, on="node").merge(feat, on="node").merge(lab, on="node").merge(folds, on="node")
    d["hill"] = (d.slope_p90 >= 5) & (d.worldcover_80_frac < 0.5)
    return d


def prior_physics(d, R_m_day, rng):
    """Monte Carlo FoS with published priors (earlier project 12_physics.py, v3 path)."""
    geo = [f"geo_{i}" for i in range(1, 11)]
    classes = np.arange(1, 11)
    out = []
    for i in range(0, len(d), 20000):
        c_ = d.iloc[i:i + 20000]
        n = len(c_)
        w = c_[geo].to_numpy()
        land = w.sum(1)
        w = np.where(land[:, None] > 0, w / np.maximum(land[:, None], 1e-9), 0.1)
        cum = w.cumsum(1)
        beta = np.radians(np.clip(c_.slope_p90.to_numpy(), 0.5, 60))[:, None]
        ab = np.clip(c_.sca_med.to_numpy(), 30, None)[:, None]
        R = R_m_day[i:i + 20000][:, None]
        forest = (c_.tree_mean.to_numpy() > 50)[:, None]
        cls = classes[(rng.random((n, N_DRAW))[..., None] > cum[:, None, :]).sum(-1).clip(max=9)]
        t = ST.loc[cls.ravel()]

        def draw(lo, hi):
            a, b = t[lo].to_numpy().reshape(cls.shape), t[hi].to_numpy().reshape(cls.shape)
            return a + rng.random(cls.shape) * (b - a)

        c = draw("c_min_kPa", "c_max_kPa") + np.where(forest, rng.uniform(1, 5, cls.shape), rng.uniform(0, 2, cls.shape))
        phi = np.radians(draw("phi_min_deg", "phi_max_deg"))
        gam = draw("gamma_min_kNm3", "gamma_max_kNm3")
        zp = np.clip(c_.zP_med.fillna(2).to_numpy(), 1, 5)[:, None]
        z = np.clip(zp * rng.uniform(0.5, 1.5, cls.shape), 0.5, 5)
        k05 = KB.loc[c_.texture.fillna("clay"), "k05"].to_numpy()[:, None]
        k95 = KB.loc[c_.texture.fillna("clay"), "k95"].to_numpy()[:, None]
        ks = np.exp(np.log(k05) + rng.random(cls.shape) * (np.log(k95) - np.log(k05))) * 86400
        T = ks * z * np.cos(beta)
        sb, cb, tp = np.sin(beta), np.cos(beta), np.tan(phi)
        fos = lambda m: (c + (gam - m * GW) * z * cb ** 2 * tp) / (gam * z * sb * cb)
        m_d = np.minimum(1, R * ab / (T * sb))
        fd = fos(m_d)
        out.append(pd.DataFrame({"node": c_.node.to_numpy(), "fos_dry": np.median(fos(0), 1),
                                 "fos_sat": np.median(fos(1), 1), "fos_design": np.median(fd, 1),
                                 "fos_min": np.quantile(fd, 0.05, 1), "pf_design": (fd < 1).mean(1),
                                 "pi_pub": (fos(1) < 1).mean(1)}))
    return pd.concat(out, ignore_index=True)


class Calib:
    def __init__(self, d, R_m_day):
        geo = [f"geo_{i}" for i in range(1, 11)]
        W = d[geo].to_numpy()
        W = np.where(W.sum(1, keepdims=True) > 0, W / np.maximum(W.sum(1, keepdims=True), 1e-9), 0.1)
        self.c_mid = ((ST.c_min_kPa + ST.c_max_kPa) / 2).to_numpy()
        self.c_half = ((ST.c_max_kPa - ST.c_min_kPa) / 2).to_numpy()
        self.p_mid = ((ST.phi_min_deg + ST.phi_max_deg) / 2).to_numpy()
        self.p_half = ((ST.phi_max_deg - ST.phi_min_deg) / 2).to_numpy()
        arr = dict(W=W, gam=W @ ((ST.gamma_min_kNm3 + ST.gamma_max_kNm3) / 2).to_numpy(),
                   ks=KB.loc[d.texture.fillna("clay"), "k50"].to_numpy() * 86400, R=R_m_day,
                   beta=np.radians(np.clip(d.slope_p90.to_numpy(), 0.5, 60)), ab=np.clip(d.sca_med.to_numpy(), 30, None),
                   zP=np.clip(d.zP_med.fillna(2).to_numpy(), 1, 5), cr=np.where(d.tree_mean.to_numpy() > 50, 3.0, 1.0))
        self.J = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in arr.items()}

    def fs(self, c_k, phi_k, lam_k, idx, m=None):
        J = self.J
        w = J["W"][idx]
        c = w @ c_k + J["cr"][idx]
        tphi = w @ jnp.tan(jnp.radians(phi_k))
        z = J["zP"][idx] * (w @ lam_k)
        b = J["beta"][idx]
        if m is None:
            m = jnp.minimum(1.0, J["R"][idx] * J["ab"][idx] / (J["ks"][idx] * z * jnp.cos(b) * jnp.sin(b)))
        return (c + (J["gam"][idx] - m * GW) * z * jnp.cos(b) ** 2 * tphi) / (J["gam"][idx] * z * jnp.sin(b) * jnp.cos(b))

    def model(self, idx, y=None, use_q=True):
        c_k = numpyro.sample("c", dist.TruncatedNormal(jnp.asarray(self.c_mid), jnp.asarray(self.c_half), low=0.0))
        phi_k = numpyro.sample("phi", dist.TruncatedNormal(jnp.asarray(self.p_mid), jnp.asarray(self.p_half), low=5.0, high=45.0))
        lam_k = numpyro.sample("lam", dist.LogNormal(jnp.zeros(10), 0.35))
        sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
        q = numpyro.sample("q", dist.Beta(1.0, 1.0)) if use_q else 1.0
        p = jnp.clip(q * dist.Normal(0, 1).cdf((1 - self.fs(c_k, phi_k, lam_k, idx)) / sigma), 1e-7, 1 - 1e-7)
        numpyro.sample("y", dist.Bernoulli(probs=p), obs=y)

    def fit(self, idx, y, use_q, samples, seed):
        mc = MCMC(NUTS(lambda i, yy: self.model(i, yy, use_q), target_accept_prob=0.9), num_warmup=samples,
                  num_samples=samples, num_chains=2, progress_bar=False)
        mc.run(jax.random.PRNGKey(seed), jnp.asarray(idx), jnp.asarray(y, dtype=jnp.float32))
        summ = numpyro.diagnostics.summary(mc.get_samples(group_by_chain=True))
        rhat = max(float(np.nanmax(v["r_hat"])) for v in summ.values())
        ess = min(float(np.nanmin(v["n_eff"])) for v in summ.values())
        return mc.get_samples(), int(mc.get_extra_fields()["diverging"].sum()), rhat, ess, summ


def main(key, likelihoods, splits, smoke):
    run = Run("S09", f"calibrate_{key}", seed=SEED, smoke=smoke)
    out_dir = ROOT / f"data/processed/graph_{key}/calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    d = node_table(key)
    rd, p99 = design_recharge()
    R = d.district.map(rd).to_numpy() / 3 / 1000
    prior = prior_physics(d.head(5000) if smoke else d, R[:5000] if smoke else R, np.random.default_rng(SEED))
    inner = "inner" in splits
    blk = any(s.startswith("blk") for s in splits)
    suf = "_inner" if inner else "_blk" if blk else ""
    if (inner or blk) and not smoke:  # S14 inner and S15 block splits reuse the S09 prior physics
        prior = pd.read_parquet(ROOT / f"data/processed/graph_{key}/physics.parquet")
    elif not smoke:
        prior.to_parquet(ROOT / f"data/processed/graph_{key}/physics.parquet", index=False)
        json.dump({"p99_3day_mm_station": p99, "p99_3day_mm_district": rd}, open(out_dir / "design_recharge.json", "w"), indent=1)
    d = d.merge(prior, on="node", how="left")
    cal = Calib(d, R)
    hill = d.hill.to_numpy()
    samples = 100 if smoke else 500
    rows, posts = [], []
    split_list = []
    for s in splits:  # (tag, fitting mask, scored mask)
        if s == "cv":
            split_list += [(f"cv{f}", (d.fold_catchment != f).to_numpy(), (d.fold_catchment == f).to_numpy()) for f in range(5)]
        elif s == "lodo":
            split_list += [(f"lodo{f}", (d.fold_district != f).to_numpy(), (d.fold_district == f).to_numpy()) for f in range(5)]
        elif s == "inner":
            for sch, col in (("cv", "fold_catchment"), ("lodo", "fold_district")):
                fo = d[col].to_numpy()
                split_list += [(f"{sch}{o}i{v}", (fo != o) & (fo != v), fo == v) for o in range(5) for v in range(5) if v != o]
        elif s == "blk":
            fo = d.fold_block.to_numpy()
            split_list += [(f"blk{f}", fo != f, fo == f) for f in range(10)]
        elif s == "blkinner":
            fo = d.fold_block.to_numpy()
            split_list += [(f"blk{o}i{v}", (fo != o) & (fo != v), fo == v) for o in range(10) for v in range(10) if v != o]
        else:
            split_list += [("all", np.ones(len(d), bool), np.ones(len(d), bool))]
    if smoke:
        split_list = split_list[:1]
    for lk in likelihoods:
        for tag, trm, tem in split_list:
            if (inner or blk) and not smoke and (out_dir / lk / f"nodes_{tag}.parquet").exists():
                prev = TABLES / f"calibration{suf}.csv"  # resume after an interrupted run (external drive drops)
                rows += pd.read_csv(prev).query("split == @tag and likelihood == @lk").to_dict("records") if prev.exists() else []
                pp = TABLES / f"calibration{suf}_posteriors.csv"
                posts += pd.read_csv(pp).query("split == @tag and likelihood == @lk").to_dict("records") if pp.exists() else []
                continue
            tr = trm & hill
            if smoke:
                tr = tr & (np.arange(len(d)) < 20000)
            idx = np.flatnonzero(tr)
            y = d.positive.to_numpy()[tr]
            t0 = time.time()
            n_s = samples
            for attempt in range(3):
                s, div, rhat, ess, summ = cal.fit(idx, y, lk == "completeness", n_s, SEED + attempt)
                if rhat <= 1.01 or smoke:
                    break
                print(f"  {lk} {tag}: R-hat {rhat:.3f} > 1.01, refit with {2 * n_s} draws", flush=True)
                n_s *= 2
            sel = np.linspace(0, len(s["sigma"]) - 1, 200).astype(int)
            allidx = jnp.arange(len(d))
            FS = np.stack([np.asarray(cal.fs(s["c"][j], s["phi"][j], s["lam"][j], allidx)) for j in sel])
            dry = np.stack([np.asarray(cal.fs(s["c"][j], s["phi"][j], s["lam"][j], allidx, m=0.0)) for j in sel])
            sat = np.stack([np.asarray(cal.fs(s["c"][j], s["phi"][j], s["lam"][j], allidx, m=1.0)) for j in sel])
            sig = np.asarray(s["sigma"])[sel][:, None]
            fsd, fdry, fsat = np.median(FS, 0), np.median(dry, 0), np.median(sat, 0)
            stab = np.where(fdry < 1, "unstable_dry", np.where(fsat < 1, "fails_when_wet", "stable_saturated"))
            nodes_out = pd.DataFrame({"node": d.node, "pi_cal": (FS < 1).mean(0), "fs_cal": fsd,
                                      "p_like": norm.cdf((1 - FS) / sig).mean(0), "stability": stab})
            if not smoke:
                (out_dir / lk).mkdir(exist_ok=True)
                nodes_out.to_parquet(out_dir / lk / f"nodes_{tag}.parquet", index=False)
                np.savez(out_dir / lk / f"draws_{tag}.npz", **{k: np.asarray(v) for k, v in s.items()})
            for p_ in ("c", "phi", "lam"):
                v = np.asarray(s[p_])
                for k in range(10):
                    posts.append({"likelihood": lk, "split": tag, "param": p_, "class": k + 1, "unit": ST.unit.iloc[k],
                                  "median": float(np.median(v[:, k])), "q05": float(np.quantile(v[:, k], .05)),
                                  "q95": float(np.quantile(v[:, k], .95)),
                                  "r_hat": float(summ[p_]["r_hat"][k]), "ess": float(summ[p_]["n_eff"][k])})
            te = tem & hill
            yt = d.positive.to_numpy()[te]
            r = {"likelihood": lk, "split": tag, "n_train": int(tr.sum()), "pos_train": int(y.sum()),
                 "n_test": int(te.sum()), "pos_test": int(yt.sum()), "draws": n_s, "divergences": div,
                 "max_rhat": round(rhat, 4), "min_ess": round(ess, 1), "sigma": float(np.median(s["sigma"])),
                 "q": float(np.median(s["q"])) if "q" in s else 1.0, "wall_s": round(time.time() - t0, 1)}
            if yt.sum() > 0 and yt.sum() < len(yt):
                r |= {"auc_fs_prior": roc_auc_score(yt, -d.fos_design.fillna(99).to_numpy()[te]),
                      "auc_fs_cal": roc_auc_score(yt, -fsd[te]), "auc_pi_cal": roc_auc_score(yt, nodes_out.pi_cal.to_numpy()[te])}
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            if not smoke:  # partial tables after every split, so a killed run keeps what it fitted
                pd.DataFrame(rows).to_csv(TABLES / f"calibration{suf}.csv", index=False)
                pd.DataFrame(posts).to_csv(TABLES / f"calibration{suf}_posteriors.csv", index=False)
    res = pd.DataFrame(rows)
    if smoke:
        print("smoke ok")
        return
    res.to_csv(TABLES / f"calibration{suf}.csv", index=False)
    pd.DataFrame(posts).to_csv(TABLES / f"calibration{suf}_posteriors.csv", index=False)
    if blk:
        run.finish({"splits": len(res), "max_rhat": float(res.max_rhat.max()), "divergences": int(res.divergences.sum())},
                   f"{key} S15 5 km block calibrations: {len(res)} splits, max R-hat {res.max_rhat.max():.3f}, "
                   f"{int(res.divergences.sum())} divergences, mean AUC fs_cal {res.auc_fs_cal.mean():.3f}", "R12")
        return
    if inner:
        run.finish({"splits": len(res), "max_rhat": float(res.max_rhat.max()), "divergences": int(res.divergences.sum())},
                   f"{key} S14 inner calibrations: {len(res)} splits, max R-hat {res.max_rhat.max():.3f}, "
                   f"{int(res.divergences.sum())} divergences, mean AUC fs_cal on the inner unit {res.auc_fs_cal.mean():.3f}", "R03")
        return
    # R11: landslides on slopes stable when saturated, by distance to roads and hill cutting (calibrated, all folds)
    r11 = []
    for lk in likelihoods:
        f = out_dir / lk / "nodes_all.parquet"
        if not f.exists():
            continue
        m = d[["node", "positive", "hill", "dist_roads_mean", "hillcut_nf_p90"]].merge(pd.read_parquet(f), on="node")
        m = m[m.hill]
        m["road"] = pd.cut(m.dist_roads_mean, [-1, 50, 200, 1e9], labels=["<50 m", "50-200 m", ">200 m"])
        m["cut"] = np.where(m.hillcut_nf_p90 > 2, "cut (>2 m)", "no cut")
        for (rb, cb), g in m.groupby(["road", "cut"], observed=True):
            r11.append({"likelihood": lk, "road_distance": rb, "hill_cutting": cb, "hill_nodes": len(g),
                        "landslide_nodes": int(g.positive.sum()),
                        "landslide_nodes_stable_saturated": int((g.positive.astype(bool) & (g.stability == "stable_saturated")).sum()),
                        "share_landslides_on_stable_saturated": round(float((g.stability[g.positive == 1] == "stable_saturated").mean()), 3) if g.positive.sum() else np.nan,
                        "share_nodes_stable_saturated": round(float((g.stability == "stable_saturated").mean()), 3)})
    pd.DataFrame(r11).to_csv(TABLES / "r11_stable_saturated.csv", index=False)
    cv = res[res.split.str.startswith("cv")].groupby("likelihood")[["auc_fs_prior", "auc_fs_cal", "auc_pi_cal", "max_rhat"]].agg(["mean", "max"])
    print(cv.to_string())
    m = res[res.split.str.startswith("cv")].groupby("likelihood")[["auc_fs_prior", "auc_fs_cal"]].mean()
    head = "; ".join(f"{k}: held-out AUC FoS prior {v.auc_fs_prior:.3f} vs calibrated {v.auc_fs_cal:.3f}" for k, v in m.iterrows())
    run.finish({"rows": rows}, f"{key} {head}; max R-hat {res.max_rhat.max():.3f}", "R01 R11")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="r1")
    ap.add_argument("--likelihood", nargs="+", default=["completeness", "literal"])
    ap.add_argument("--splits", nargs="+", default=["cv", "lodo", "all"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.key, a.likelihood, a.splits, a.smoke)
