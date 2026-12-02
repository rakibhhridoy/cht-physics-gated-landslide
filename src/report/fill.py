"""S21 (M01 groundwork, M07): fills manuscript/sections/*.src.md from results/results_log.csv. {{quantity|format}} is the only way
a result enters the text, so every number cites a log row; manuscript/sections/citations.csv lists them. Derived rows that the
analyses did not log are added here from their source tables, with the run ID of the table. check: no placeholder left, every
quantity logged with a run ID, and every other digit in the source on the allowed list (settings and labels, not results).

Formats: 3 (default), 2, 1 decimals; +3 signed; pct; int; p. Ranges: {{q:ci}} 95 % interval, {{q:lo}}, {{q:hi}}.

  python -m src.report.fill
"""
import glob
import re
from datetime import date

import pandas as pd

from src.common.runs import ROOT

T, SEC = ROOT / "results/tables", ROOT / "manuscript/sections"
ALLOWED = [r"Fig\. \d[a-d]?(?:[,-][a-d])?", r"Table \d", r"\b(?:2015|2017|2018|2023|2024|2026)\b", r"2024-2026", r"2015-2026", r"2015-2017", r"\b5 km\b", r"95 %", r"\b10 %", r"\b5 %", r"\b50 m\b", r"\b200 m\b", r"6 August", r"\b1 km\b", r"\b16-covariate", r"7-day",
           r"at least 8 of 10", r"[Cc]hecks? \d(?: to \d| and \d)?", r"budget of 5", r"\bcv0\b", r"stage-3", r"\(G\)|\(X\)|\(F\)", r"2,000", r"at 5 false", r"\b1 and 5 members", r"Fig\. \d\.", r"to 2017", r"to 2023", r"km²", r"0\.10", r"checks 1 to 3", r"checks 6 to 9", r"LHASA v2", r"ERA5"]


def run(p):
    return sorted(glob.glob(str(ROOT / "runs" / f"*_{p}")))[-1].split("/")[-1]


def extras():
    r = []

    def add(q, v, src, rn, task, lo=None, hi=None):
        r.append({"quantity": q, "value": float(v), "ci_low": lo, "ci_high": hi, "run_id": rn, "source_file": f"results/tables/{src}.csv", "task_id": task, "date": date.today().isoformat()})
    h = run("S15_headline")
    c = pd.read_csv(T / "comparisons.csv")
    for x in c.itertuples():
        add(f"holm_{x.metric}_{x.scheme}_{x.a}_vs_{x.b}", x.p_holm, "comparisons", h, "R05")
    g = c[(c.metric == "auc") & (c.scheme == "lodo") & (c.a == "physics_gnn")].set_index("b")["diff"]
    add("abs_diff_lodo_gnn_sage", abs(g["sage"]), "comparisons", h, "R05")
    add("abs_diff_lodo_gnn_rgcn", abs(g["rgcn"]), "comparisons", h, "R05")
    k = pd.read_csv(T / "hybrid_gain_partition_summary.csv").query("partition == 'blk' and metric == 'auc'").iloc[0]
    add("k04_blk_mean_gain", k.mean_gain, "hybrid_gain_partition_summary", run("S15_k04_partitions"), "K04", k.mean_ci_low, k.mean_ci_high)
    pp = pd.read_csv(T / "pgnn_params_by_formation.csv").set_index("formation")
    add("pgnn_weakest_corner_all", pp.weakest_corner["All"], "pgnn_params_by_formation", run("S15_pgnn_params_summary"), "R10")
    rr = pd.read_csv(T / "r11_stable_saturated.csv")
    rn = run("S09_calibrate_r1")
    for tag, rd in (("far_cut", ">200 m"), ("near_cut", "<50 m")):
        z = rr[(rr.road_distance == rd) & rr.hill_cutting.str.startswith("cut")].iloc[0]
        add(f"r11_landslides_{tag}", z.share_landslides_on_stable_saturated, "r11_stable_saturated", rn, "R11")
        add(f"r11_nodes_{tag}", z.share_nodes_stable_saturated, "r11_stable_saturated", rn, "R11")
    a = pd.read_csv(T / "transfer_aoa.csv").set_index("unit")
    add("transfer_aoa_pos_inside_lodo1", a.share_landslides_inside["lodo1"], "transfer_aoa", run("S16_transfer_r07"), "R07")
    f = run("S16_forward_tests")
    fc = pd.read_csv(T / "forward_a01_comparisons.csv")
    for x in fc.itertuples():
        add(f"forward_diff_{x.metric}_{x.a}_vs_{x.b}", x.diff, "forward_a01_comparisons", f, "A01", x.lo, x.hi)
        add(f"holm_forward_{x.metric}_{x.a}_vs_{x.b}", x.p_holm, "forward_a01_comparisons", f, "A01")
    fy = pd.read_csv(T / "forward_years.csv")
    y = fy[fy.set.astype(str).str.len() == 4].pivot(index="set", columns="model", values="capture10")
    add("frozen_years_xgb_above_hybrid", (y.xgb_full > y.hybrid).sum(), "forward_years", f, "R16")
    add("frozen_years_total", len(y), "forward_years", f, "R16")
    u = fy[fy.set.astype(str) == "2024-2026"].set_index("model").upazila_auc
    for m in ("xgb_full", "physics_gnn", "hybrid"):
        add(f"temporal_upazila_auc_{m}", u[m], "forward_years", f, "R08")
    rb = pd.read_csv(T / "robustness.csv")
    rt = run("S17_robust_tuners")
    add("robust_checks_run", rb.verdict.isin(["Pass", "Fail"]).sum(), "robustness", rt, "K10")
    v = pd.read_csv(T / "robustness_variants.csv").query("scheme == 'cv'").set_index("variant")
    re_ = run("S17_robust_eval")
    add("rv_first_natural", v.first_auc["natural slopes"], "robustness_variants", re_, "K01")
    add("rv_hybrid_natural", v.hybrid_auc["natural slopes"], "robustness_variants", re_, "K01")
    add("rv_hybrid_near", v.hybrid_auc["near negatives 20-200 m"], "robustness_variants", re_, "K02")
    add("rv_hybrid_far", v.hybrid_auc["far negatives > 200 m"], "robustness_variants", re_, "K02")
    tu = pd.read_csv(T / "robustness_tuners.csv")
    ts = tu[tu.part == "tuner_seed"]
    add("k10_xgb_above_gnn", (ts.xgb_full > ts.physics_gnn).sum(), "robustness_tuners", rt, "K10")
    add("k10_gain_positive", (tu.gain > 0).sum(), "robustness_tuners", rt, "K10")
    add("k10_variants", len(tu), "robustness_tuners", rt, "K10")
    add("k10_gain_min", tu.gain.min(), "robustness_tuners", rt, "K10")
    add("k10_gain_max", tu.gain.max(), "robustness_tuners", rt, "K10")
    en = pd.read_csv(T / "robustness_ensembles.csv")
    sd = en[en.unit.str.startswith("cv")].groupby("model").single_sd.mean()
    ren = run("S17_robust_ensembles")
    add("ens_sd_min", sd.min(), "robustness_ensembles", ren, "K10")
    add("ens_sd_max", sd.max(), "robustness_ensembles", ren, "K10")
    d = run("S19_daily_hazard")
    bt = pd.read_csv(T / "daily_bootstrap.csv")
    for x in bt.itertuples():
        add(f"holm_daily_{x.a}_{x.b}_{x.period.replace(' ', '_')}", x.p_holm, "daily_bootstrap", d, "D03")
    add("abs_daily_LR_soil_LOYO", abs(bt[(bt.a == "LR_rs") & (bt.period == "LOYO 2015-2026")]["diff"].iloc[0]), "daily_bootstrap", d, "D03")
    sc = pd.read_csv(T / "daily_scores.csv").query("period == 'held-out 2024-26'").set_index("model")
    add("daily_heldout_trigger_days", sc.n_trig["comb"], "daily_scores", d, "D01")
    add("daily_hit_lhasa_max", sc.hit_top5pct["lhasa_max"], "daily_scores", d, "D01")
    add("daily_hit_comb", sc.hit_top5pct["comb"], "daily_scores", d, "D01")
    cal = pd.read_csv(T / "daily_calibration.csv").query("calibration == 'isotonic'").set_index("model")
    add("cal_obs_exp_comb", cal.obs_over_exp["comb"], "daily_calibration", d, "D05")
    add("cal_obs_exp_ari7", cal.obs_over_exp["ari7"], "daily_calibration", d, "D05")
    th = pd.read_csv(T / "daily_alert_thresholds.csv").groupby("model").false_alarm_days_per_year_2018_26.mean()
    add("alert_fa_ari7", th["ari7"], "daily_alert_thresholds", d, "D01")
    pb = pd.read_csv(T / "daily_published_thresholds.csv").query("rain == 'qm' and period == 'held-out 2024-26'")
    add("pub_hit_min", pb.hit_rate.min(), "daily_published_thresholds", d, "D04")
    add("pub_hit_max", pb.hit_rate.max(), "daily_published_thresholds", d, "D04")
    add("pub_fa_min", pb.false_alarm_days_per_district_yr.min(), "daily_published_thresholds", d, "D04")
    add("pub_fa_max", pb.false_alarm_days_per_district_yr.max(), "daily_published_thresholds", d, "D04")
    na = pd.read_csv(T / "daily_nasa_native.csv")
    rn = run("S19_nasa_native")
    for x in na.itertuples():
        add(f"nasa_1km_cap10_{x.model.split(' (')[0].replace(' ', '_')}", x.cap10, "daily_nasa_native", rn, "D06")
    return pd.DataFrame(r)


def fmt(v, f):
    v = float(v)
    if f == "pct":
        return f"{v * 100:.0f} %"
    if f == "int":
        return f"{v:.0f}"
    if f == "p":
        return "<0.001" if v < .001 else f"{v:.3f}"
    s = f"{v:+.{f[1:]}f}" if f.startswith("+") else f"{v:.{f}f}"
    return s.replace("-", "−")


def fill(src, log, cites):
    def sub(m):
        q, part, f = m.group(1), m.group(2), m.group(3) or "3"
        if q not in log.index:
            raise KeyError(q)
        row = log.loc[q]
        cites.append({"file": src.name, "quantity": q, "run_id": row.run_id, "source_file": row.source_file})
        if part == "ci":
            return f"95 % interval {fmt(row.ci_low, '+3')} to {fmt(row.ci_high, '+3')}"
        if part in ("lo", "hi"):
            return fmt(row.ci_low if part == "lo" else row.ci_high, f)
        return fmt(row.value, f)
    return re.sub(r"\{\{([^}|:]+)(?::(\w+))?(?:\|([^}]+))?\}\}", sub, src.read_text())


def main():
    f = ROOT / "results/results_log.csv"
    log = pd.read_csv(f)
    ex = extras()
    log = pd.concat([log[~log.quantity.isin(ex.quantity)], ex], ignore_index=True)
    log.to_csv(f, index=False)
    log = log.set_index("quantity")
    cites, bad = [], []
    for s in sorted(SEC.glob("*.src.md")):
        if s.name.startswith("._"):
            continue
        txt = fill(s, log, cites)
        assert "{{" not in txt
        txt = re.sub(r"(?<=[\d%])-(?=[\d+−])", "–", txt)
        (SEC / s.name.replace(".src", "")).write_text(txt)
        rest = re.sub(r"\{\{[^}]*\}\}", "", s.read_text())
        for a in ALLOWED:
            rest = re.sub(a, "", rest)
        bad += [(s.name, m.group(0), rest[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")) for m in re.finditer(r"\d[\d.,]*", rest)]
    c = pd.DataFrame(cites).drop_duplicates()
    c.to_csv(SEC / "citations.csv", index=False)
    missing = [q for q in c.quantity if pd.isna(log.run_id[q])]
    print(f"{len(c)} logged quantities cited; no run ID: {missing or 'none'}; numbers outside the log: {len(bad)}")
    for b in bad:
        print(" ", b)
    return len(bad) + len(missing)


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
