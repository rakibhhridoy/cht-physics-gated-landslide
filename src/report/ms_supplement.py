"""S24: Supplementary Tables S1-S4 of the 3 Nov manuscript draft as LaTeX, built from results/tables only.

  S1 transfer loss (catchment minus district ROC-AUC) for every ladder model     transfer_loss.csv
  S2 hybrid ablations and plain and logistic combiners                            metrics_summary.csv, comparisons.csv, forward_a01.csv
  S3 frozen-model and temporal tests on news-reported landslides, 2018-2026       forward_years.csv
  S4 landslides on slopes stable when saturated, by road distance and hill cutting r11_stable_saturated.csv

Writes results/tables/ms_supplement_tables.tex and, with --copy FILE, a copy for the manuscript's supplement.tex.

  python -m src.report.ms_supplement [--copy FILE]
"""
import argparse
import shutil

import pandas as pd

from src.common.runs import ROOT
from src.report.ms_figures import LADDER, NAME

T = ROOT / "results/tables"
OUT = T / "ms_supplement_tables.tex"
NAME = {**NAME, "ablate_noG": "Without the GNN", "ablate_noX": "Without XGBoost", "ablate_noF": "Without the factor of safety"}


def f(x, d=3, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def ci(x, lo, hi, d=3, sign=False):
    return f"{f(x, d, sign)} ({f(lo, d, sign)} to {f(hi, d, sign)})" if sign else f"{f(x, d)} ({f(lo, d)}--{f(hi, d)})"


def pct(x):
    return f"{x * 100:.0f}\\%"


def mc(c):
    """Header cell; '|' marks a line break."""
    br = " \\\\ "
    return "\\makecell[cb]{" + c.replace("|", br) + "}" if "|" in c else c


def table(label, caption, cols, rows, note, size="\\footnotesize", wide=False):
    head = " & ".join(mc(c) for c in cols) + " \\\\"
    env = "sidewaystable" if wide else "table"
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    spec = "l" + "r" * (len(cols) - 1)
    return (f"\\begin{{{env}}}[p]\n\\centering\n\\caption{{\\textbf{{{caption}}}}}\\label{{{label}}}\n{size}\\setlength{{\\tabcolsep}}{{4pt}}\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\n"
            f"\\vspace{{4pt}}\\parbox{{\\textwidth}}{{\\scriptsize {note}}}\n\\end{{{env}}}\n")


def s1():
    t = pd.read_csv(T / "transfer_loss.csv").set_index("model")
    rows = [[NAME[m], f(t.auc_cv[m]), f(t.auc_lodo[m]), ci(t.loss[m], t.loss_lo[m], t.loss_hi[m], sign=True)] for m in LADDER]
    return table("tab:S1", "Transfer loss from catchment to district holdout", ["Model", "Catchment|ROC-AUC", "District|ROC-AUC", "Loss|(95\\% interval)"], rows,
                 "Loss is the mean ROC-AUC on five catchment folds minus the mean with each district withheld; positive values mean the model "
                 "loses skill when a whole district is withheld. Intervals are from 2,000 paired bootstrap resamples of whole catchments. "
                 "The 16-covariate models use eight static terrain and eight annual climate, vegetation and radar variables; the full models use the full factor stack.")


def s2():
    m = pd.read_csv(T / "metrics_summary.csv").set_index(["scheme", "model"])
    c = pd.read_csv(T / "comparisons.csv").query("metric == 'auc' and family in ['ablation', 'gate']").set_index(["scheme", "b"])
    fa = pd.read_csv(T / "forward_a01.csv").set_index("model")
    rows = []
    for k in ("hybrid", "ablate_noG", "ablate_noX", "ablate_noF", "mean", "nn_logistic"):
        r = [NAME[k]]
        for s in ("cv", "lodo"):
            r.append(ci(m.auc[(s, k)], m.auc_lo[(s, k)], m.auc_hi[(s, k)]))
            if k == "hybrid":
                r.append("")
            else:
                x = c.loc[(s, k)]
                r.append(f"{ci(x['diff'], x.ci_low, x.ci_high, sign=True)}; {f(x.p_holm, 2)}")
        r.append(f(fa.auc[k]))
        rows.append(r)
    return table("tab:S2", "Hybrid ablations and the gate against plain and logistic combiners",
                 ["Model", "Catchment ROC-AUC|(95\\% interval)", "Hybrid minus model|(95\\% interval); $p_\\mathrm{Holm}$", "District ROC-AUC|(95\\% interval)",
                  "Hybrid minus model|(95\\% interval); $p_\\mathrm{Holm}$", "2023 storm|ROC-AUC"],
                 rows, "Catchment: mean of five held-out catchment folds; district: mean of five folds that each withhold one district. Each expert's output is first "
                 "recalibrated to a logit. Ablations refit the gate on the two remaining experts; the mean of three experts averages their logits; logistic "
                 "stacking fits one non-negative weight per expert, the same at every slope unit. Intervals (95\\%) and p values are "
                 "from 2,000 paired bootstrap resamples of whole catchments, Holm-adjusted within the ablation and combiner families. 2023 storm: ROC-AUC on the "
                 "independent inventory (Table 1).", size="\\footnotesize", wide=True)


def s3():
    y = pd.read_csv(T / "forward_years.csv")
    ms = ["xgb_full", "physics_gnn", "hybrid", "fos_cal"]
    sets = [str(i) for i in range(2018, 2027)] + ["2024-2026", "2018-2026"]
    rows = []
    for s in sets:
        v = y[y.set.astype(str) == s].set_index("model")
        r = [s.replace("-", "--"), f"{int(v.events.iloc[0])}", f"{int(v.upazilas_hit.iloc[0])}"] + [pct(v.capture10[k]) for k in ms]
        rows.append(r)
    ta = table("tab:S3", "Frozen-model and temporal tests on news-reported landslides, 2018--2026",
               ["Year", "Events", "Upazilas|hit"] + [f"Top 10\\%,|{NAME[k].replace(' ', '|', 1)}" for k in ms], rows,
               "Models trained on landslides up to 2017 are frozen and scored on landslides reported in news and situation reports in later years, "
               "located to the upazila (sub-district; 51 upazilas hold hill slope units). Top 10\\%: mean over a period's events of the share of the "
               "event's upazila hill area that falls in the model's most susceptible 10\\% of hill area; a random map scores 10\\%. Pooled upazila "
               "ROC-AUC, from the area-weighted mean percentile of each upazila's slope units, is given below, with 95\\% intervals from 2,000 resamples "
               "of upazilas (ROC-AUC) and of events (capture).", size="\\scriptsize")
    rows = []
    for s in ("2024-2026", "2018-2026"):
        v = y[y.set.astype(str) == s].set_index("model")
        rows.append([s.replace("-", "--")] + [ci(v.upazila_auc[k], v.upazila_auc_lo[k], v.upazila_auc_hi[k]) for k in ms] +
                    [ci(v.capture10_minus_xgb_full[k], v.lo_xgb_full[k], v.hi_xgb_full[k], sign=True) for k in ("physics_gnn", "hybrid")])
    tb = ("\\begin{sidewaystable}[p]\n\\centering\n\\caption*{\\textbf{Supplementary Table S3 (continued).} Pooled upazila ROC-AUC and the top-10\\% capture of the "
          "physics models relative to the baseline}\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrrrr}\n\\toprule\nPeriod & XGBoost baseline & Physics-guided GNN & "
          "Physics-gated hybrid & Factor of safety & GNN minus baseline & Hybrid minus baseline \\\\\n & \\multicolumn{4}{c}{Upazila ROC-AUC (95\\% interval)} & "
          "\\multicolumn{2}{c}{Top-10\\% capture (95\\% interval)} \\\\\n\\midrule\n" + "\n".join(" & ".join(r) + " \\\\" for r in rows) +
          "\n\\bottomrule\n\\end{tabular}\n\\end{sidewaystable}\n")
    return ta + "\n" + tb


def s4():
    r = pd.read_csv(T / "r11_stable_saturated.csv")
    rows = [[x.road_distance.replace("<", "$<$ ").replace(">", "$>$ "), "Cut ($>$ 2 m)" if x.hill_cutting.startswith("cut") else "No cut", f"{x.hill_nodes:,}",
             f"{x.landslide_nodes}", f"{x.landslide_nodes_stable_saturated} ({pct(x.share_landslides_on_stable_saturated)})", pct(x.share_nodes_stable_saturated)]
            for x in r.itertuples()]
    return table("tab:S4", "Landslides on slopes stable when saturated, by road distance and hill cutting",
                 ["Distance|to road", "Hill cutting", "Slope|units", "Landslide|units", "Landslide units|stable when|saturated", "All units|stable when|saturated"],
                 rows, "Stable when saturated: median infinite-slope factor of safety of at least one both dry and fully saturated, with soil strengths "
                 "calibrated on the full training inventory (200 posterior draws). Hill cutting: 90th percentile within the slope unit of the SRTM (2000) "
                 "minus GLO-30 elevation difference on non-forest cells, above 2 m. Distance to road: mean distance of the unit's cells to OpenStreetMap "
                 "roads (2024), footpaths excluded. Hill slope units only; a landslide unit holds at least one training landslide.")


def main(copy):
    tex = "% Generated by src/report/ms_supplement.py from results/tables; do not edit by hand.\n\n" + "\n".join((s1(), s2(), s3(), s4()))
    OUT.write_text(tex)
    if copy:
        shutil.copy2(OUT, copy)
    print(OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", default=None)
    main(ap.parse_args().copy)
