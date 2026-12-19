"""S10-S13: one search per model and outer unit (config/tuner.yaml: budgets, spaces, 20 whales, full evaluations
only), then the final fits with the tuned settings. Outer units: catchment folds cv0-cv4 and withheld districts
lodo0-lodo4 (inner folds = the other four units of the same scheme; src/models/data.py).

Writes runs/<id>/history.csv (every evaluation: settings, inner AUC, Brier, wall time), best.json and, with
--members > 0, predictions.parquet (node, part, member, score: outer test nodes; inner0-3 = out-of-fold scores on the
training area for the hybrid gate, for the two experts xgb/full and physics_gnn), plus for physics_gnn the graph
ablation and routing-off fits (variants.parquet) and wetness diagnostics (diagnostics.csv).

  python -m src.tune.run --model xgb --outer cv0 [--inputs full|b16] [--method woa|tpe|random] [--seed 0] [--budget N]
  python -m src.tune.run --model physics_gnn --outer lodo2 [--members 10] [--params runs/<id>/best.json]
  python -m src.tune.run --model xgb --outer cv0 --method tpe --seed 3 --members 10 --tag k10s3   (S17 check 10:
      tuner and seed; WOA seeds 1-4, TPE and random seeds 0-4 on cv0 and cv1; the stage-3 run is WOA seed 0)
  python -m src.tune.run --model xgb --outer all --members 10      (S16: every node trains; inner = catchment folds;
      the outer part scores every hill node for the forward, frozen and temporal tests; no graph variants)
  python -m src.tune.run --model xgb --outer blk3 --members 10 --params <stage-3 best.json> --tag cmp
      (S15 comparability, 5 km block folds blk0-blk9: fixed settings, no search, no graph variants)
  models: logreg rf xgb (cells) | mlp gcn sage gat rgcn (controls) | physics_gnn physics_gnn_unbounded
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from src.common.runs import ROOT, Run
from src.models import data as Dm
from src.tune.search import tune

CFG = yaml.safe_load(open(ROOT / "config/tuner.yaml"))
CELLS, CONTROLS, PGNN = ("xgb", "rf", "logreg"), ("mlp", "gcn", "sage", "gat", "rgcn"), ("physics_gnn", "physics_gnn_unbounded")
STEP = {**{m: "S11" for m in CELLS + ("mlp",)}, **{m: "S13" for m in ("gcn", "sage", "gat", "rgcn")}, **{m: "S12" for m in PGNN}}


def problem(model, likelihood):
    if model in CELLS:
        from src.models import cells
        return cells.Cells("r1"), Dm.load("r1")
    from src.models import pgnn
    b = os.environ.get("PGNN_BUNDLE")  # pod: compact bundle built on the Mac
    P = pgnn.Problem.load(b) if b else pgnn.Problem("r1", likelihood)
    return P, P.d


def objective(model, prob, outer, inputs, seed, threads):
    if model in CELLS:
        from src.models import cells
        return cells.inner_objective(prob[0], prob[1], model, inputs, outer, seed)
    if model in CONTROLS:
        from src.models import controls
        return controls.inner_objective(prob[0], model, inputs, outer, seed)
    from src.models import pgnn
    return pgnn.inner_objective(prob[0], outer, seed, threads=threads, unbounded=model.endswith("unbounded"))


def final(model, prob, outer, inputs, params, members, threads, run, variants=True):
    """Final members on the outer training area; returns the outer AUC of the member-mean score."""
    inner = (model == "xgb" and inputs == "full") or model == "physics_gnn"
    if os.environ.get("RERUN_OUTER_ONLY") == "1":  # Dec 2026 reruns R3/R5: outer members only, no gate inputs or variants
        inner, variants = False, False
    if model in CELLS:
        from src.models import cells
        pr = cells.final(prob[0], prob[1], model, inputs, params, outer, members, inner)
    elif model in CONTROLS:
        from src.models import controls
        pr = controls.final(prob[0], model, inputs, params, outer, members)
    else:
        from src.models import pgnn
        pr, dg = pgnn.final(prob[0], params, outer, members, inner, threads=threads, unbounded=model.endswith("unbounded"))
        dg.to_csv(run.dir / "diagnostics.csv", index=False)
        if model == "physics_gnn" and variants:
            vs = []
            for name, kw in pgnn.VARIANTS.items():
                v, vd = pgnn.final(prob[0], params, outer, members, False, threads=threads, **kw)
                vs.append(v.assign(variant=name))
                print(f"  variant {name}: outer AUC {auc(v, prob[1]):.3f}", flush=True)
            pd.concat(vs, ignore_index=True).to_parquet(run.dir / "variants.parquet", index=False)
    pr.to_parquet(run.dir / "predictions.parquet", index=False)
    return auc(pr, prob[1])


def auc(pr, d):
    o = pr[pr.part == "outer"].groupby("node").score.mean()
    return roc_auc_score(d.positive.to_numpy()[o.index.to_numpy()], o.to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outer", required=True, help="cv0-cv4, lodo0-lodo4 (a bare number = catchment fold)")
    ap.add_argument("--inputs", default="full")
    ap.add_argument("--method", default=CFG["tuner"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--likelihood", default="completeness")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--members", type=int, default=0, help="final fits after the search (0 = search only)")
    ap.add_argument("--params", default=None, help="best.json of an earlier search: skip the search")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    outer = Dm.tag(a.outer)
    budget = a.budget or CFG["budget"][a.model]
    step = ("S10" if a.tag.startswith("pilot") else "S15" if a.tag.startswith("cmp") else "S17" if a.tag.startswith("k10")
            else "S16" if outer == "all" else STEP[a.model])
    run = Run(step, f"tune_{a.model}_{a.inputs}_{outer}_{a.method}{'_' + a.tag if a.tag else ''}", seed=a.seed)
    prob = problem(a.model, a.likelihood)
    t0 = time.time()
    if a.params:
        best = json.load(open(a.params))["best"]
        info = {"best_inner_auc": json.load(open(a.params))["best_inner_auc"], "params_from": a.params}
    else:
        f = objective(a.model, prob, outer, a.inputs, a.seed, a.threads)
        n = [0]

        def logged(p):
            r = f(p)
            n[0] += 1
            with open(run.dir / "progress.txt", "a") as fh:
                fh.write(f"{n[0]}\t{r[0]:.4f}\t{r[1]:.4f}\t{time.time() - t0:.0f}s\t{json.dumps(p)}\n")
            return r
        best, hist = tune(logged, CFG["spaces"][a.model], budget, a.method, a.seed, CFG["woa"]["whales"])
        hist.to_csv(run.dir / "history.csv", index=False)
        info = {"best_inner_auc": float(hist.auc.max()), "s_per_eval": round((time.time() - t0) / budget, 1)}
    json.dump({"model": a.model, "outer": outer, "inputs": a.inputs, "method": a.method, "budget": budget,
               "best": best, **info, "wall_s": round(time.time() - t0), "likelihood": a.likelihood},
              open(run.dir / "best.json", "w"), indent=1, default=float)
    head = f"{a.model} {a.inputs} {outer} {a.method}: best inner AUC {info['best_inner_auc']:.3f}"
    if a.members:
        t1 = time.time()
        info["outer_auc"] = final(a.model, prob, outer, a.inputs, best, a.members, a.threads, run,
                                  variants=not a.tag.startswith("cmp") and outer != "all")
        info["final_wall_s"] = round(time.time() - t1)
        head += f", {'in-sample' if outer == 'all' else 'outer'} AUC {info['outer_auc']:.3f} ({a.members} members)"
        json.dump({**json.load(open(run.dir / "best.json")), **info}, open(run.dir / "best.json", "w"), indent=1, default=float)
    run.finish(info, head, "R12" if a.tag.startswith("cmp") else "K10" if a.tag.startswith("k10") else "A01" if outer == "all" else "W01")


if __name__ == "__main__":
    main()
