"""S10: hyperparameter search (framework "Hyperparameter search"; config/tuner.yaml). One interface for the whale
optimisation algorithm (Mirjalili and Lewis 2016), TPE (Optuna) and random search, at equal budget.

Settings live in the unit cube and are decoded per dimension: float (linear or log), int (rounded). Each evaluation
is a full training run (no early stopping of an evaluation, no pruning). The objective returns (auc, brier); higher
AUC wins and ties are broken by the lower Brier score.

WOA: 20 whales (A and C random vectors, eqs 2.3-2.4); the initial population is the first 20 evaluations, then budget / 20 - 1 generations. With a falling
linearly from 2 to 0 over the generations, each whale either encircles the best (|A| < 1) or moves towards a random
whale (|A| >= 1) with probability 0.5, else follows the logarithmic spiral X* + |X* - X| e^{bl} cos(2 pi l), b = 1.

  tune(objective, space, budget, method="woa", seed=0) -> (best_params, history DataFrame)
  python -m src.tune.search --smoke      unit test on known functions
"""
import argparse
import math
import time

import numpy as np
import pandas as pd


class Space:
    def __init__(self, spec):
        self.names = list(spec)
        self.spec = spec

    @property
    def dim(self):
        return len(self.names)

    def decode(self, u):
        out = {}
        for x, n in zip(np.clip(u, 0, 1), self.names):
            s = self.spec[n]
            lo, hi = float(s["low"]), float(s["high"])
            v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if s.get("log") else lo + x * (hi - lo)
            if s["type"] == "int":
                v = int(round(v))
            elif s["type"] == "categorical":
                v = s["choices"][min(int(x * len(s["choices"])), len(s["choices"]) - 1)]
            out[n] = v
        return out


def better(a, b):
    """(auc, brier) a better than b: higher AUC, ties (1e-9) broken by lower Brier."""
    if b is None:
        return True
    if abs(a[0] - b[0]) > 1e-9:
        return a[0] > b[0]
    return a[1] < b[1]


class Recorder:
    def __init__(self, objective, space, method):
        self.f, self.space, self.method = objective, space, method
        self.rows, self.best, self.best_u = [], None, None

    def __call__(self, u):
        p = self.space.decode(u)
        t0 = time.time()
        auc, brier = self.f(p)
        self.rows.append({"eval": len(self.rows), "method": self.method, "auc": auc, "brier": brier,
                          "wall_s": round(time.time() - t0, 2), **p})
        if better((auc, brier), self.best):
            self.best, self.best_u = (auc, brier), np.array(u, float)
        self.rows[-1]["best_auc"] = self.best[0]
        return auc, brier


def woa(rec, dim, budget, rng, whales=20, b=1.0):
    X = rng.random((whales, dim))
    fit = [rec(x) for x in X[:budget]]
    gens = budget // whales - 1
    for g in range(gens):
        a = 2 - 2 * g / max(gens, 1)
        best = rec.best_u
        for i in range(whales):
            if len(rec.rows) >= budget:
                return
            r1, r2, p, l = rng.random(dim), rng.random(dim), rng.random(), rng.uniform(-1, 1)
            A, C = 2 * a * r1 - a, 2 * r2  # random vectors (Mirjalili and Lewis 2016, eqs 2.3-2.4)
            if p < 0.5:
                ref = best if np.all(np.abs(A) < 1) else X[rng.integers(whales)]
                X[i] = ref - A * np.abs(C * ref - X[i])
            else:
                X[i] = np.abs(best - X[i]) * math.exp(b * l) * math.cos(2 * math.pi * l) + best
            X[i] = np.clip(X[i], 0, 1)
            fit.append(rec(X[i]))
    while len(rec.rows) < budget:  # budget not a multiple of 20
        fit.append(rec(np.clip(rec.best_u + rng.normal(0, 0.05, dim), 0, 1)))


def tune(objective, spec, budget, method="woa", seed=0, whales=20):
    space = Space(spec)
    rec = Recorder(objective, space, method)
    rng = np.random.default_rng(seed)
    if method == "woa":
        woa(rec, space.dim, budget, rng, whales)
    elif method == "random":
        for _ in range(budget):
            rec(rng.random(space.dim))
    elif method == "tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

        def obj(trial):
            u = np.array([trial.suggest_float(f"u{j}", 0, 1) for j in range(space.dim)])
            auc, brier = rec(u)
            return auc - 1e-9 * brier
        st.optimize(obj, n_trials=budget)
    else:
        raise ValueError(method)
    hist = pd.DataFrame(rec.rows)
    return space.decode(rec.best_u), hist


def _smoke():
    # maximise -sphere and -Rastrigin in 4-8 dims (as AUC-like scores); WOA must beat random at equal budget
    spec = {f"x{i}": {"type": "float", "low": -5.12, "high": 5.12} for i in range(6)}
    sphere = lambda p: (-sum(v * v for v in p.values()), 0.0)
    rast = lambda p: (-(10 * len(p) + sum(v * v - 10 * math.cos(2 * math.pi * v) for v in p.values())), 0.0)
    for name, f in [("sphere", sphere), ("rastrigin", rast)]:
        res = {m: np.mean([tune(f, spec, 200, m, seed=s)[1].auc.max() for s in range(5)]) for m in ["woa", "random", "tpe"]}
        print(name, {k: round(v, 3) for k, v in res.items()})
        assert res["woa"] > res["random"], f"WOA no better than random on {name}"
    p, h = tune(sphere, spec, 200, "woa", 0)
    assert len(h) == 200 and h.best_auc.is_monotonic_increasing
    sp = {"n": {"type": "int", "low": 100, "high": 1000}, "lr": {"type": "float", "low": 0.01, "high": 0.3, "log": True}}
    d = Space(sp).decode([0.0, 1.0])
    assert d["n"] == 100 and abs(d["lr"] - 0.3) < 1e-12 and isinstance(Space(sp).decode([0.37, 0.5])["n"], int)
    assert better((0.8, 0.2), (0.8, 0.3)) and better((0.81, 0.3), (0.8, 0.1))
    h = tune(lambda p: (p["n"] / 1000, 0.1), sp, 60, "woa", 1)[1]
    assert len(h) == 60
    print("tuner smoke ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.parse_args()
    _smoke()
