"""make smoke: environment, configs, inventory and run bookkeeping; then every src script that exposes --smoke."""
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKGS = ["numpy", "pandas", "scipy", "rasterio", "rioxarray", "geopandas", "xarray", "torch", "torch_geometric",
        "xgboost", "sklearn", "optuna", "pymc", "arviz", "numpyro", "cleanlab", "shap", "ee", "cdsapi", "openpyxl",
        "whitebox", "yaml", "pyarrow"]


def main():
    bad = []
    for p in PKGS:
        try:
            importlib.import_module(p)
        except Exception as e:
            bad.append(f"{p}: {e}")
    print("imports:", "ok" if not bad else bad)
    from src.common.runs import load, Run
    cfg = {n: load(n) for n in ["regions", "cleaning", "folds", "tuner", "models"]}
    assert cfg["tuner"]["budget"]["xgb"] == 200 and cfg["tuner"]["budget"]["physics_gnn"] == 60
    assert cfg["tuner"]["woa"]["whales"] == 20 and cfg["tuner"]["early_stopping_of_evaluations"] is False
    assert len(cfg["models"]["baseline16"]) == 16 and len(cfg["regions"]["chittagong"]["districts"]) == 5
    assert cfg["regions"]["taiwan"]["enabled"] is False
    print("configs: ok")
    print("pandoc:", shutil.which("pandoc") or "MISSING")
    r = Run("S00", "smoke", smoke=True)
    shutil.rmtree(r.dir, ignore_errors=True)
    print("run dir: ok")
    # every module with a --smoke flag (added step by step)
    fails = 0
    for f in sorted((ROOT / "src").rglob("*.py")):
        if f.name.startswith("._") or f.parent.name == "common" or f.name == "__init__.py" or "--smoke" not in f.read_text():
            continue
        mod = ".".join(f.relative_to(ROOT).with_suffix("").parts)
        rc = subprocess.run([sys.executable, "-m", mod, "--smoke"], cwd=ROOT).returncode
        print(f"{mod} --smoke:", "ok" if rc == 0 else f"FAIL ({rc})")
        fails += rc != 0
    ok = not bad and not fails
    print("SMOKE", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
