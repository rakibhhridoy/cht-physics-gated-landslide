"""Run bookkeeping (project rules "Runs"): every run writes runs/<run_id>/ with config snapshot, seed, git commit,
wall time and metrics.json; one line per run goes to logs/progress.md."""
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "config"
REUSE = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper")


def load(name):
    return yaml.safe_load(open(CFG / f"{name}.yaml"))


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "nogit"


class Run:
    def __init__(self, step, name, seed=0, smoke=False):
        self.step, self.seed, self.smoke = step, seed, smoke
        self.id = f"{datetime.now():%Y%m%d-%H%M%S}_{step}_{name}" + ("_smoke" if smoke else "")
        self.dir = ROOT / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config").mkdir(exist_ok=True)
        for f in CFG.glob("*.yaml"):
            shutil.copyfile(f, self.dir / "config" / f.name)
        self.t0 = time.time()
        json.dump({"step": step, "seed": seed, "git": git_commit(), "smoke": smoke,
                   "start": datetime.now().isoformat(timespec="seconds")}, open(self.dir / "run.json", "w"), indent=1)

    def finish(self, metrics, headline="", task_ids=""):
        metrics = dict(metrics, wall_s=round(time.time() - self.t0, 1))
        json.dump(metrics, open(self.dir / "metrics.json", "w"), indent=1)
        progress(self.step, task_ids, self.id, headline)
        return metrics


def progress(step, task_ids, run_id, headline):
    with open(ROOT / "logs" / "progress.md", "a") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} | {step} | {task_ids} | {run_id} | {headline}\n")
