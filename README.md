# Physics-gated machine learning for landslide susceptibility in the Chittagong Hill Tracts

Code for the article *Physics-gated machine learning for landslide susceptibility in the Chittagong Hill Tracts*
(Zubyer and Hasan, submitted to *npj Natural Hazards*).

The study compares an XGBoost baseline with a physics-guided graph neural network (GNN) and a physics-gated
hybrid, which weighs the GNN, a calibrated infinite-slope factor of safety and XGBoost at each slope unit. The
models are tested on held-out catchments, on withheld districts and on landslides mapped after the storm of
6 August 2023, and the hybrid is coupled with antecedent rainfall for daily hazard.

Archive (code and data): release 1.1.1, https://doi.org/10.5281/zenodo.25453709 (all releases:
https://doi.org/10.5281/zenodo.24741736).

Release 1.1.1 adds `prespecification/`, the pre-specified comparisons and decision rules. Release 1.1.0 adds the December 2026 analyses of the revised manuscript: `src/eval/reruns_dec.py` (road distance,
within- and between-district storm skill, ensemble spread, the global map at node level, the original LHASA rule,
monsoon-only daily skill, node area and point snapping, robustness ranks, refits without road features and with
hill-cut thresholds, and the scorer for the GNN without physics losses and with random negatives), storm controls
tuned with the full search (`src/eval/storm_controls.py`, including GAT and an unbounded physics-guided GNN), the
manuscript figures (`src/report/ms_figures_dec.py`, output in `results/figures/ms_dec/`), the new tables in
`results/tables/rerun_*.csv` and the run records in `runs/202612*`.

## Contents

| Path | What it holds |
|---|---|
| `src/fetch/` | Dataset inventory, Earth Engine downloads onto the common 30 m grid, the data manifest |
| `src/clean/` | Inventory cleaning (steps 1-7), raster checks, gauge QC and quantile-mapped IMERG rainfall, the cleaning freeze |
| `src/features/` | The 30 m factor stack and the 16 baseline covariates |
| `src/graph/` | Slope-unit graphs, node features, labels and fold schemes (catchment, district, 5 km blocks) |
| `src/physics/` | Infinite-slope physics and the Bayesian strength calibration (PyMC / NumPyro) |
| `src/models/` | Physics-guided GNN, cell models, graph controls, the physics-gated hybrid and its ablations |
| `src/tune/` | Hyperparameter search (whale optimization algorithm; TPE and random search for the tuner check) |
| `src/eval/` | Metrics, headline tests, district transfer, storm controls, comparability runs, robustness checks, leakage audit |
| `src/daily/` | Daily hazard with the seven-day antecedent rainfall index and the LHASA v2 comparison |
| `src/report/` | Manuscript figures and supplementary tables, built from `results/` only |
| `verify/` | Independent recomputation of the results log, written without importing `src/eval` |
| `config/` | Cleaning rules, folds, models, regions and tuner budgets; `FROZEN.txt` holds the hashes of the frozen cleaning rules |
| `pod/` | Shell scripts used to run the searches on RunPod GPU and CPU pods |
| `prespecification/` | The comparisons, tests, Holm families, robustness checks and decision rules as fixed on 18 October 2026, before any outer fold or the 2023 storm inventory was scored |
| `runs/` | One record per run: configuration snapshot, seed, git commit, metrics and search history |
| `results/` | Results log, decision rules, tables, figures and the verification report |
| `refs/` | Reference list checked against Crossref |

Predictions, the slope-unit graph and the calibrated strengths are in the data archive (`data.zip`), not in git.
Unzip it at the repository root so that its `data/` and `runs/` folders merge with these.

## Environment

`environment.yml` lists the conda environment (Python 3.11, PyTorch, PyTorch Geometric, XGBoost, PyMC with the
NumPyro backend, the geospatial stack). Pods used the PyTorch CUDA image plus `pod/requirements.txt`. Slope units
were delineated with r.slopeunits in GRASS GIS.

## Reproducing

`make smoke` checks the environment, configurations and run bookkeeping. `make S01` and `make S05` to `make S08` run the
inventory, cleaning, feature and graph steps (the downloads of S02 run from `src/fetch/`). Later steps run their modules directly, for example
`python -m src.physics.calibrate`, `python -m src.tune.run`, `python -m src.models.stack`,
`python -m src.eval.headline`, `python -m src.eval.transfer`, `python -m src.daily.hazard` and
`python -m src.eval.reruns_dec` and `python -m src.report.ms_figures_dec`. Each module documents its options in its docstring.

Some scripts contain absolute paths of the authors' machines (for example under `/Volumes/`). Change them to
your own data location before running. Raw inputs are public and are not redistributed; `src/fetch/` retrieves
them, and `data/raw/manifest.csv` in the data archive lists every file with its source, licence and checksum.

## Data sources

Training landslides: Rabby and Li (2020), doi:10.3390/data5010004 (CC BY 4.0). Storm test: NASA open landslide
inventory for 2023, Vershel et al. (2025), doi:10.6084/m9.figshare.26972467.v1 (CC BY 4.0). Rainfall: GPM IMERG
V07, corrected against Bangladesh Meteorological Department gauges. Nowcast comparator: LHASA v2.

## Licence

Code: MIT (`LICENSE`). Data in the archive: CC BY 4.0, with the original inventories credited as above.
