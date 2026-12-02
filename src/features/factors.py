"""S06: the 30 m factor stack, the 16 baseline covariates of Fang et al. (2026) with the year-before rule, and the
collinearity screen. Writes results/tables/factor_list.csv, results/tables/collinearity_screen.csv,
data/processed/covariates_points.parquet (labelled points) and the derived rasters in data/interim/factors/.

Derived here from the earlier project's rasters (FABDEM-based, data/interim/terrain, read-only):
  relief_300m   max - min elevation in a 300 m (diameter) disk, unfilled FABDEM (framework: window set to 300 m)
  aspect_sin, aspect_cos   from aspect (flat cells: 0, 0)
  road_cells    1 where an OSM road (not footpaths) crosses the cell; node mean = road density (framework)
  hillcut_nf    SRTM (2000) minus GLO-30 on non-forest cells (framework); forest = Hansen tree cover 2000 >= 30 %
                with no loss by 2015, where C- and X-band canopy penetration differ; set to 0 there
Year-before rule (config/models.yaml baseline16_year): a landslide of year y takes the covariates of year y-1; each
negative takes the year of a randomly paired landslide. Before a record begins the first full year is used (optical
2000, Sentinel-1 and Dynamic World 2015: framework); every such case is counted in the run log.
Cleaning rules applied on extraction (config/cleaning.yaml): values outside physical ranges and Sentinel-1 cells in
layover or shadow are set missing (the slope-unit median fill comes with node features, S07).

Collinearity (framework): continuous candidates on 50,000 random hill cells (unlabelled, each with a year drawn from
the landslide years). Pairs with Spearman |rho| > 0.8: keep the variable with a role in the FoS, else the one less
correlated with the rest; then drop the highest VIF > 5 (VIF on ranks), never a FoS-role variable while another is
eligible. The 16 baseline covariates stay complete for rung B1; the screen decides what enters the full stack.

  python -m src.features.factors [--smoke]
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from scipy import ndimage

from src.clean.common import CFG as CLEAN, E, GRID, ROOT, cell_xy, read, rowcol
from src.common.runs import Run, load
from src.fetch.gee_grid import HILL_MASK

I = E / "interim"
GEE = ROOT / "data/raw/chittagong/gee"
OUT = ROOT / "data/interim/factors"
TABLES = ROOT / "results/tables"
RANGES = CLEAN["rasters"]["ranges"]

# name: (group, path or derived, band, kind, time, fos_role, source)
STATIC = {
    "elevation": ("terrain", I / "terrain/dem.tif", 1, "continuous", "static", "", "FABDEM V1-2 (unfilled)"),
    "slope": ("terrain", I / "terrain/slope.tif", 1, "continuous", "static", "beta (slope angle)", "FABDEM"),
    "aspect_sin": ("terrain", OUT / "aspect_sin.tif", 1, "continuous", "static", "", "FABDEM"),
    "aspect_cos": ("terrain", OUT / "aspect_cos.tif", 1, "continuous", "static", "", "FABDEM"),
    "plan_curv": ("terrain", I / "terrain/plan_curv.tif", 1, "continuous", "static", "", "FABDEM"),
    "prof_curv": ("terrain", I / "terrain/prof_curv.tif", 1, "continuous", "static", "", "FABDEM"),
    "relief_300m": ("terrain", OUT / "relief_300m.tif", 1, "continuous", "static", "", "FABDEM"),
    "twi": ("terrain", I / "terrain/twi.tif", 1, "continuous", "static", "wetness (a/b)", "FABDEM (D-inf)"),
    "sca": ("terrain", I / "terrain/sca.tif", 1, "continuous", "static", "wetness: contributing area a/b", "FABDEM (D-inf)"),
    "spi": ("terrain", I / "terrain/spi.tif", 1, "continuous", "static", "", "FABDEM"),
    "tpi_150": ("terrain", I / "terrain/tpi_150.tif", 1, "continuous", "static", "", "FABDEM"),
    "tpi_450": ("terrain", I / "terrain/tpi_450.tif", 1, "continuous", "static", "", "FABDEM"),
    "tpi_1500": ("terrain", I / "terrain/tpi_1500.tif", 1, "continuous", "static", "", "FABDEM"),
    "tri": ("terrain", I / "terrain/tri.tif", 1, "continuous", "static", "", "FABDEM"),
    "windward": ("terrain", I / "terrain/windward.tif", 1, "continuous", "static", "", "FABDEM"),
    "dist_drainage": ("terrain", I / "terrain/dist_drainage.tif", 1, "continuous", "static", "", "FABDEM channels"),
    "hand": ("terrain", I / "terrain/hand.tif", 1, "continuous", "static", "", "FABDEM channels"),
    "geology": ("geology", I / "geology.tif", 1, "categorical", "static", "c', phi' priors by formation", "USGS OF 97-470"),
    "dist_faults": ("geology", I / "dist_faults.tif", 1, "continuous", "static", "", "USGS; GEM GAF; local faults"),
    "soil_depth": ("soils", I / "soil_depth.tif", 1, "continuous", "static", "z (soil depth prior)", "Pelletier et al. 2016"),
    "clay": ("soils", I / "soil.tif", 1, "continuous", "static", "Ks class (texture)", "SoilGrids 2.0"),
    "sand": ("soils", I / "soil.tif", 2, "continuous", "static", "Ks class (texture)", "SoilGrids 2.0"),
    "bdod": ("soils", I / "soil.tif", 3, "continuous", "static", "gamma (unit weight)", "SoilGrids 2.0"),
    "worldcover": ("land cover", I / "worldcover.tif", 1, "categorical", "static (2021)", "", "ESA WorldCover v200"),
    "canopy": ("land cover", I / "canopy.tif", 1, "continuous", "static (2020)", "root cohesion proxy", "ETH canopy height 2020"),
    "treecover2000": ("land cover", I / "hansen.tif", 1, "continuous", "static (2000)", "", "Global Forest Change v1.12"),
    "hillcut_nf": ("human modification", OUT / "hillcut_nf.tif", 1, "continuous", "static (2000 vs ~2013)", "",
                   "SRTM v3 minus GLO-30"),
    "dist_roads": ("human modification", I / "dist_roads.tif", 1, "continuous", "static (OSM 2024)", "", "OpenStreetMap"),
    "road_cells": ("human modification", OUT / "road_cells.tif", 1, "continuous", "static (OSM 2024)", "",
                   "OpenStreetMap (node mean = road density, share of cells crossed by a road)"),
    "buildings_2016": ("human modification", I / "buildings.tif", 1, "continuous", "static (2016)", "",
                       "Google Open Buildings 2.5D Temporal"),
    "camp_frac": ("human modification", I / "camp_frac.tif", 1, "continuous", "static (2017+)", "", "HDX camp outlines"),
}
# name: (product, band, first year, source)
ANNUAL = {
    "t2m_annual": ("era5", 1, 2000, "ERA5-Land"), "soil_water_l1_annual": ("era5", 2, 2000, "ERA5-Land"),
    "ndvi_annual": ("optical", 1, 2000, "Landsat C2 (<2017) / Sentinel-2"), "ndmi_annual": ("optical", 2, 2000, "Landsat / Sentinel-2"),
    "nbr_annual": ("optical", 3, 2000, "Landsat / Sentinel-2"), "s1_vv_annual": ("s1", 1, 2015, "Sentinel-1 GRD"),
    "s1_vh_annual": ("s1", 2, 2015, "Sentinel-1 GRD"), "dw_tree_prob_annual": ("dw", 1, 2015, "Dynamic World V1"),
    "forest_loss_before": ("hansen", 2, 2001, "Global Forest Change v1.12 (loss year <= y-1)"),
}
NOT_USED = [  # on disk, not in the stack, and why
    ("relief_100m", "replaced by relief_300m (framework: window set to 300 m)"),
    ("ndvi_monsoon", "Sentinel-2 monsoon median 2019-2024 post-dates every training landslide (leakage rule); "
                     "annual NDVI of the year before carries vegetation"),
    ("ksat (HiHydroSoil v2)", "framework: not needed, SoilKsatDB bounds and SoilGrids texture carry Ks"),
    ("imerg_annual_mm", "not a static factor in the framework: rainfall enters as daily IMERG and the design recharge"),
    ("worldpop_2020", "framework: not needed, building density carries exposure"),
    ("buildings 2023 band", "post-dates the training landslides; 2016 band used"),
    ("alphaearth_2017/2024", "deferred (README)"),
    ("srtm, glo30, fabdem", "inputs to hillcut_nf and the DEM check, not factors"),
]
SCALE = {"optical": 1e-4, "s1": 1e-2, "dw": 1e-4}


def derive(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)  # built once; the smoke run builds them too (needed by every later step)
    with rasterio.open(I / "terrain/dem.tif") as s:
        z = s.read(1)
        nd = s.nodata
    if not (OUT / "relief_300m.tif").exists():
        yy, xx = np.mgrid[-5:6, -5:6]
        disk = (xx ** 2 + yy ** 2) * 900 <= 150 ** 2
        zz = np.where(z == nd, np.nan, z)
        hi = ndimage.maximum_filter(np.nan_to_num(zz, nan=-1e9), footprint=disk)
        lo = ndimage.minimum_filter(np.nan_to_num(zz, nan=1e9), footprint=disk)
        rel = np.where(np.isnan(zz) | (hi < -1e8) | (lo > 1e8), -9999, hi - lo).astype("float32")
        write_f(OUT / "relief_300m.tif", rel)
        del hi, lo, rel, zz
    del z
    if not (OUT / "aspect_sin.tif").exists():
        a, nd = read(I / "terrain/aspect.tif")
        ok = a != nd
        flat = a < 0
        r = np.radians(np.where(ok & ~flat, a, 0))
        write_f(OUT / "aspect_sin.tif", np.where(ok, np.where(flat, 0, np.sin(r)), -9999).astype("float32"))
        write_f(OUT / "aspect_cos.tif", np.where(ok, np.where(flat, 0, np.cos(r)), -9999).astype("float32"))
        del a, r
    if not (OUT / "road_cells.tif").exists():  # roads as in the earlier dist_roads (08_local_layers.py)
        from rasterio.features import rasterize
        roads = gpd.read_file(E / "raw/osm/gis_osm_roads_free_1.shp", bbox=(91.3, 20.5, 92.9, 23.9))
        roads = roads[~roads.fclass.isin({"footway", "path", "steps", "pedestrian", "cycleway", "bridleway", "corridor"})]
        m = rasterize(((g, 1) for g in roads.to_crs(GRID["crs"]).geometry), out_shape=(GRID["height"], GRID["width"]),
                      transform=rasterio.Affine(*GRID["transform"][:6]), dtype="uint8", all_touched=True)
        write_f(OUT / "road_cells.tif", m.astype("float32"))
        del m, roads
    if not (OUT / "hillcut_nf.tif").exists():
        h, nd = read(I / "terrain/hillcut.tif")  # SRTM - GLO-30, offset to the five-district median, 3x3 median
        with rasterio.open(I / "hansen.tif") as s:
            tc, loss = s.read(1), s.read(2)
        forest = (tc >= 30) & ((loss <= 0) | (loss > 15))
        write_f(OUT / "hillcut_nf.tif", np.where(h == nd, -9999, np.where(forest, 0, h)).astype("float32"))


def write_f(path, a):
    prof = dict(driver="GTiff", width=GRID["width"], height=GRID["height"], count=1, dtype="float32", crs=GRID["crs"],
                transform=rasterio.Affine(*GRID["transform"][:6]), compress="deflate", tiled=True,
                blockxsize=512, blockysize=512, nodata=-9999)
    with rasterio.open(path, "w", **prof) as d:
        d.write(a, 1)


def sample(path, band, r, c):
    with rasterio.open(path) as s:
        a = s.read(band)
        v = a[r, c].astype("float64")
        if s.nodata is not None:
            v[v == s.nodata] = np.nan
    return v


def in_range(name, v, key):
    lim = RANGES.get(key)
    if lim:
        lo, hi = float(lim[0]), float(lim[1])
        v = np.where((v < lo) | (v > hi), np.nan, v)
    return v


RANGE_KEY = {"elevation": "terrain/dem", "slope": "terrain/slope", "plan_curv": "terrain/plan_curv",
             "prof_curv": "terrain/prof_curv", "twi": "terrain/twi", "hand": "terrain/hand", "tri": "terrain/tri",
             "spi": "terrain/spi", "dist_drainage": "terrain/dist_drainage", "soil_depth": "soil_depth",
             "clay": "soil/clay", "sand": "soil/sand", "bdod": "soil/bdod", "canopy": "canopy",
             "dist_roads": "dist_roads", "dist_faults": "dist_faults", "relief_300m": "terrain/relief_100m"}


def extract(xy_years, log):
    """Factor values at points (x, y, landslide_year). Annual covariates from year y-1, clamped to the record start."""
    x, y, yr = xy_years
    r, c = rowcol(x, y)
    df = pd.DataFrame(index=range(len(x)))
    for name, (grp, p, b, kind, *_rest) in STATIC.items():
        v = sample(p, b, r, c)
        df[name] = in_range(name, v, RANGE_KEY.get(name, ""))
    s1bad = sample(ROOT / "data/interim/clean/s1_layover_shadow.tif", 1, r, c) == 1
    cov_year = np.asarray(yr, float) - 1
    for name, (prod, b, first, src) in ANNUAL.items():
        out = np.full(len(x), np.nan)
        yuse = np.where(np.isnan(cov_year), np.nan, np.maximum(cov_year, first))
        clamped = int(np.nansum(cov_year < first))
        if prod == "hansen":
            loss = sample(I / "hansen.tif", 2, r, c)
            out = ((loss >= 1) & (loss + 2000 <= yuse)).astype(float)
            out[np.isnan(yuse)] = np.nan
            last = 2024
            yuse = np.minimum(yuse, last)
        else:
            for yy in np.unique(yuse[~np.isnan(yuse)]).astype(int):
                k = yuse == yy
                v = sample(GEE / f"{prod}_{yy}.tif", b, r[k], c[k])
                if prod != "era5":
                    v = v * SCALE[prod]
                key = f"gee/{prod}/{['t2m', 'swvl1'][b - 1]}" if prod == "era5" else f"gee/{prod}"
                lim = RANGES.get(key)
                if lim:
                    sc = 1 if prod == "era5" else SCALE[prod]
                    v = np.where((v < float(lim[0]) * sc) | (v > float(lim[1]) * sc), np.nan, v)
                if prod == "s1":
                    v[s1bad[k]] = np.nan
                out[k] = v
        df[name] = out
        df[f"{name}__year"] = yuse
        log.append({"covariate": name, "records": int(np.sum(~np.isnan(cov_year))), "first_year": first,
                    "clamped_to_first_year": clamped,
                    "after_landslide": int(np.nansum(yuse >= np.asarray(yr, float)))})
    return df


def screen(samp, cands, fos):
    X = samp[cands].rank(pct=True)
    rho = X.corr()  # Pearson of ranks = Spearman, pairwise complete
    drop, why = {}, {}
    pairs = [(a, b, rho.at[a, b]) for i, a in enumerate(cands) for b in cands[i + 1:] if abs(rho.at[a, b]) > 0.8]
    for a, b, v in sorted(pairs, key=lambda t: -abs(t[2])):
        if a in drop or b in drop:
            continue
        fa, fb = bool(fos.get(a)), bool(fos.get(b))
        if fa != fb:
            d, k = (b, a) if fa else (a, b)
        else:
            ma = rho[a].drop([a, b]).abs().mean()
            mb = rho[b].drop([a, b]).abs().mean()
            d, k = (a, b) if ma > mb else (b, a)
        drop[d] = f"Spearman |rho| = {abs(v):.2f} with {k}" + (" (kept: FoS role)" if fos.get(k) and not fos.get(d) else "")
    keep = [c for c in cands if c not in drop]
    vif_log = {}
    while True:
        Z = X[keep].dropna()
        Z = (Z - Z.mean()) / Z.std()
        R = np.corrcoef(Z.to_numpy().T)
        v = pd.Series(np.diag(np.linalg.pinv(R)), index=keep)
        vif_log.update({k_: round(float(x), 2) for k_, x in v.items() if k_ not in vif_log or True})
        over = v[v > 5]
        if over.empty:
            break
        elig = over[[not fos.get(k_) for k_ in over.index]]
        d = (elig if len(elig) else over).idxmax()
        drop[d] = f"VIF {over[d]:.1f} > 5" + ("" if len(elig) else " (only FoS-role variables left above 5)")
        keep.remove(d)
    return keep, drop, rho, v


def main(smoke=False):
    run = Run("S06", "factors", seed=20261024, smoke=smoke)
    rng = np.random.default_rng(20261024)
    derive(smoke)
    inv = gpd.read_file(ROOT / "data/processed/inventory_clean.gpkg")
    lab = inv[(inv.role == "static") & inv.source.isin(["rabby_li_2020", "nasa_open_2023"])].reset_index(drop=True)
    train_years = lab.loc[(lab.source == "rabby_li_2020") & lab.year.notna(), "year"].to_numpy()
    # undated positives take a randomly paired landslide year, as negatives do
    yrs = lab.year.to_numpy(float)
    miss = np.isnan(yrs)
    yrs[miss] = rng.choice(train_years, miss.sum())
    if smoke:
        lab, yrs = lab.head(30), yrs[:30]
    log = []
    pts = extract((lab.geometry.x.to_numpy(), lab.geometry.y.to_numpy(), yrs), log)
    pts.insert(0, "rec_id", lab.rec_id)
    pts.insert(1, "source", lab.source)
    pts.insert(2, "landslide_year", yrs)
    pts.insert(3, "year_imputed", miss[:len(pts)])

    # random hill cells for the collinearity screen (no labels used)
    a, nd = read(HILL_MASK)
    rr, cc = np.nonzero((a != nd) & (a > 0))
    del a
    n = 2000 if smoke else 50000
    k = rng.choice(len(rr), n, replace=False)
    sx, sy = cell_xy(rr[k], cc[k])
    slog = []
    samp = extract((sx, sy, rng.choice(train_years, n)), slog)
    fos = {k_: v[5] for k_, v in STATIC.items()}
    cands = [k_ for k_, v in STATIC.items() if v[3] == "continuous"] + list(ANNUAL)
    keep, drop, rho, vif = screen(samp, cands, fos)

    base16 = load("models")["baseline16"]
    rows = []
    for k_, (grp, p, b, kind, time, role, src) in STATIC.items():
        st = "categorical: area fractions, not screened" if kind == "categorical" else (drop.get(k_) or f"kept (VIF {vif.get(k_, np.nan):.2f})")
        rows.append({"factor": k_, "group": grp, "source": src, "path": str(p), "kind": kind, "time": time,
                     "fos_role": role, "baseline16": k_ in base16, "in_full_stack": kind == "categorical" or k_ in keep,
                     "reason": st})
    for k_, (prod, b, first, src) in ANNUAL.items():
        rows.append({"factor": k_, "group": "baseline covariates" if k_ in base16 else "land cover",
                     "source": src, "path": str(GEE / f"{prod}_<y-1>.tif") if prod != "hansen" else str(I / "hansen.tif"),
                     "kind": "continuous" if prod != "hansen" else "binary", "time": f"year before (from {first})",
                     "fos_role": "", "baseline16": k_ in base16, "in_full_stack": k_ in keep,
                     "reason": drop.get(k_) or f"kept (VIF {vif.get(k_, np.nan):.2f})"})
    for k_, why in NOT_USED:
        rows.append({"factor": k_, "group": "not used", "source": "", "path": "", "kind": "", "time": "", "fos_role": "",
                     "baseline16": False, "in_full_stack": False, "reason": why})
    fl = pd.DataFrame(rows)
    missing16 = [b for b in base16 if b not in set(fl.factor)]
    assert not missing16, missing16
    dest = run.dir if smoke else TABLES
    dest.mkdir(parents=True, exist_ok=True)
    fl.to_csv(dest / "factor_list.csv", index=False)
    rho.round(3).to_csv(dest / "collinearity_spearman.csv")
    lg = pd.DataFrame(log)
    lg.to_csv(run.dir / "year_before_log.csv", index=False)
    print(lg.to_string(index=False))
    if not smoke:
        pts.to_parquet(ROOT / "data/processed/covariates_points.parquet", index=False)
    full = fl[fl.in_full_stack]
    print(f"\nfull stack: {len(full)} factors ({', '.join(full.factor)})")
    print("dropped:", {k_: v for k_, v in drop.items()})
    after = int(lg.after_landslide.sum())
    if smoke:
        print("smoke ok")
        return
    run.finish({"n_factors_full_stack": len(full), "dropped": drop, "after_landslide": after,
                "clamped": lg.set_index("covariate").clamped_to_first_year.to_dict()},
               f"full stack {len(full)} factors; {len(drop)} dropped by collinearity; covariate-year >= landslide-year "
               f"in {after} cases (first-full-year rule)", "R20 M06")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args().smoke)
