"""S05: raster and covariate checks (framework "Rasters and covariates").

  one grid        every layer has the project CRS, transform and shape
  terrain         |FABDEM - GLO-30| > 20 m flagged -> data/interim/clean/dem_flag.tif
  satellite       cloud / shadow masks are applied when composites are built (src/fetch/baseline_covariates.py);
                  here: hill-cell coverage per layer, and the Sentinel-1 layover / shadow mask from FABDEM slope
                  and aspect for east- and west-looking passes -> data/interim/clean/s1_layover_shadow.tif
  rainfall        BMD gauge records: impossible values and sharp disagreement with neighbours and IMERG
  ranges          cells outside the physical range (config) are counted here and set missing in S06
  outliers        cells beyond 6 robust SD of the hill-cell median are counted and written for inspection
Missing-value fill (slope-unit median + flag) is src/clean/fill.py, applied when node features are built (S06).
Writes the raster rows of results/tables/cleaning_ledger.csv and results/tables/raster_qc.csv.

  python -m src.clean.rasters [--smoke]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr

from src.clean.common import CFG, E, GRID, INTERIM, ROOT, TABLES, Ledger, read
from src.fetch.gee_grid import HILL_MASK

R = CFG["rasters"]
I = E / "interim"
GEE = ROOT / "data/raw/chittagong/gee"
STATIONS = {  # as in the earlier project's IMERG correction (17_rain_qm.py)
    "Chittagong": (22.250, 91.813), "Coxsbazar": (21.452, 91.964), "Feni": (23.033, 91.417),
    "Rangamati": (22.653, 92.175), "Ambaganctg": (22.350, 91.818), "Sitakunda": (22.617, 91.662),
    "Kutubdia": (21.817, 91.858), "Teknaf": (20.858, 92.298), "Hatiya": (22.367, 91.117), "Sandwip": (22.483, 91.433)}
LAYERS = ["terrain/dem", "terrain/slope", "terrain/aspect", "terrain/plan_curv", "terrain/prof_curv", "terrain/twi",
          "terrain/relief_100m", "terrain/hand", "terrain/dist_drainage", "terrain/tri", "terrain/spi", "terrain/tpi_150",
          "terrain/tpi_450", "terrain/tpi_1500", "terrain/windward", "terrain/sca", "fabdem", "glo30", "soil_depth",
          "ksat", "soil", "canopy", "imerg_annual_mm", "dist_roads", "dist_faults", "hansen", "buildings",
          "worldcover", "geology", "camp_frac"]
CATEGORICAL = {"worldcover", "geology"}


def hill():
    a, nd = read(HILL_MASK)
    return (a != nd) & (a > 0)


def layer_paths(smoke=False):
    out = [(k, I / f"{k}.tif") for k in LAYERS]
    if not smoke:
        out += [(f"gee/{Path(p).stem}", Path(p)) for p in sorted(glob.glob(str(GEE / "*_[12][0-9][0-9][0-9].tif")))]
    return out[:4] if smoke else out


def rng(key, band):
    k = key.split("/")
    if k[0] == "gee":
        prod = k[1].rsplit("_", 1)[0]
        return R["ranges"].get(f"gee/{prod}/{band}") or R["ranges"].get(f"gee/{prod}")
    return R["ranges"].get(f"{key}/{band}") or R["ranges"].get(key)


def check_layers(m, L, smoke=False):
    rows, bad_grid = [], []
    for key, p in layer_paths(smoke):
        with rasterio.open(p) as s:
            on = (s.crs.to_string() == GRID["crs"] and s.shape == (GRID["height"], GRID["width"])
                  and np.allclose(tuple(s.transform)[:6], GRID["transform"][:6]))
            if not on:
                bad_grid.append(key)
            for b in range(1, s.count + 1):
                name = s.descriptions[b - 1] or key.split("/")[-1]
                a = s.read(b)[m].astype("float64")
                valid = a != s.nodata if s.nodata is not None else np.isfinite(a)
                v = a[valid]
                row = {"layer": key, "band": name, "on_grid": on, "hill_cells": int(m.sum()),
                       "hill_valid_frac": round(valid.mean(), 4)}
                lim = rng(key, name)
                lim = [float(x) for x in lim] if lim else None
                if lim:
                    row |= {"range_min": lim[0], "range_max": lim[1], "out_of_range": int(((v < lim[0]) | (v > lim[1])).sum())}
                if key not in CATEGORICAL and v.size:
                    med = np.median(v)
                    mad = 1.4826 * np.median(np.abs(v - med))
                    z = np.abs(v - med) / mad if mad > 0 else np.zeros_like(v)
                    row |= {"median": round(float(med), 4), "robust_sd": round(float(mad), 4),
                            "n_z_gt_6": int((z > R["outliers"]["robust_sd_inspect"]).sum()),
                            "p001": round(float(np.quantile(v, 0.001)), 4), "p999": round(float(np.quantile(v, 0.999)), 4)}
                rows.append(row)
        print(f"  {key}: {s.count} band(s){'' if on else '  OFF GRID'}")
    q = pd.DataFrame(rows)
    nb = len(q)
    L.add("one 30 m grid", "all layers", len(layer_paths(smoke)), len(layer_paths(smoke)) - len(bad_grid),
          "CRS EPSG:32646, 30 m, project transform and shape" + (f"; off grid: {bad_grid}" if bad_grid else ""))
    oor = q.get("out_of_range", pd.Series(dtype=float)).fillna(0)
    L.add("physical ranges", "all layers", nb, int((oor == 0).sum()),
          f"{int(oor.sum())} hill cells outside range in {int((oor > 0).sum())} bands -> set missing in S06")
    z = q.get("n_z_gt_6", pd.Series(dtype=float)).fillna(0)
    L.add("robust outliers", "all layers", nb, nb, f"{int(z.sum())} hill cells > 6 robust SD in {int((z > 0).sum())} bands: "
          "inspected (raster_qc.csv), not deleted")
    cov = q[q.layer.str.startswith("gee/")].hill_valid_frac
    if len(cov):
        L.add("satellite masks", "gee composites", len(cov), int((cov >= 0.999).sum()),
              f"cloud/shadow masked before compositing (S2 Cloud Score+ >= 0.6, Landsat QA bits 1,3,4,5); "
              f"S1 incidence 31-45 deg; hill-cell coverage min {cov.min():.4f}")
    return q


def dem_flag(m, L):
    fab, nd = read(I / "fabdem.tif")
    glo, nd2 = read(I / "glo30.tif")
    ok = (fab != nd) & (glo != nd2)
    flag = ok & (np.abs(fab - glo) > R["terrain"]["dem_disagreement_flag_m"])
    write(INTERIM / "dem_flag.tif", flag.astype("uint8"))
    L.add("DEM disagreement flag", "fabdem vs glo30", int((ok & m).sum()), int((ok & m).sum()),
          f"{int((flag & m).sum())} hill cells ({(flag & m).sum() / max((ok & m).sum(), 1):.2%}) differ > 20 m: flagged, kept")


def s1_mask(m, L):
    """Layover where the slope component towards the sensor exceeds the incidence angle; shadow where the component
    away from it exceeds 90 deg - incidence. East-looking (ascending) and west-looking (descending) passes both enter
    the annual median, so a cell bad for either is masked."""
    slope, nd = read(I / "terrain/slope.tif")
    asp, _ = read(I / "terrain/aspect.tif")
    lo, hi = R["s1_geometry"]["incidence_deg"]
    s, a = np.radians(slope), np.radians(asp)
    ts = np.tan(s)
    bad = np.zeros(slope.shape, bool)
    for look_az in (90.0, 270.0):  # direction the radar looks (towards ground)
        # slope facing the sensor has aspect opposite to the look direction
        comp = np.degrees(np.arctan(ts * np.cos(a - np.radians(look_az + 180))))
        bad |= (comp > lo) | (-comp > 90 - hi)
    bad &= slope != nd
    write(INTERIM / "s1_layover_shadow.tif", bad.astype("uint8"))
    L.add("S1 layover / shadow", "gee s1", int(m.sum()), int((m & ~bad).sum()),
          f"{int((bad & m).sum())} hill cells in layover or shadow for an east- or west-looking pass -> S1 set missing in S06")


def gauge_qc(L):
    g = R["gauge_qc"]
    ds = xr.open_dataset(I / "rain/imerg_daily_qm.nc")["precip"]
    series = {}
    for n in STATIONS:
        f = E / f"raw/bmd_mendeley/{n}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        series[n] = pd.Series(d.Rainfall.values, index=pd.to_datetime(d[["Year", "Month", "Day"]]))
    df = pd.DataFrame(series)
    n_in = int(df.notna().sum().sum())
    imp = (df < g["impossible_mm"][0]) | (df > g["impossible_mm"][1])
    rows = []
    for n, (la, lo) in STATIONS.items():
        if n not in df:
            continue
        d = {k: np.hypot(v[0] - la, (v[1] - lo) * np.cos(np.radians(la))) for k, v in STATIONS.items() if k != n and k in df}
        near = sorted(d, key=d.get)[:g["neighbour"]["neighbours"]]
        im = ds.sel(lat=la, lon=lo, method="nearest").to_series().reindex(df.index)
        flag = ((df[n] >= g["neighbour"]["value_mm"]) & (df[near].max(axis=1) < g["neighbour"]["neighbour_max_mm"])
                & (im < g["neighbour"]["imerg_max_mm"]))
        for t in df.index[flag]:
            rows.append({"station": n, "date": t.date(), "gauge_mm": df.at[t, n], "neighbour_max_mm": df.loc[t, near].max(),
                         "imerg_mm": round(float(im[t]), 1), "rule": "neighbour disagreement"})
    for t, n in zip(*np.nonzero(imp.to_numpy())):
        rows.append({"station": df.columns[n], "date": df.index[t].date(), "gauge_mm": df.iat[t, n], "rule": "impossible value"})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "gauge_qc_flags.csv", index=False)
    L.add("gauge QC", "BMD stations", n_in, n_in - len(out),
          f"{int(imp.sum().sum())} impossible values, {int((out.rule == 'neighbour disagreement').sum()) if len(out) else 0} "
          "neighbour disagreements (>= 150 mm, 3 nearest < 10 mm, IMERG < 10 mm); listed in gauge_qc_flags.csv")
    return out


def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", width=GRID["width"], height=GRID["height"], count=1, dtype=a.dtype, crs=GRID["crs"],
                transform=rasterio.Affine(*GRID["transform"][:6]), compress="deflate", tiled=True,
                blockxsize=512, blockysize=512, nodata=255)
    with rasterio.open(path, "w", **prof) as d:
        d.write(a, 1)


def main(smoke=False):
    L = Ledger("rasters")
    m = hill()
    q = check_layers(m, L, smoke)
    if smoke:
        print(q.head().to_string())
        return
    dem_flag(m, L)
    s1_mask(m, L)
    gauge_qc(L)
    q.to_csv(TABLES / "raster_qc.csv", index=False)
    L.write()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args().smoke)
