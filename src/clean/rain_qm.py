"""S05: gauge-corrected IMERG daily rainfall, after gauge QC (framework: "Gauge records with impossible values or that
disagree sharply with their neighbours are removed before IMERG is quantile-mapped to them").

Method as in the earlier project (code/17_rain_qm.py): per station, empirical quantile pairs of IMERG (the cell holding
the gauge) and gauge daily rainfall, May-October 2001-2023, constant ratio above the top pair; each IMERG cell takes
the inverse-distance-weighted average of the 3 nearest stations' curves. Seasons with > 15 % of days in 10-day zero
runs are excluded (missing days are stored as 0). New here: the records in results/tables/gauge_qc_flags.csv
(src/clean/rasters.py) are removed first.

Writes data/interim/rain/imerg_daily_qm.nc and results/tables/rain_qm_change.csv (P99 per station vs the earlier file).

  python -m src.clean.rain_qm [--smoke]
"""
import argparse

import numpy as np
import pandas as pd
import xarray as xr

from src.clean.common import E, ROOT, TABLES, Ledger
from src.clean.rasters import STATIONS

RAIN_IN = E / "interim/rain"
OUT = ROOT / "data/interim/rain/imerg_daily_qm.nc"
QS = np.r_[np.linspace(0, 0.95, 96), np.linspace(0.951, 0.999, 49)]
WET = list(range(5, 11))


def gauge(name, flags):
    d = pd.read_csv(E / f"raw/bmd_mendeley/{name}.csv")
    s = pd.Series(d.Rainfall.values, index=pd.to_datetime(d[["Year", "Month", "Day"]])).loc["2001":"2023"]
    bad = pd.to_datetime(flags.loc[flags.station == name, "date"])
    s = s.drop(index=s.index.intersection(bad))
    s = s[s.index.month.isin(WET)]
    z = (s == 0).astype(int)
    run = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
    bad_years = (run >= 10).groupby(s.index.year).mean()
    return s[~s.index.year.isin(bad_years[bad_years > 0.15].index)]


def transfer(x, y):
    return np.maximum.accumulate(np.quantile(x, QS)), np.maximum.accumulate(np.quantile(y, QS))


def apply(v, x, y):
    v = np.asarray(v, float)
    out = np.interp(v, x, y)
    top = v > x[-1]
    out[top] = y[-1] * v[top] / max(x[-1], 1e-6)
    return out


def main(smoke=False):
    flags = pd.read_csv(TABLES / "gauge_qc_flags.csv")
    files = sorted(str(p) for p in RAIN_IN.glob("imerg_daily_[0-9]*.nc"))
    ds = xr.open_mfdataset(files[:3] if smoke else files, combine="by_coords").load()
    P = ds.precip
    curves = {}
    for n, (la, lo) in STATIONS.items():
        g = gauge(n, flags)
        im = P.sel(lat=la, lon=lo, method="nearest").to_series()
        im = im[im.index.isin(g.index)]
        if smoke and (len(im) == 0 or len(g) == 0):
            continue
        curves[n] = transfer(im.values, g.values)
    corr = np.empty_like(P.values)
    for j, la in enumerate(P.lat.values):
        for i, lo in enumerate(P.lon.values):
            d = {k: np.hypot(v[0] - la, (v[1] - lo) * np.cos(np.radians(la))) for k, v in STATIONS.items() if k in curves}
            near = sorted(d, key=d.get)[:3]
            w = np.array([1 / max(d[k], 0.01) for k in near])
            w /= w.sum()
            corr[:, j, i] = sum(wi * apply(P.values[:, j, i], *curves[k]) for wi, k in zip(w, near))
    if smoke:
        print("rain_qm smoke ok:", corr.shape, f"{len(curves)} station curves")
        return
    out = ds.copy()
    out["precip_qm"] = (P.dims, corr.astype("float32"))
    out.precip_qm.attrs = {"units": "mm/day", "method": "empirical QM to QC'd BMD gauges (May-Oct 2001-2023), IDW of 3 nearest"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(OUT)
    old = xr.open_dataset(RAIN_IN / "imerg_daily_qm.nc").precip_qm
    rows = []
    for n, (la, lo) in STATIONS.items():
        a = old.sel(lat=la, lon=lo, method="nearest").sel(time=slice("2001", "2025")).values
        b = out.precip_qm.sel(lat=la, lon=lo, method="nearest").sel(time=slice("2001", "2025")).values
        rows.append({"station": n, "p99_earlier": round(float(np.quantile(a, .99)), 1), "p99_qc": round(float(np.quantile(b, .99)), 1),
                     "max_abs_diff_mm": round(float(np.abs(a - b).max()), 1)})
    t = pd.DataFrame(rows)
    t.to_csv(TABLES / "rain_qm_change.csv", index=False)
    L = Ledger("rain")
    L.add("IMERG quantile mapping", "BMD stations", len(STATIONS), len(curves),
          f"IMERG re-mapped to the gauges without the {len(flags)} QC-flagged records; station P99 change "
          f"<= {(t.p99_earlier - t.p99_qc).abs().max():.1f} mm (rain_qm_change.csv)")
    L.write()
    print(t.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args().smoke)
