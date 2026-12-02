"""S05: clean the Chittagong landslide inventories (framework "Data cleaning and quality control", steps 1-7).

Sources: Rabby and Li 2020 (730 points), NASA Global Landslide Catalog (62), NASA open inventory of 6 Aug 2023
(1,811 PlanetScope points), news and situation reports (213 events, place names only) and the Sentinel-2 scar
candidates of June 2017 (1,612 polygons). The scar candidates are change-detection output that was never checked
on imagery (jhum clearings pass the same rules), so they are carried as validation data, not labels (README, S05).

Roles after cleaning:
  static        location within 250 m: labels slope-unit nodes (Rabby and Li; NASA 2023 is the forward-test set)
  district_day  location coarser than 250 m or none: the date labels a district-day only
Writes data/processed/inventory_clean.gpkg (kept records), data/processed/inventory_dropped.csv (dropped, with the
step) and the inventory rows of results/tables/cleaning_ledger.csv.

  python -m src.clean.inventory [--smoke] [--no-ee]
"""
import argparse
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from src.clean.common import CFG, E, GRID, ROOT, Ledger, cell_xy, read, rowcol

C = CFG["inventory"]
CRS = GRID["crs"]
NASA23 = ROOT / "data/raw/chittagong/nasa_open_2023/extracted/nasa_coolr_new_events/nasa_coolr_new_events.gdb"
OTHER_TRIGGER = re.compile(r"cut|farm|jhum|construct|load|mining|mine|pipe|other", re.I)
COLS = ["rec_id", "source", "district", "date", "date_precision", "year", "location_accuracy_m", "geometry_type",
        "other_trigger", "role", "geometry"]
ORDER = {"nasa_open_2023": 0, "rabby_li_2020": 1, "nasa_glc": 2, "news_reports": 3}  # tie-break after accuracy


def districts():
    d = gpd.read_file(E / "processed/domains.gpkg").to_crs(CRS)
    return d[["district", "geometry"]]


def harmonise(smoke=False):
    """Step 1: one schema for every source."""
    dom = districts()
    out = []

    r = gpd.read_file(E / "raw/inventory/rabby_li.gpkg").to_crs(CRS)
    yr = pd.to_numeric(r.rl_date.astype(str).str.extract(r"((?:19|20)\d\d)")[0], errors="coerce")
    out.append(gpd.GeoDataFrame({
        "rec_id": "RL" + r.OBJECTID.astype(str), "source": "rabby_li_2020", "district": r.district,
        "date": pd.to_datetime(r.date).dt.normalize(),
        "date_precision": r.date_cert.map({"day_reported": "day", "year": "year"}).fillna("unknown"),
        "year": pd.to_datetime(r.date).dt.year.fillna(yr),
        "location_accuracy_m": 50.0,  # Google Earth / field positions, no per-record method (assumed)
        "geometry_type": "point", "other_trigger": r.Triggers_.fillna("").str.contains(OTHER_TRIGGER),
        "geometry": r.geometry}, crs=CRS))

    g = gpd.read_file(E / "raw/inventory/glc.gpkg").to_crs(CRS)
    acc = g.location_a.str.extract(r"(\d+)km")[0].astype(float) * 1000
    out.append(gpd.GeoDataFrame({
        "rec_id": "GLC" + g.index.astype(str), "source": "nasa_glc", "district": g.district,
        "date": pd.to_datetime(g.date).dt.normalize(), "date_precision": "day", "year": pd.to_datetime(g.date).dt.year,
        "location_accuracy_m": acc.fillna(np.inf), "geometry_type": "point",
        "other_trigger": g.landslid_1.fillna("").str.contains(OTHER_TRIGGER), "geometry": g.geometry}, crs=CRS))

    n = gpd.read_file(NASA23)
    n = n[n.ctry_name.str.contains("Bangla", na=False)].to_crs(CRS).reset_index(drop=True)
    j = gpd.sjoin(n[["geometry"]], dom, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    out.append(gpd.GeoDataFrame({
        "rec_id": "N23_" + n.ev_id.astype(str), "source": "nasa_open_2023", "district": j.district.values,
        "date": pd.to_datetime(n.ev_date.astype(str).str[:10]), "date_precision": "day", "year": 2023,
        "location_accuracy_m": 10.0,  # manual PlanetScope (3 m) mapping; one 10 m Sentinel-2 pixel assumed
        "geometry_type": "point", "other_trigger": n.ls_trig.fillna("").str.contains(OTHER_TRIGGER),
        "geometry": n.geometry}, crs=CRS))

    w = pd.read_csv(E / "processed/news_events_merged.csv")
    out.append(gpd.GeoDataFrame({
        "rec_id": "NEWS" + w.index.astype(str), "source": "news_reports", "district": w.district,
        "date": pd.to_datetime(w.event_date), "date_precision": "day", "year": pd.to_datetime(w.event_date).dt.year,
        "location_accuracy_m": np.inf, "geometry_type": "place_name",
        "other_trigger": w.causes.fillna("").str.contains(r"hillcut|other") & ~w.causes.fillna("").str.contains("rain"),
        "geometry": None, "place": w.upazila.fillna("") + "; " + w.places.fillna("")}, crs=CRS))

    s = gpd.read_file(E / "processed/s2_scars_2017_06.gpkg").to_crs(CRS)
    s = s[s.cand == 1].reset_index(drop=True) if "cand" in s else s
    out.append(gpd.GeoDataFrame({
        "rec_id": "S2C" + s.index.astype(str), "source": "sentinel2_scars", "district": None,
        "date": pd.NaT, "date_precision": "season", "year": 2017, "location_accuracy_m": 10.0,
        "geometry_type": "polygon", "other_trigger": False, "geometry": s.geometry}, crs=CRS))

    inv = pd.concat(out, ignore_index=True)
    inv["role"] = "static"
    if smoke:
        inv = inv.groupby("source", group_keys=False).head(40).reset_index(drop=True)
    return gpd.GeoDataFrame(inv, crs=CRS)


def dedup(inv):
    """Step 2: within 30 m and 3 days (year-only records: same year), or the same place and day; keep best accuracy."""
    d = C["dedup"]
    pts = inv[inv.geometry.notna() & (inv.source != "sentinel2_scars")].copy()
    rank = pts.location_accuracy_m.to_numpy() * 10 + pts.source.map(ORDER).to_numpy()
    pts = pts.iloc[np.argsort(rank, kind="stable")]
    xy = np.c_[pts.geometry.centroid.x, pts.geometry.centroid.y]
    dates, years, prec = pts.date.to_numpy(), pts.year.to_numpy(), pts.date_precision.to_numpy()
    gone, upd = set(), {}
    for a in range(len(pts)):
        if a in gone:
            continue
        near = np.flatnonzero(np.hypot(*(xy[a + 1:] - xy[a]).T) <= d["distance_m"]) + a + 1
        for b in near:
            if b in gone:
                continue
            if prec[a] == "day" and prec[b] == "day":
                same = abs((dates[a] - dates[b]) / np.timedelta64(1, "D")) <= d["days"]
            else:  # at least one year-only / unknown record
                same = (pd.isna(years[a]) and pd.isna(years[b])) or years[a] == years[b]
            if same:
                gone.add(b)
                if prec[a] != "day" and prec[b] == "day":  # keep the better date with the better location
                    upd[pts.index[a]] = (dates[b], "day")
    for i, (dt, p) in upd.items():
        inv.loc[i, ["date", "date_precision"]] = [dt, p]
    drop_idx = set(pts.index[sorted(gone)])
    # same place and day: a news event naming a place that a GLC report of the same district and day names
    glc = inv[inv.source == "nasa_glc"]
    glc_txt = gpd.read_file(E / "raw/inventory/glc.gpkg")[["location_d", "event_titl", "event_desc"]].fillna("")
    glc_txt = (glc_txt.location_d + " " + glc_txt.event_titl + " " + glc_txt.event_desc).str.lower()
    for i, r in inv[inv.source == "news_reports"].iterrows():
        cand = glc[(glc.district == r.district) & (glc.date == r.date)]
        places = [p.strip().lower() for p in re.split(r"[;,]", r.get("place", "")) if len(p.strip()) > 3]
        for k in cand.index:
            if any(p in glc_txt.iloc[int(inv.loc[k, "rec_id"][3:])] for p in places):
                drop_idx.add(i)
                break
    return inv.drop(index=sorted(drop_idx)), inv.loc[sorted(drop_idx)]


def screen(inv):
    """Step 3: > 250 m -> district-day only; points on < 5 deg or water -> steepest cell within accuracy, <= 60 m."""
    c = C["location"]
    coarse = inv.geometry.isna() | (inv.location_accuracy_m > c["max_uncertainty_static_m"])
    inv.loc[coarse & (inv.source != "sentinel2_scars"), "role"] = "district_day"
    slope, snd = read(E / "interim/terrain/slope.tif")
    wc, _ = read(E / "interim/worldcover.tif")
    ok = (slope != snd) & (slope >= c["min_slope_deg"]) & (wc != 80)
    pts = inv[(inv.role == "static") & (inv.geometry_type == "point")]
    r, cc = rowcol(pts.geometry.x, pts.geometry.y)
    inside = (r >= 0) & (r < GRID["height"]) & (cc >= 0) & (cc < GRID["width"])
    moved, dropped = [], []
    for k, (i, ri, ci) in enumerate(zip(pts.index, r, cc)):
        if not inside[k]:
            continue  # outside the grid: removed by the clip step
        if ok[ri, ci]:
            continue
        rad = min(inv.at[i, "location_accuracy_m"], c["max_move_m"])
        n = int(np.ceil(rad / GRID["res"]))
        r0, c0 = max(ri - n, 0), max(ci - n, 0)
        win_ok = ok[r0:ri + n + 1, c0:ci + n + 1]
        rr, ccw = np.mgrid[r0:r0 + win_ok.shape[0], c0:c0 + win_ok.shape[1]]
        cx, cy = cell_xy(rr, ccw)  # distance from the point to the nearest edge of each cell
        h = GRID["res"] / 2
        px, py = inv.at[i, "geometry"].x, inv.at[i, "geometry"].y
        dist = np.hypot(np.maximum(np.abs(px - cx) - h, 0), np.maximum(np.abs(py - cy) - h, 0))
        cand = win_ok & (dist <= rad + 1e-6) & ~((rr == ri) & (ccw == ci))
        if cand.any():
            s = np.where(cand, slope[r0:r0 + win_ok.shape[0], c0:c0 + win_ok.shape[1]], -1)
            br, bc = np.unravel_index(np.argmax(s), s.shape)
            x, y = cell_xy(rr[br, bc], ccw[br, bc])
            inv.at[i, "geometry"] = gpd.points_from_xy([x], [y])[0]
            moved.append(i)
        else:
            dropped.append(i)
    inv["moved_m"] = 0.0
    return inv.drop(index=dropped), inv.loc[dropped], moved, int(coarse.sum())


def polygons(inv):
    """Step 4: polygons -> highest-elevation 30 m cell; polygons < 5 cells at 10 m (500 m2) are jitter."""
    pol = inv[inv.geometry_type == "polygon"]
    small = pol.index[pol.geometry.area < C["one_point_per_failure"]["min_polygon_cells_10m"] * 100]
    keep = pol.drop(index=small)
    dem, nd = read(E / "interim/terrain/dem.tif")
    for i, geom in keep.geometry.items():
        x0, y0, x1, y1 = geom.bounds
        r1, c0 = rowcol(x0, y0)
        r0, c1 = rowcol(x1, y1)
        rr, cc = np.mgrid[max(r0, 0):min(r1, GRID["height"] - 1) + 1, max(c0, 0):min(c1, GRID["width"] - 1) + 1]
        xs, ys = cell_xy(rr.ravel(), cc.ravel())
        inside = gpd.GeoSeries(gpd.points_from_xy(xs, ys)).within(geom).to_numpy()
        if not inside.any():  # polygon smaller than a 30 m cell: the cell under its centroid
            r_, c_ = rowcol(geom.centroid.x, geom.centroid.y)
            rr_, cc_ = np.array([r_]), np.array([c_])
        else:
            rr_, cc_ = rr.ravel()[inside], cc.ravel()[inside]
        z = dem[rr_, cc_]
        z = np.where(z == nd, -np.inf, z)
        k = int(np.argmax(z))
        x, y = cell_xy(rr_[k], cc_[k])
        inv.at[i, "geometry"] = gpd.points_from_xy([x], [y])[0]
    inv.loc[keep.index, "geometry_type"] = "polygon_top"
    return inv.drop(index=small), inv.loc[small], len(pol)


def check_dates(inv):
    """Step 5: < 2 mm in the 7 days ending on the day (IMERG, gauge-corrected) -> keep only if another trigger named."""
    c = C["date_check"]
    ds = xr.open_dataset(ROOT / "data/interim/rain/imerg_daily_qm.nc")["precip_qm"]  # after gauge QC (src/clean/rain_qm.py)
    r7 = ds.rolling(time=7, min_periods=7).sum()
    t0, t1 = pd.Timestamp(ds.time.values[0]) + pd.Timedelta(days=6), pd.Timestamp(ds.time.values[-1])
    dom = districts()
    lonlat = gpd.GeoSeries(inv.geometry, crs=CRS).to_crs(4326)
    rain = pd.Series(np.nan, index=inv.index)
    day = inv[(inv.date_precision == "day") & inv.date.between(t0, t1)]
    for i, rec in day.iterrows():
        if rec.geometry is not None and not rec.geometry.is_empty:
            p = lonlat.loc[i]
            rain[i] = float(r7.sel(time=rec.date).sel(lat=p.y, lon=p.x, method="nearest"))
        elif isinstance(rec.district, str):  # place-name records: the wettest cell of the district
            b = dom[dom.district == rec.district].to_crs(4326).total_bounds
            sub = r7.sel(time=rec.date, lon=slice(b[0] - .05, b[2] + .05), lat=slice(b[3] + .05, b[1] - .05))
            rain[i] = float(sub.max())
    inv["rain7_mm"] = rain
    dry = rain < c["min_rain_7d_mm"]
    bad = inv.index[dry & ~inv.other_trigger.astype(bool)]
    return inv.drop(index=bad), inv.loc[bad], int(dry.sum()), int(len(day))


def check_scars(inv, use_ee=True):
    """Step 6: records after 2015 with a location: Sentinel-2 NDVI drop between clear windows around the monsoon.
    Unconfirmed records are kept and flagged (robustness check 8 drops them)."""
    c = C["scar_check"]
    inv["scar_dndvi"] = np.nan
    inv["scar_unconfirmed"] = False
    sel = inv[(inv.year > c["after_year"]) & (inv.role == "static") & (inv.source != "sentinel2_scars")]
    if not use_ee or sel.empty:
        return inv, len(sel), 0
    import ee
    ee.Initialize(project="ee-arsenicbd")
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def ndvi(a, b, region):
        col = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(region).filterDate(a, b)
               .linkCollection(cs, ["cs"]).map(lambda i: i.updateMask(i.select("cs").gte(c["cloud_score_min"]))
                                              .normalizedDifference(["B8", "B4"])))
        return col.median()

    ll = gpd.GeoSeries(sel.geometry, crs=CRS).to_crs(4326)
    for y, grp in sel.groupby("year"):
        y = int(y)
        feats = [ee.Feature(ee.Geometry.Point([ll[i].x, ll[i].y]).buffer(c["radius_m"]), {"i": int(i)}) for i in grp.index]
        fc = ee.FeatureCollection(feats)
        region = fc.geometry().bounds()
        win = lambda w: [f"{y + o}-{md}" for o, md in w]
        d = ndvi(*win(c["post"]), region).subtract(ndvi(*win(c["pre"]), region))
        res = []
        for k in range(0, len(feats), 500):
            sub = ee.FeatureCollection(feats[k:k + 500])
            res += d.rename("d").reduceRegions(sub, ee.Reducer.min(), 10).getInfo()["features"]
        for f in res:
            v = f["properties"].get("min")
            inv.at[f["properties"]["i"], "scar_dndvi"] = np.nan if v is None else v
        print(f"  scar check {y}: {len(grp)} records")
    tested = inv.index.isin(sel.index)
    inv.loc[tested, "scar_unconfirmed"] = ~(inv.loc[tested, "scar_dndvi"] <= -c["ndvi_drop_min"])
    return inv, len(sel), int(inv.loc[tested, "scar_unconfirmed"].sum())


def clip(inv):
    """Step 7: outside the five districts, or built-up flat land."""
    dom = districts()
    has = inv.geometry.notna()
    within = pd.Series(True, index=inv.index)
    j = gpd.sjoin(inv.loc[has, ["geometry"]], dom, how="left", predicate="within")
    j = j[~j.index.duplicated()]
    within.loc[has] = j.district.notna().to_numpy()
    within.loc[inv.role == "district_day"] = True  # coarse records: judged by the district they name
    inv.loc[has & inv.district.isna(), "district"] = j.district.to_numpy()[inv.loc[has, "district"].isna().to_numpy()]
    within &= inv.district.isin(dom.district)  # place-name records: district named in the five
    slope, snd = read(E / "interim/terrain/slope.tif")
    wc, _ = read(E / "interim/worldcover.tif")
    built = pd.Series(False, index=inv.index)
    pts = inv[has & within & (inv.role != "district_day")]
    r, c = rowcol(pts.geometry.x, pts.geometry.y)
    built.loc[pts.index] = (wc[r, c] == 50) & (slope[r, c] < C["location"]["min_slope_deg"])
    bad = inv.index[~within | built]
    return inv.drop(index=bad), inv.loc[bad], int((~within).sum()), int(built.sum())


def main(smoke=False, use_ee=True):
    L = Ledger("inventory")
    inv = harmonise(smoke)
    dropped = []
    for s, g in inv.groupby("source", sort=False):
        L.add("1 harmonise", s, len(g), len(g), "one schema: location, date, date precision, accuracy, geometry, source")

    def per_source(step, before, after, why):
        for s in before.source.unique():
            L.add(step, s, (before.source == s).sum(), (after.source == s).sum(), why(s))

    b = inv.copy()
    inv, d = dedup(inv)
    dropped.append(d.assign(step="2 de-duplicate"))
    per_source("2 de-duplicate", b, inv, lambda s: "within 30 m and 3 days (year-only: same year), or same place and day; best accuracy kept")

    b = inv.copy()
    inv, d, moved, n_coarse = screen(inv)
    dropped.append(d.assign(step="3 screen locations"))
    mv = b.loc[moved].source.value_counts()
    co = b[(b.location_accuracy_m > C["location"]["max_uncertainty_static_m"]) | b.geometry.isna()].source.value_counts()
    per_source("3 screen locations", b, inv, lambda s: (
        f"{mv.get(s, 0)} moved to steepest cell within accuracy (<= 60 m); {co.get(s, 0)} with accuracy > 250 m kept "
        "for district-day labels only; dropped: < 5 deg or water with no qualifying cell"))

    b = inv.copy()
    inv, d, n_pol = polygons(inv)
    dropped.append(d.assign(step="4 one point per failure"))
    per_source("4 one point per failure", b[b.geometry_type == "polygon"], inv[inv.geometry_type == "polygon_top"],
               lambda s: "polygon -> highest-elevation cell; < 5 cells at 10 m (500 m2) dropped as jitter")

    b = inv.copy()
    inv, d, n_dry, n_day = check_dates(inv)
    dropped.append(d.assign(step="5 check dates"))
    dry = b[b.index.isin(inv.index) | b.index.isin(d.index)]
    per_source("5 check dates", b, inv, lambda s: (
        f"{int(((inv.source == s) & (inv.rain7_mm < 2)).sum())} dry (< 2 mm in 7 days, IMERG qm) kept for a named "
        "non-rain trigger; dropped: dry with no other trigger; undated or pre-2001 records not testable"))

    inv, n_tested, n_unconf = check_scars(inv, use_ee)
    tested = inv[inv.scar_dndvi.notna() | inv.scar_unconfirmed]
    for s in inv.source.unique():
        n = (inv.source == s).sum()
        t = ((inv.source == s) & inv.scar_dndvi.notna()).sum() + ((inv.source == s) & inv.scar_dndvi.isna() & inv.scar_unconfirmed).sum()
        u = ((inv.source == s) & inv.scar_unconfirmed).sum()
        L.add("6 check scars", s, n, n, f"{t} after 2015 tested (S2 NDVI drop >= 0.10 within 20 m); {u} unconfirmed, kept and flagged"
              if use_ee else "not run (--no-ee)")

    b = inv.copy()
    inv, d, n_out, n_built = clip(inv)
    dropped.append(d.assign(step="7 clip to domain"))
    per_source("7 clip to domain", b, inv, lambda s: "outside the five districts, or built-up (WorldCover 50) on < 5 deg")

    # label sets
    lab = inv[(inv.role == "static") & inv.source.isin(C["static_labels"]["sources"])]
    for s in ["rabby_li_2020", "nasa_open_2023"]:
        L.add("labels: static nodes", s, (inv.source == s).sum(), (lab.source == s).sum(),
              "training labels (Rabby and Li)" if s == "rabby_li_2020" else "2023 forward-test labels")
    s2 = (inv.source == "sentinel2_scars").sum()
    L.add("labels: static nodes", "sentinel2_scars", s2, 0, "change-detection candidates never checked on imagery: validation only")
    dd = inv[(inv.date_precision == "day") & inv.district.notna()]
    L.add("labels: district-day", "all", len(inv), len(dd[["district", "date"]].drop_duplicates()),
          f"{len(dd)} day-dated records -> distinct district-days")
    L.add("cleaned total", "rabby_li_2020", L.rows[0][4], (lab.source == "rabby_li_2020").sum(),
          "Rabby and Li records in -> cleaned static training points")
    L.add("cleaned total", "all", int(sum(L.rows[i][4] for i in range(5))), len(lab),
          f"static labelled points: {(lab.source == 'rabby_li_2020').sum()} Rabby and Li (training) + "
          f"{(lab.source == 'nasa_open_2023').sum()} NASA 2023 (forward test)")
    if smoke:
        print("smoke: ledger not written")
        return
    L.write()
    out = ROOT / "data/processed"
    inv.drop(columns=["place"], errors="ignore").to_file(out / "inventory_clean.gpkg", driver="GPKG")
    pd.concat(dropped).drop(columns="geometry").to_csv(out / "inventory_dropped.csv", index=False)
    print(f"kept {len(inv)}; static labels {len(lab)}; -> {out / 'inventory_clean.gpkg'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-ee", action="store_true")
    a = ap.parse_args()
    main(a.smoke, not (a.no_ee or a.smoke))
