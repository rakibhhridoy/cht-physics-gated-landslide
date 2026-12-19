"""S01: inventory every dataset named in the framework's Data sources tables (and the 16 baseline covariates)
against what is already on disk. Writes data/inventory.csv (dataset, region, role, status, path, note).

Status: on disk / to fetch / to compute / manual / not needed / excluded / deferred / unavailable.
Paths under R are the earlier project (read-only reuse; project rules "Data").
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data")

# (dataset, region, role, framework status, path relative to R or None, note)
ROWS = [
    # Landslide inventories and detection
    ("Chittagong Hilly Areas inventory (Rabby and Li 2020)", "chittagong", "static labels", "raw/inventory/rabby_li.gpkg", ""),
    ("NASA open inventory, 6 Aug 2023 (Vershel et al. 2025)", "chittagong", "2023 forward test labels", "NEW:data/raw/chittagong/nasa_open_2023/nasa_coolr_new_events.zip", "figshare 10.6084/m9.figshare.26972467"),
    ("NASA Global Landslide Catalog", "chittagong", "dated labels", "raw/inventory/glc.gpkg", ""),
    ("News and situation reports", "chittagong", "daily labels", "processed/news_events_merged.csv", "raw text in raw/news"),
    ("Chattogram Metropolitan Area inventory (2014)", "chittagong", "independent check (56 sites)", "processed/inventory_ctg_metro.gpkg", "digitised from UCL Discovery 1467165"),
    ("NASA August 2024 landslide points", "chittagong", "2024 holdout labels", "UNAVAILABLE:raw/inventory/nasa_2024/layer0.geojson", "server 404; 2.6 kB stub on disk; replaced by Sentinel-2 scar mapping"),
    ("Sentinel-2 L2A composites (scar mapping, monsoon NDVI)", "chittagong", "scars; NDVI", "interim/ndvi_monsoon.tif", "scars: processed/s2_scars_2017_06.gpkg; annual NDVI/NDMI/NBR to compute"),
    ("Landslide4Sense", "global", "detector pre-training for 2024 scars", "raw/landslide4sense", ""),
    ("PlanetScope NICFI basemaps", "chittagong", "-", "NOTNEEDED", "Google Earth confirms scars"),
    ("Camp / Kutupalong / Cox's Bazar Municipality / Khagrachhari / Biswas et al. 2026 inventories", "chittagong", "-", "EXCLUDED", "request-only"),
    # Terrain and hydrography
    ("FABDEM V1-2", "chittagong", "terrain, FoS slope, slope units", "interim/fabdem.tif", "derivatives in interim/terrain"),
    ("Copernicus GLO-30", "chittagong", "hill-cutting index; terrain check; check 9", "interim/glo30.tif", ""),
    ("SRTM v3 (Feb 2000)", "chittagong", "hill-cutting baseline", "interim/srtm.tif", ""),
    ("Slope units (r.slopeunits r0/r1/r2)", "chittagong", "graph nodes", "interim/slopeunits", "GRASS sparse bundle /Volumes/grassdata"),
    ("HAND", "chittagong", "segments", "interim/terrain/hand.tif", ""),
    ("Drainage network", "chittagong", "channel edges", "interim/terrain/streams.tif", ""),
    ("D-infinity flow (pointer, area)", "chittagong", "flow edges", "interim/terrain/dinf_pointer.tif", ""),
    ("HydroBASINS level 12", "chittagong", "catchment folds", "processed/hybas12.gpkg", ""),
    ("ICESat-2 ATL08", "chittagong", "slope bias check", "USED", "result only: 19.9 vs 24.5 deg on steepest 5% (code/33)"),
    ("Geomorpho90m", "global", "-", "NOTNEEDED", "derivatives from FABDEM"),
    ("MERIT Hydro", "global", "-", "NOTNEEDED", "channels from FABDEM"),
    # Geology, soils and strength
    ("USGS geology of South Asia (OF 97-470)", "chittagong", "formations", "interim/geology.tif", "raw/geology; legend interim/geology_legend.json"),
    ("Faults (USGS, GEM, Sitapahar, Dakhin Nhila)", "chittagong", "distance to faults", "processed/faults.gpkg", "raster interim/dist_faults.tif"),
    ("SoilGrids 2.0", "chittagong", "texture, bulk density, Ks class", "interim/soil.tif", ""),
    ("Regolith depth (Pelletier et al. 2016)", "global", "depth prior", "raw/pelletier", "interim/soil_depth.tif"),
    ("SoilKsatDB (Gupta et al. 2021)", "global", "Ks bounds", "raw/soilksatdb/sol_hydro.pnts_horizons.csv.gz", "framework says to fetch; already on disk; bounds in processed/ksat_bounds_by_texture.csv"),
    ("Strength priors (Santo 2024; Hossain 2025; Kamal 2022)", "chittagong", "c', phi', gamma priors", "processed/strength_table.csv", "partly built; formation tests still to find"),
    ("HiHydroSoil v2", "global", "check 9 conductivity alternative", "interim/ksat.tif", "framework: not needed for main run; used in check 9"),
    ("GLHYMPS 2.0", "global", "-", "NOTNEEDED", "on disk (raw/glhymps) but unused"),
    ("Geological Survey of Bangladesh maps", "chittagong", "-", "EXCLUDED", "request-only"),
    # Land cover, vegetation and human modification
    ("ESA WorldCover v200", "chittagong", "land cover", "interim/worldcover.tif", ""),
    ("Global Forest Change (Hansen)", "chittagong", "forest loss by year", "interim/hansen.tif", ""),
    ("Canopy height (ETH)", "chittagong", "root cohesion proxy", "interim/canopy.tif", ""),
    ("Sentinel-2 monsoon median NDVI", "chittagong", "NDVI", "interim/ndvi_monsoon.tif", ""),
    ("Sentinel-1 GRD annual VV, VH", "chittagong", "baseline covariates", "NEW:data/raw/chittagong/gee/s1_*.tif", "Earth Engine COPERNICUS/S1_GRD, 2015-2025 (S02)"),
    ("Landsat Collection 2 SR annual NDVI/NDMI/NBR", "chittagong", "baseline covariates before Sentinel-2", "NEW:data/raw/chittagong/gee/optical_*.tif", "Earth Engine; Landsat 2000-2016, Sentinel-2 2017-2025 (S02)"),
    ("OpenStreetMap roads and buildings (HOTOSM)", "chittagong", "road distance; gate", "raw/osm", "interim/dist_roads.tif"),
    ("Google Open Buildings v3", "chittagong", "building density; gate", "interim/buildings.tif", ""),
    ("Hill-cutting index (SRTM minus GLO-30)", "chittagong", "factor; gate", "interim/terrain/hillcut.tif", ""),
    ("Rohingya camp outlines (HDX)", "chittagong", "camp presence", "raw/camps", "interim/camp_frac.tif"),
    ("Administrative boundaries (OCHA COD-AB; GADM 4.1)", "chittagong", "aggregation", "raw/admin", "processed/domains.gpkg"),
    ("Dynamic World annual tree probability", "chittagong", "baseline covariate (2015 on)", "NEW:data/raw/chittagong/gee/dw_*.tif", "framework says in hand; fetched 2015-2025 (S02)"),
    ("Population (WorldPop, GHSL)", "global", "-", "NOTNEEDED", "on disk (interim/worldpop_2020.tif), unused"),
    # Rainfall, soil moisture and climate
    ("GPM IMERG V07 daily", "chittagong", "daily rain, ari7, design recharge", "interim/rain/imerg_daily_2026.nc", "2001-2026; QM version interim/rain/imerg_daily_qm.nc"),
    ("BMD station rainfall (Mendeley)", "chittagong", "bias correction", "raw/bmd_mendeley", ""),
    ("ERA5-Land daily soil moisture", "chittagong", "soil-moisture test", "interim/rain/era5l_sm_2026.nc", "sm1, sm2 daily 2001-2026"),
    ("ERA5-Land annual 2 m temperature", "chittagong", "baseline covariate", "NEW:data/raw/chittagong/gee/era5_*.tif", "Earth Engine ECMWF/ERA5_LAND monthly, 2000-2025 (S02)"),
    ("ERA5-Land annual top-layer soil water", "chittagong", "baseline covariate", "interim/rain/era5l_sm_2026.nc", "derive annual means from daily sm1"),
    ("South Asia bias-corrected CMIP6 (Mishra et al. 2020)", "chittagong", "climate scenarios", "raw/cmip6_mishra", ""),
    ("NEX-GDDP-CMIP6 (5 models)", "chittagong", "second scenario ensemble", "interim/cmip6", ""),
    ("GSMaP v8, CHIRPS v2.0, GFS 0.25", "global", "-", "NOTNEEDED", "IMERG and ERA5-Land cover them"),
    ("MSWEP v2.8; BMD WRF; SMAP", "global", "-", "EXCLUDED", "licence / request-only / coastal cells (SMAP only inside the LHASA run)"),
    # Benchmarks
    ("LHASA v2 nowcasts", "chittagong", "daily benchmark", "interim/lhasa", "own run 2015-2026; raw/lhasa"),
    ("NASA global landslide susceptibility", "global", "static benchmark", "raw/nasa_susceptibility/global-landslide-susceptibility-map-2-27-23.tif", ""),
    ("AlphaEarth Foundations embeddings", "chittagong", "embedding comparison", "DEFERRED", "interim/alphaearth_2017.tif and _2024.tif on disk"),
    # Taiwan (all deferred)
    ("ARDSWC annual landslide inventories 2017-2024", "taiwan", "labels", "DEFERRED", ""),
    ("Geological map of Taiwan (CGS)", "taiwan", "domain; formations", "DEFERRED", ""),
    ("Taiwan 20 m DEM (2024)", "taiwan", "terrain check", "DEFERRED", ""),
    ("CWA station rainfall (CODiS)", "taiwan", "IMERG correction", "DEFERRED", ""),
    ("Taiwan building footprints", "taiwan", "gate", "DEFERRED", ""),
    ("Sentinel-2 L2A July 2024 (Gaemi)", "taiwan", "dating polygons", "DEFERRED", ""),
    ("Strength tests, Western Foothills formations", "taiwan", "second-variant priors", "DEFERRED", ""),
    ("AlphaEarth embeddings 2017-2024 (Taiwan)", "taiwan", "embedding test", "DEFERRED", ""),
    ("Global stack clipped to Taiwan", "taiwan", "factor stack", "DEFERRED", ""),
    ("LHASA v2 and NASA susceptibility (Taiwan)", "taiwan", "benchmarks", "DEFERRED", ""),
    ("Fang et al. 2026 published embedding results", "taiwan", "literature comparison", "DEFERRED", ""),
]

# The 16 baseline covariates of Fang et al. (2026) (framework: "Baseline covariates")
BASELINE = [
    ("Elevation", "interim/fabdem.tif"),
    ("Slope", "interim/terrain/slope.tif"),
    ("Aspect sine and cosine", "interim/terrain/aspect.tif"),
    ("Plan curvature", "interim/terrain/plan_curv.tif"),
    ("Profile curvature", "interim/terrain/prof_curv.tif"),
    ("Local relief, 300 m window", "COMPUTE"),
    ("Topographic wetness index", "interim/terrain/twi.tif"),
    ("Air temperature 2 m, annual mean, year before", "NEW:data/raw/chittagong/gee/era5_*.tif"),
    ("Soil water top layer, annual mean, year before", "COMPUTE"),
    ("NDVI annual median, year before", "NEW:data/raw/chittagong/gee/optical_*.tif"),
    ("NDMI annual median, year before", "NEW:data/raw/chittagong/gee/optical_*.tif"),
    ("NBR annual median, year before", "NEW:data/raw/chittagong/gee/optical_*.tif"),
    ("VV backscatter annual median, year before", "NEW:data/raw/chittagong/gee/s1_*.tif"),
    ("VH backscatter annual median, year before", "NEW:data/raw/chittagong/gee/s1_*.tif"),
    ("Dynamic World tree probability annual mean, year before", "NEW:data/raw/chittagong/gee/dw_*.tif"),
]


def status_path(p):
    if p is None:
        return "to fetch", ""
    tags = {"NOTNEEDED": "not needed", "EXCLUDED": "excluded", "DEFERRED": "deferred", "USED": "on disk",
            "COMPUTE": "to compute"}
    if p in tags:
        return tags[p], ""
    if p.startswith("UNAVAILABLE:"):
        return "unavailable", str(R / p.split(":", 1)[1])
    if p.startswith("NEW:"):  # downloaded into this repo (S02)
        hits = sorted(q for q in ROOT.glob(p[4:]) if not q.name.startswith("._"))
        return ("on disk" if hits else "MISSING"), (str(hits[0].parent / p.rsplit("/", 1)[1]) if hits else p[4:]) + (f" ({len(hits)} files)" if len(hits) > 1 else "")
    full = R / p
    return ("on disk" if full.exists() else "MISSING"), str(full)


def main(smoke=False):
    out = ROOT / "data" / "inventory.csv"
    rows = []
    for name, region, role, p, note in ROWS:
        st, path = status_path(p)
        rows.append([name, region, role, st, path, note])
    for name, p in BASELINE:
        st, path = status_path(p)
        note = "derive from interim/terrain/dem.tif (earlier 100 m relief exists)" if name.startswith("Local relief") else ""
        if name.startswith("Soil water"):
            path, note = str(R / "interim/rain"), "annual means from daily ERA5-Land sm1 on disk"
        rows.append([f"Baseline covariate: {name}", "chittagong", "B1 baseline floor; candidate factor", st, path, note])
    missing = [r for r in rows if r[3] == "MISSING"]
    if not smoke:
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "region", "role", "status", "path", "note"])
            w.writerows(rows)
    from collections import Counter
    print(f"{len(rows)} rows ->", "(smoke, not written)" if smoke else out)
    print(dict(Counter(r[3] for r in rows)))
    for r in missing:
        print("MISSING:", r[0], r[4])
    return 1 if missing else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    raise SystemExit(main(ap.parse_args().smoke))
