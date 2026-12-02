"""S02: annual layers for the Fang et al. (2026) baseline covariates, Earth Engine, on the 30 m grid.

Calendar-year composites, one GeoTIFF per product and year in data/raw/chittagong/gee/:
  optical_<y>  NDVI, NDMI, NBR (x10000, int16), annual median of cloud- and shadow-masked surface reflectance:
               Landsat Collection 2 L2 (TM, ETM+, OLI, OLI-2) for 2000-2016, Sentinel-2 SR harmonised for 2017 on
               (framework: "Landsat before 2017"); Sentinel-2 masked with Cloud Score+ (cs >= 0.6).
  s1_<y>       VV, VH annual median backscatter (dB x100, int16), IW GRD, both orbits, incidence 31-45 deg (drops
               swath-edge noise); layover/shadow masking is a cleaning step (S05). 2015 on.
  dw_<y>       Dynamic World 'trees' probability, annual mean (x10000, int16). 2015 on.
  era5_<y>     ERA5-Land monthly aggregates -> annual mean 2 m temperature (degC) and top-layer volumetric soil
               water (m3/m3), float32, bilinear to the grid.
Years 2000-2025 (year before each landslide, 2001-2026). Elevation and aspect come from FABDEM on disk (S05).

  python -m src.fetch.baseline_covariates [--products optical s1 dw era5] [--years 2000 2025] [--smoke]
"""
import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np

from src.fetch.gee_grid import GRID, fetch

PROJECT = os.environ.get("EE_PROJECT", "ee-arsenicbd")


def region():
    # grid footprint in UTM 46N
    x0, y1 = GRID["xmin"], GRID["ymax"]
    x1, y0 = x0 + GRID["width"] * GRID["res"], y1 - GRID["height"] * GRID["res"]
    return ee.Geometry.Rectangle([x0, y0, x1, y1], ee.Projection(GRID["crs"]), False)


def landsat(year, geom):
    def prep(img, red, nir, sw1, sw2):
        qa = img.select("QA_PIXEL")
        # bits: 1 dilated cloud, 3 cloud, 4 cloud shadow, 5 snow
        mask = qa.bitwiseAnd(int("111010", 2)).eq(0)
        sr = img.select([red, nir, sw1, sw2], ["red", "nir", "sw1", "sw2"]).multiply(0.0000275).add(-0.2)
        return sr.updateMask(mask)
    cols = [("LANDSAT/LT05/C02/T1_L2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"),
            ("LANDSAT/LE07/C02/T1_L2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"),
            ("LANDSAT/LC08/C02/T1_L2", "SR_B4", "SR_B5", "SR_B6", "SR_B7"),
            ("LANDSAT/LC09/C02/T1_L2", "SR_B4", "SR_B5", "SR_B6", "SR_B7")]
    merged = None
    for cid, *b in cols:
        c = (ee.ImageCollection(cid).filterBounds(geom).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
             .map(lambda i, b=b: prep(i, *b)))
        merged = c if merged is None else merged.merge(c)
    return merged.median()


def sentinel2(year, geom):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    c = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom)
         .filterDate(f"{year}-01-01", f"{year + 1}-01-01").linkCollection(cs, ["cs"])
         .map(lambda i: i.updateMask(i.select("cs").gte(0.6))
              .select(["B4", "B8", "B11", "B12"], ["red", "nir", "sw1", "sw2"]).divide(10000)))
    return c.median()


def optical(year, geom):
    m = landsat(year, geom) if year < 2017 else sentinel2(year, geom)
    nd = lambda a, b: m.normalizedDifference([a, b])
    img = ee.Image.cat(nd("nir", "red").rename("ndvi"), nd("nir", "sw1").rename("ndmi"), nd("nir", "sw2").rename("nbr"))
    return img.multiply(10000).round().toInt16()


def s1(year, geom):
    c = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(geom).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
         .filter(ee.Filter.eq("instrumentMode", "IW"))
         .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
         .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
         .map(lambda i: i.updateMask(i.select("angle").gt(31).And(i.select("angle").lt(45))).select(["VV", "VH"])))
    return c.median().multiply(100).round().toInt16().rename(["vv", "vh"])


def dw(year, geom):
    c = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(geom).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    return c.select("trees").mean().multiply(10000).round().toInt16().rename("dw_trees")


def era5(year, geom):
    c = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    proj = c.first().projection()
    img = ee.Image.cat(c.select("temperature_2m").mean().subtract(273.15).rename("t2m"),
                       c.select("volumetric_soil_water_layer_1").mean().rename("swvl1"))
    return img.setDefaultProjection(proj)


PRODUCTS = {  # name: (builder, first year, dtype, nodata)
    "optical": (optical, 2000, "int16", -32768),
    "s1": (s1, 2015, "int16", -32768),
    "dw": (dw, 2015, "int16", -32768),
    "era5": (era5, 2000, "float32", -9999),
}


ASSET = f"projects/{PROJECT}/assets/lhybrid"


def export(product, year):
    """Server-side batch export to an Earth Engine asset (much faster than per-tile computePixels for composites)."""
    build, y0, dtype, nodata = PRODUCTS[product]
    img = build(year, region())
    # bilinear for continuous layers (framework: one grid); ERA5 keeps its native projection as the source
    img = (img if product == "era5" else img.setDefaultProjection(ee.Projection(GRID["crs"]).atScale(30))).resample("bilinear")
    t = ee.batch.Export.image.toAsset(image=img, description=f"lhybrid_{product}_{year}",
                                      assetId=f"{ASSET}/{product}_{year}", region=region(),
                                      crs=GRID["crs"], crsTransform=GRID["transform"], maxPixels=1e10)
    t.start()
    return t.id


def one(product, year, smoke=False, from_asset=False, max_side=None):
    build, y0, dtype, nodata = PRODUCTS[product]
    img = ee.Image(f"{ASSET}/{product}_{year}") if from_asset else build(year, region())
    if product != "era5":
        img = img.setDefaultProjection(ee.Projection(GRID["crs"]).atScale(30))
    kw = dict(dtype=dtype, nodata=nodata, resampling="bilinear", hill_only=product in ("optical", "s1"))
    if max_side:  # dense collections (S2 2019 on, S1) exceed the per-request memory limit at the default tile size
        kw["max_side"] = max_side
    if smoke:
        a = fetch(img, f"_smoke_{product}_{year}", smoke=True, out_dir=tempfile.mkdtemp(), **kw)
        valid = (a != nodata).mean()
        print(f"smoke {product} {year}: shape {a.shape}, valid {valid:.2f}, median {np.median(a[a != nodata]) if valid else 'NA'}")
        return valid > 0
    return fetch(img, f"{product}_{year}", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="+", default=list(PRODUCTS))
    ap.add_argument("--years", nargs=2, type=int, default=[2000, 2025])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-side", type=int, help="tile side in pixels (default from the 48 MB request limit)")
    ap.add_argument("--export", action="store_true", help="start batch exports to assets and exit")
    ap.add_argument("--from-asset", action="store_true", help="download from the exported assets")
    a = ap.parse_args()
    ee.Initialize(project=PROJECT)
    if a.smoke:
        ok = all(one(p, y, smoke=True) for p, y in [("optical", 2010), ("optical", 2020), ("s1", 2020), ("dw", 2020), ("era5", 2020)])
        raise SystemExit(0 if ok else 1)
    jobs = [(p, y) for p in a.products for y in range(max(a.years[0], PRODUCTS[p][1]), a.years[1] + 1)]
    if a.export:
        try:
            ee.data.createAsset({"type": "FOLDER"}, ASSET)
        except Exception:
            pass
        for p, y in jobs:
            print("export", p, y, export(p, y), flush=True)
        return
    global FROM_ASSET, MAX_SIDE
    FROM_ASSET, MAX_SIDE = a.from_asset, a.max_side
    with ThreadPoolExecutor(a.workers) as ex:
        for (p, y), r in zip(jobs, ex.map(lambda j: _safe(*j), jobs)):
            print(f"done {p} {y}: {r}", flush=True)


FROM_ASSET = False
MAX_SIDE = None


def _safe(p, y):
    try:
        return one(p, y, from_asset=FROM_ASSET, max_side=MAX_SIDE)
    except Exception as e:  # retried inside fetch; record and continue (S02 rule)
        return f"FAILED {str(e)[:200]}"


if __name__ == "__main__":
    main()
