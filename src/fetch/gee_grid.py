"""Download an Earth Engine image onto the common 30 m grid (data/processed/grid.json).

Ported from the earlier project (code/gee_grid.py); changed: repo paths, default output data/raw/chittagong/gee,
optional smoke window (first tile only).

ee.data.computePixels returns at most ~48 MB per request, so the grid is fetched in tiles
and mosaicked into one compressed, tiled GeoTIFF. Tiles already on disk are skipped, so an
interrupted download resumes where it stopped.

    from src.fetch.gee_grid import fetch
    fetch(ee_image, "fabdem", dtype="float32")
"""
import io
import json
import shutil
import time
from pathlib import Path

import ee
import numpy as np
import rasterio
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[2]
GRID = json.loads((ROOT / "data/processed/grid.json").read_text())
TILE = 2048
PROJECT = "ee-arsenicbd"


def init():
    ee.Initialize(project=PROJECT)


def _tile(img, col0, row0, w, h, band_names):
    req = {
        "expression": img,
        "fileFormat": "NPY",
        "bandIds": band_names,
        "grid": {
            "dimensions": {"width": w, "height": h},
            "affineTransform": {"scaleX": GRID["res"], "shearX": 0,
                                "translateX": GRID["xmin"] + col0 * GRID["res"],
                                "shearY": 0, "scaleY": -GRID["res"],
                                "translateY": GRID["ymax"] - row0 * GRID["res"]},
            "crsCode": GRID["crs"],
        },
    }
    for attempt in range(5):
        try:
            raw = ee.data.computePixels(req)
            arr = np.load(io.BytesIO(raw)) if isinstance(raw, bytes) else raw
            return np.stack([arr[b] for b in band_names])
        except Exception as e:  # transient quota / network errors
            if "memory" in str(e) and min(w, h) > 128:
                # dense collections (S2 where granules overlap): fetch the tile as four quarters instead
                hw, hh = w // 2, h // 2
                print(f"  split r{row0} c{col0} {w}x{h} ({str(e)[:40]})")
                top = np.concatenate([_tile(img, col0, row0, hw, hh, band_names),
                                      _tile(img, col0 + hw, row0, w - hw, hh, band_names)], axis=2)
                bot = np.concatenate([_tile(img, col0, row0 + hh, hw, h - hh, band_names),
                                      _tile(img, col0 + hw, row0 + hh, w - hw, h - hh, band_names)], axis=2)
                return np.concatenate([top, bot], axis=1)
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1} ({str(e)[:80]})")
            time.sleep(10 * (attempt + 1))


HILL_MASK = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data/interim/slopeunits/units_r1.tif")


def hill_tiles(side):
    """Set of (row0, col0) tiles that intersect any slope unit (r1); others are written as nodata, not fetched."""
    with rasterio.open(HILL_MASK) as s:
        a = s.read(1)
    m = (a != s.nodata) & (a > 0)
    return {(r, c) for r in range(0, m.shape[0], side) for c in range(0, m.shape[1], side) if m[r:r + side, c:c + side].any()}


def fetch(img, name, dtype="float32", nodata=-9999, resampling="bilinear", out_dir=None, max_side=TILE, smoke=False,
          hill_only=False):
    out_dir = Path(out_dir or ROOT / "data/raw/chittagong/gee")
    out = out_dir / f"{name}.tif"
    if out.exists():
        print(f"{out.name} exists, skipping")
        return out
    tiles = out_dir / f"_tiles_{name}"
    tiles.mkdir(parents=True, exist_ok=True)
    if resampling != "nearest":
        img = img.resample(resampling)
    band_names = img.bandNames().getInfo()
    # sameFootprint=False: some assets (SoilGrids, Mollweide) have a footprint that masks everything
    img = img.toFloat() if dtype.startswith("float") else img
    img = img.unmask(nodata, False)
    W, H = (256, 256) if smoke else (GRID["width"], GRID["height"])
    # keep each request under the 48 MB computePixels limit (NPY is 4-8 bytes per value)
    side = min(max_side, int((40e6 / (8 * len(band_names))) ** 0.5) // 256 * 256)
    keep = hill_tiles(side) if hill_only and not smoke else None
    for r0 in range(0, H, side):
        for c0 in range(0, W, side):
            f = tiles / f"{r0}_{c0}.npy"
            if f.exists():
                continue
            w, h = min(side, W - c0), min(side, H - r0)
            if keep is not None and (r0, c0) not in keep:
                np.save(f, np.full((len(band_names), h, w), nodata, dtype=dtype))
                continue
            np.save(f, _tile(img, c0, r0, w, h, band_names).astype(dtype))
            print(f"  {name} tile r{r0} c{c0}")
    if smoke:
        a = np.load(next(tiles.glob("[0-9]*.npy")))
        shutil.rmtree(tiles, ignore_errors=True)
        return a
    profile = dict(driver="GTiff", width=W, height=H, count=len(band_names), dtype=dtype,
                   crs=GRID["crs"], transform=Affine(*GRID["transform"]), nodata=nodata,
                   compress="deflate", predictor=1 if dtype.startswith("float") else 2,  # WhiteboxTools cannot read PREDICTOR=3
                   tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    with rasterio.open(out, "w", **profile) as dst:
        for f in tiles.glob("[0-9]*.npy"):
            r0, c0 = map(int, f.stem.split("_"))
            a = np.load(f)
            dst.write(a, window=rasterio.windows.Window(c0, r0, a.shape[2], a.shape[1]))
        for i, b in enumerate(band_names, 1):
            dst.set_band_description(i, b)
    shutil.rmtree(tiles, ignore_errors=True)
    print(f"wrote {out}")
    return out
