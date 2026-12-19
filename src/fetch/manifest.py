"""S02: data/raw/manifest.csv. One row per file: reused layers from the earlier project (read-only, path recorded in
source_path, not copied) and new downloads under data/raw/. sha256 for every file.

  python -m src.fetch.manifest [--smoke]
"""
import argparse
import csv
import hashlib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = Path("/Volumes/SSD Rx/Research/LandSlide/physics/npj Natural Hazards Paper/data")
OUT = ROOT / "data" / "raw" / "manifest.csv"

# dataset, path under R (file or folder), url/doi, licence, original access date if known
REUSE = [
    ("Rabby and Li 2020 inventory", "raw/inventory/rabby_li.gpkg", "doi:10.3390/data5010004", "CC BY 4.0"),
    ("NASA Global Landslide Catalog", "raw/inventory/glc.gpkg", "https://landslides.nasa.gov", "public (NASA)"),
    ("News and situation reports (merged events)", "processed/news_events_merged.csv", "news / ReliefWeb (compiled)", "derived; sources cited"),
    ("News article texts", "raw/news", "news / GDELT", "derived; sources cited"),
    ("Chattogram metropolitan inventory 2014", "processed/inventory_ctg_metro.gpkg", "UCL Discovery 1467165", "open report"),
    ("Chattogram metropolitan report", "raw/inventory/chattogram_metro", "UCL Discovery 1467165", "open report"),
    ("Sentinel-2 scars June 2017", "processed/s2_scars_2017_06.gpkg", "Copernicus S2 via Earth Engine", "Copernicus open"),
    ("Sentinel-2 monsoon NDVI", "interim/ndvi_monsoon.tif", "Copernicus S2 via Earth Engine", "Copernicus open"),
    ("Landslide4Sense", "raw/landslide4sense", "doi:10.5281/zenodo.7261897", "CC BY 4.0"),
    ("FABDEM V1-2", "interim/fabdem.tif", "doi:10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn", "CC BY-NC-SA 4.0"),
    ("Copernicus GLO-30", "interim/glo30.tif", "doi:10.5270/ESA-c5d3d65", "Copernicus DEM licence"),
    ("SRTM v3", "interim/srtm.tif", "USGS/SRTMGL1_003", "public (NASA)"),
    ("Terrain derivatives (FABDEM)", "interim/terrain", "computed (WhiteboxTools)", "derived"),
    ("Slope units r0/r1/r2", "interim/slopeunits", "computed (r.slopeunits)", "derived"),
    ("HydroBASINS level 12", "processed/hybas12.gpkg", "https://www.hydrosheds.org", "HydroSHEDS licence (free, attribution)"),
    ("USGS geology OF 97-470", "raw/geology", "https://pubs.usgs.gov/of/1997/ofr-97-470/", "public (USGS)"),
    ("Geology raster", "interim/geology.tif", "digitised from USGS OF 97-470", "derived"),
    ("Faults", "processed/faults.gpkg", "USGS; GEM GAF (GitHub); local faults digitised", "CC BY-SA 4.0 (GEM) / public"),
    ("Distance to faults", "interim/dist_faults.tif", "computed", "derived"),
    ("SoilGrids 2.0", "interim/soil.tif", "doi:10.5194/soil-7-217-2021", "CC BY 4.0"),
    ("Pelletier regolith depth", "raw/pelletier", "doi:10.3334/ORNLDAAC/1304", "public (ORNL DAAC)"),
    ("Soil depth raster", "interim/soil_depth.tif", "from Pelletier et al. 2016", "derived"),
    ("SoilKsatDB", "raw/soilksatdb", "doi:10.5281/zenodo.3752721", "CC BY 4.0"),
    ("SoilKsatDB bounds by texture", "processed/ksat_bounds_by_texture.csv", "from SoilKsatDB", "derived"),
    ("Strength table (priors, partial)", "processed/strength_table.csv", "Santo 2024; Hossain 2025; Kamal 2022", "compiled from literature"),
    ("HiHydroSoil v2 Ksat", "interim/ksat.tif", "FutureWater HiHydroSoil v2 (sat-io)", "CC BY-NC 4.0"),
    ("ESA WorldCover v200", "interim/worldcover.tif", "doi:10.5281/zenodo.7254221", "CC BY 4.0"),
    ("Global Forest Change v1.12", "interim/hansen.tif", "UMD/hansen/global_forest_change_2024_v1_12", "CC BY 4.0"),
    ("ETH canopy height 2020", "interim/canopy.tif", "users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1", "CC BY 4.0"),
    ("OpenStreetMap (HOTOSM / Geofabrik)", "raw/osm", "https://download.geofabrik.de/asia/bangladesh.html", "ODbL"),
    ("Distance to roads", "interim/dist_roads.tif", "computed from OSM", "derived (ODbL)"),
    ("Google Open Buildings v3", "interim/buildings.tif", "GOOGLE/Research/open-buildings/v3", "CC BY 4.0 / ODbL"),
    ("Rohingya camp outlines", "raw/camps", "HDX (ISCG/IOM)", "HDX open"),
    ("Camp fraction", "interim/camp_frac.tif", "computed", "derived"),
    ("Administrative boundaries", "raw/admin", "OCHA COD-AB (HDX)", "CC BY-IGO"),
    ("Domains", "processed/domains.gpkg", "from COD-AB", "derived"),
    ("IMERG V07 daily", "interim/rain", "doi:10.5067/GPM/IMERGDF/DAY/07", "public (NASA)"),
    ("BMD station rainfall", "raw/bmd_mendeley", "Mendeley Data (BMD)", "CC BY 4.0"),
    ("Mishra et al. 2020 CMIP6", "raw/cmip6_mishra", "doi:10.5281/zenodo.3987736", "CC BY 4.0"),
    ("NEX-GDDP-CMIP6", "interim/cmip6", "NASA/GDDP-CMIP6 (Earth Engine)", "public (NASA)"),
    ("LHASA v2 own run and inputs", "interim/lhasa", "doi:10.3389/feart.2021.640043", "public (NASA)"),
    ("LHASA v2 reference files", "raw/lhasa", "NASA GES DISC", "public (NASA)"),
    ("LHASA static inputs", "raw/lhasa_static", "NASA LHASA GitHub", "public (NASA)"),
    ("NASA global susceptibility", "raw/nasa_susceptibility", "doi:10.1007/s11069-017-2757-y", "public (NASA)"),
    ("Grid definition", "processed/grid.json", "project grid", "derived"),
]


def sha256(p, smoke=False):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for i, b in enumerate(iter(lambda: f.read(1 << 22), b"")):
            h.update(b)
            if smoke and i > 2:
                break
    return h.hexdigest()


def files(p):
    if p.is_file():
        return [p]
    return sorted(q for q in p.rglob("*") if q.is_file() and not q.name.startswith("._") and "_tmp" not in q.parts)


def main(smoke=False):
    rows = []
    for name, rel, url, lic in REUSE[:3] if smoke else REUSE:
        for f in files(R / rel):
            rows.append([name, url, lic, "earlier project", sha256(f, smoke), "", str(f)])
    # new downloads in this repo
    if not smoke:
        new = {"nasa_open_2023": ("NASA open inventory 2023 (Vershel et al. 2025)", "doi:10.6084/m9.figshare.26972467.v1", "CC BY 4.0"),
               "gee": ("Earth Engine annual baseline layers (S2/Landsat, S1, Dynamic World, ERA5-Land)", "Earth Engine project ee-arsenicbd", "Copernicus open / USGS public / CC BY 4.0 (DW) / Copernicus licence (ERA5)")}
        for sub, (name, url, lic) in new.items():
            d = ROOT / "data" / "raw" / "chittagong" / sub
            if d.exists():
                for f in files(d):
                    if "_tiles_" in str(f):
                        continue
                    rows.append([name, url, lic, date.today().isoformat(), sha256(f), str(f.relative_to(ROOT)), ""])
        with open(OUT, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "url_or_doi", "licence", "access_date", "sha256", "path", "source_path"])
            w.writerows(rows)
    print(f"{len(rows)} files", "(smoke)" if smoke else f"-> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args().smoke)
