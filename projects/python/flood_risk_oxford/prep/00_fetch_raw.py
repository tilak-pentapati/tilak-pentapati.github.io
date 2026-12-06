"""Download every open input for the Oxford flood-risk study into data/.../raw.

Sources (all Open Government Licence v3 unless noted):
- ONS Open Geography: Oxford LAD (May 2024, BFC), LSOA 2021 and OA 2021 (BFE).
- Nomis: Census 2021 topic summaries for Oxford LSOAs and OAs.
- MHCLG: English Indices of Deprivation 2025, File 7 (LSOA 2021).
- Environment Agency NaFRA2 (Jan 2025) via OGC API Features: Risk of Flooding
  from Rivers and Sea (present day and 2050s climate change), Risk of Flooding
  from Surface Water (present day and 2050s), Recorded Flood Outlines.
- Environment Agency LIDAR Composite DTM 2022, 2 m, via WCS 2.0.1.
- Ordnance Survey OpenMap Local (SP tile) and OS Open UPRN (GB, filtered here).

Each step skips work whose output already exists, so the script can be re-run.
"""
from __future__ import annotations

import io
import sys
import urllib.parse
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
import geopandas as gpd  # noqa: E402

from _common import (BBOX, CRS, EA_LAYERS, LAD_CODE, RAW, download, ea_features,  # noqa: E402
                     get, log, ons_query)

GEO = RAW / "geography"
CENSUS = RAW / "census2021"
EA = RAW / "ea"
OS = RAW / "os"
for d in (GEO, CENSUS, EA, OS):
    d.mkdir(parents=True, exist_ok=True)


def fetch_geography() -> None:
    f = GEO / "oxford_geography.gpkg"
    if f.exists():
        return
    log("ONS boundaries")
    lad = ons_query("Local_Authority_Districts_May_2024_Boundaries_UK_BFC", f"LAD24CD='{LAD_CODE}'")
    lsoa = ons_query("LSOA_2021_EW_BFE_V10_RUC", "LSOA21NM LIKE 'Oxford %'", layer=3)
    oa = ons_query("OA_2021_EW_BFE_V9_RUC", "LSOA21NM LIKE 'Oxford %'", layer=3)
    log(f"  LAD {len(lad)}, LSOA {len(lsoa)}, OA {len(oa)}")
    lad[["LAD24CD", "LAD24NM", "geometry"]].to_file(f, layer="lad")
    lsoa[["LSOA21CD", "LSOA21NM", "RUC21NM", "geometry"]].to_file(f, layer="lsoa")
    oa[["OA21CD", "LSOA21CD", "geometry"]].to_file(f, layer="oa")


# Census 2021 topic summaries (Nomis dataset id, short name).
CENSUS_TABLES = {
    "NM_2021_1": "ts001_residents",
    "NM_2020_1": "ts007a_age5",
    "NM_2055_1": "ts037_health",
    "NM_2056_1": "ts038_disability",
    "NM_2023_1": "ts003_hh_composition",
    "NM_2072_1": "ts054_tenure",
    "NM_2063_1": "ts045_cars",
    "NM_2048_1": "ts029_english",
    "NM_2031_1": "ts011_hh_deprivation",
    "NM_2036_1": "ts016_length_residence",
    "NM_2062_1": "ts044_accommodation",
}


def nomis(dataset: str, codes: list[str]) -> pd.DataFrame:
    frames = []
    for i in range(0, len(codes), 100):
        q = {"geography": ",".join(codes[i:i + 100]), "measures": "20100"}
        url = f"https://www.nomisweb.co.uk/api/v01/dataset/{dataset}.data.csv?" + urllib.parse.urlencode(q)
        frames.append(pd.read_csv(io.BytesIO(get(url))))
    return pd.concat(frames, ignore_index=True)


def fetch_census() -> None:
    g = GEO / "oxford_geography.gpkg"
    lsoa = gpd.read_file(g, layer="lsoa").LSOA21CD.tolist()
    oa = gpd.read_file(g, layer="oa").OA21CD.tolist()
    for ds, name in CENSUS_TABLES.items():
        f = CENSUS / f"{name}_lsoa.csv"
        if not f.exists():
            log(f"Nomis {name} (LSOA)")
            nomis(ds, lsoa).to_csv(f, index=False)
    f = CENSUS / "ts001_residents_oa.csv"
    if not f.exists():
        log("Nomis ts001 (OA)")
        nomis("NM_2021_1", oa).to_csv(f, index=False)


def fetch_imd() -> None:
    url = ("https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/"
           "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv")
    download(url, RAW / "imd" / "IoD2025_File7.csv")


def fetch_ea() -> None:
    for name, (ds, coll) in EA_LAYERS.items():
        f = EA / f"{name}.gpkg"
        if f.exists():
            continue
        log(f"EA {name} ({coll})")
        g = ea_features(ds, coll)
        log(f"  {len(g)} features")
        g.to_file(f)


def fetch_dtm(res: int = 2, tile: int = 2000) -> None:
    """LIDAR Composite DTM 2022 via WCS 2.0.1, in 2 km tiles then mosaicked."""
    out = RAW / "lidar" / "dtm_2m.tif"
    if out.exists():
        return
    import rasterio
    from rasterio.merge import merge

    base = ("https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-2m/wcs?"
            "service=WCS&version=2.0.1&request=GetCoverage&format=image/tiff"
            "&coverageId=09ea3b37-df3a-4e8b-ac69-fb0842227b04__Lidar_Composite_Elevation_DTM_2m")
    tdir = RAW / "lidar" / "tiles"
    tdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for x in range(BBOX[0], BBOX[2], tile):
        for y in range(BBOX[1], BBOX[3], tile):
            p = tdir / f"dtm_{x}_{y}.tif"
            if not p.exists():
                url = base + f"&subset=E({x},{x + tile})&subset=N({y},{y + tile})"
                p.write_bytes(get(url, timeout=300))
            paths.append(p)
    log(f"  mosaicking {len(paths)} LIDAR tiles")
    srcs = [rasterio.open(p) for p in paths]
    arr, transform = merge(srcs, nodata=-9999.0)
    meta = srcs[0].meta | {"height": arr.shape[1], "width": arr.shape[2], "transform": transform,
                           "nodata": -9999.0, "crs": CRS, "compress": "deflate", "tiled": True}
    with rasterio.open(out, "w", **meta) as dst:
        dst.write(arr)
    for s in srcs:
        s.close()


OML_LAYERS = ["Building", "SurfaceWater_Area", "SurfaceWater_Line", "Road", "RailwayTrack",
              "FunctionalSite", "ImportantBuilding", "NamedPlace", "Woodland"]


def fetch_os() -> None:
    oml = OS / "openmap_local_oxford.gpkg"
    if not oml.exists():
        z = download("https://api.os.uk/downloads/v1/products/OpenMapLocal/downloads?"
                     "area=SP&format=ESRI%C2%AE+Shapefile&redirect", OS / "opmplc_sp_shp.zip")
        log("Clipping OpenMap Local to study window")
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            for layer in OML_LAYERS:
                shp = [n for n in names if n.endswith(f"SP_{layer}.shp")]
                if not shp:
                    log(f"  missing {layer}")
                    continue
                g = gpd.read_file(f"zip://{z}!{shp[0]}", bbox=BBOX)
                g.to_crs(CRS).to_file(oml, layer=layer)
                log(f"  {layer}: {len(g)}")
    uprn = OS / "open_uprn_oxford.csv"
    if not uprn.exists():
        z = download("https://api.os.uk/downloads/v1/products/OpenUPRN/downloads?area=GB&format=CSV&redirect",
                     OS / "osopenuprn_csv.zip")
        log("Filtering OS Open UPRN to study window")
        with zipfile.ZipFile(z) as zf:
            csv = [n for n in zf.namelist() if n.endswith(".csv")][0]
            keep = []
            with zf.open(csv) as fh:
                for chunk in pd.read_csv(fh, chunksize=2_000_000,
                                         usecols=["UPRN", "X_COORDINATE", "Y_COORDINATE"]):
                    m = (chunk.X_COORDINATE.between(BBOX[0], BBOX[2])
                         & chunk.Y_COORDINATE.between(BBOX[1], BBOX[3]))
                    keep.append(chunk[m])
        pd.concat(keep).to_csv(uprn, index=False)


if __name__ == "__main__":
    fetch_geography()
    fetch_census()
    fetch_imd()
    fetch_ea()
    fetch_dtm()
    fetch_os()
    log("done")
