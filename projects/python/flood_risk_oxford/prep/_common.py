"""Shared paths, constants and download helpers for the Oxford flood-risk study.

Run every script with the project env in isolated mode, from the repo root:

    /Users/jay/anaconda3/envs/envs563/bin/python -I projects/python/flood_risk_oxford/prep/<script>.py

`-I` stops Python adding the script folder to sys.path, so each script adds it
explicitly before importing this module. Raw and processed data live in the
gitignored data/data_python/flood_risk_oxford/ folder.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import geopandas as gpd

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "data" / "data_python" / "flood_risk_oxford"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = DATA / "results"
for _d in (RAW, PROCESSED, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

CRS = "EPSG:27700"  # British National Grid
LAD_CODE = "E07000178"  # Oxford
# Study window: Oxford district plus a 1 km buffer, snapped to 1 km.
BBOX = (447000, 200000, 458000, 212000)

ONS = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services"
EA_OGC = "https://environment.data.gov.uk/geoservices/datasets/{ds}/ogc/features/v1/collections/{coll}/items"
EPSG27700 = "http://www.opengis.net/def/crs/EPSG/0/27700"

# Environment Agency NaFRA2 products (published 28 Jan 2025, OGL v3).
EA_LAYERS = {
    # name: (dataset id, collection id)
    "rofrs": ("96ab4342-82c1-4095-87f1-0082e8d84ef1", "rofrs_4band"),
    "rofrs_cc": ("de4079f2-3569-45b2-8009-a00bccc520a1", "rofrs_cc01_4band"),
    "rofsw": ("b5aaa28d-6eb9-460e-8d6f-43caa71fbe0e", "rofsw"),
    "rofsw_cc": ("e5b38de2-99b3-44ee-b10c-b244926878ef", "rofsw_cc01"),
    "recorded": ("8c75e700-d465-11e4-8b5b-f0def148f590", "Recorded_Flood_Outlines"),
    "main_rivers": ("25dde009-ba7d-40de-8380-c5c3bb32ccdc", "Statutory_Main_River_Map"),
}
BAND_ORDER = ["Very Low", "Low", "Medium", "High"]


def log(msg: str) -> None:
    print(msg, flush=True)


def get(url: str, retries: int = 5, timeout: int = 180) -> bytes:
    """GET with exponential back-off (EA and Nomis throttle bursts)."""
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "portfolio-research-client"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == retries - 1:
                raise
            wait = 2 ** i * 3
            log(f"    retry {i + 1} in {wait}s ({e})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download(url: str, dest: Path) -> Path:
    """Stream a large file to disk once; skip if already present."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "portfolio-research-client"})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def ons_query(service: str, where: str, layer: int = 0, geometry: str | None = None) -> gpd.GeoDataFrame:
    """Page through an ONS Open Geography ArcGIS feature service as GeoJSON (BNG)."""
    out, offset = [], 0
    while True:
        q = {"where": where, "outFields": "*", "outSR": 27700, "f": "geojson",
             "resultOffset": offset, "resultRecordCount": 1000}
        if geometry:
            q.update({"geometry": geometry, "geometryType": "esriGeometryEnvelope",
                      "inSR": 27700, "spatialRel": "esriSpatialRelIntersects"})
        url = f"{ONS}/{service}/FeatureServer/{layer}/query?" + urllib.parse.urlencode(q)
        gj = json.loads(get(url))
        feats = gj.get("features", [])
        if feats:
            out.append(gpd.GeoDataFrame.from_features(feats, crs=CRS))
        if len(feats) < 1000:
            break
        offset += 1000
    return gpd.pd.concat(out, ignore_index=True) if out else gpd.GeoDataFrame(geometry=[], crs=CRS)


def ea_features(ds: str, coll: str, bbox=BBOX, tile: int = 2000, limit: int = 1000) -> gpd.GeoDataFrame:
    """Fetch an EA OGC API Features collection over `bbox` in 2 km tiles.

    Tiling keeps each request small; features spanning tile edges come back
    more than once and are de-duplicated on their geometry.
    """
    frames = []
    xs = range(bbox[0], bbox[2], tile)
    ys = range(bbox[1], bbox[3], tile)
    for x in xs:
        for y in ys:
            start = 0
            while True:
                q = {"f": "json", "limit": limit, "startIndex": start,
                     "bbox": f"{x},{y},{x + tile},{y + tile}",
                     "bbox-crs": EPSG27700, "crs": EPSG27700}
                url = EA_OGC.format(ds=ds, coll=coll) + "?" + urllib.parse.urlencode(q)
                gj = json.loads(get(url))
                feats = gj.get("features", [])
                if feats:
                    frames.append(gpd.GeoDataFrame.from_features(feats, crs=CRS))
                if len(feats) < limit:
                    break
                start += limit
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=CRS)
    g = gpd.pd.concat(frames, ignore_index=True)
    g["_wkb"] = g.geometry.to_wkb()
    g = g.drop_duplicates("_wkb").drop(columns="_wkb").reset_index(drop=True)
    return g
