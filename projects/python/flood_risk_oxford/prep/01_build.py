"""Build the analysis-ready layers for the Oxford flood-risk study.

Outputs (data/data_python/flood_risk_oxford/processed/):
- oxford.gpkg: lad, lsoa, oa, flood layers dissolved by band and clipped to
  Oxford (rofrs, rofrs_cc, rofsw, rofsw_cc), recorded flood outlines, rivers,
  buildings with dasymetric population, address points with flood bands.
- lsoa_census.csv: Census 2021 vulnerability indicators per LSOA.
- lsoa_imd.csv: IoD2025 scores, ranks and deciles for Oxford LSOAs.
- rem_5m.tif / dtm_5m.tif: LIDAR DTM and relative elevation model (height
  above the nearest river water surface), 5 m.
- baseline_2015.csv: area by band of the 2015 RoFRS release (numbers only).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from scipy import ndimage  # noqa: E402

from _common import BAND_ORDER, CRS, PROCESSED, RAW, log  # noqa: E402

OUT = PROCESSED / "oxford.gpkg"
GEO = RAW / "geography" / "oxford_geography.gpkg"
RANK = {b: i for i, b in enumerate(BAND_ORDER, start=1)}  # Very Low=1 ... High=4


def band_col(g: gpd.GeoDataFrame) -> str:
    for c in ("risk_band", "prob_4band", "band", "Risk_Band"):
        if c in g.columns:
            return c
    raise KeyError(f"no band column in {list(g.columns)}")


def build_boundaries():
    lad = gpd.read_file(GEO, layer="lad")
    lsoa = gpd.read_file(GEO, layer="lsoa")
    oa = gpd.read_file(GEO, layer="oa")
    for name, g in (("lad", lad), ("lsoa", lsoa), ("oa", oa)):
        g.to_file(OUT, layer=name)
    return lad, lsoa, oa


def build_flood(lad: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    layers = {}
    for name in ("rofrs", "rofrs_cc", "rofsw", "rofsw_cc"):
        g = gpd.read_file(RAW / "ea" / f"{name}.gpkg")
        c = band_col(g)
        g = g.rename(columns={c: "band"})[["band", "geometry"]]
        g["band"] = g.band.str.strip().str.title().replace({"Very Low": "Very Low"})
        g = g.dissolve("band").reset_index()
        g["geometry"] = g.geometry.make_valid()
        g = gpd.clip(g, lad)
        g["rank"] = g.band.map(RANK)
        g["area_km2"] = g.area / 1e6
        g.to_file(OUT, layer=name)
        layers[name] = g
        log(f"  {name}: " + ", ".join(f"{b} {a:.2f} km2" for b, a in zip(g.band, g.area_km2)))
    rec = gpd.read_file(RAW / "ea" / "recorded.gpkg")
    rec = gpd.clip(rec, lad)
    rec.to_file(OUT, layer="recorded")
    log(f"  recorded outlines: {len(rec)}")
    return layers


def assign_bands(pts: gpd.GeoDataFrame, layers: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Highest band of each flood layer at each point (0 = outside all bands)."""
    for name, g in layers.items():
        j = gpd.sjoin(pts[["geometry"]], g[["rank", "geometry"]], how="left", predicate="intersects")
        pts[name] = j.groupby(level=0)["rank"].max().reindex(pts.index).fillna(0).astype(int)
    return pts


def build_addresses(lad, lsoa, oa, layers):
    u = pd.read_csv(RAW / "os" / "open_uprn_oxford.csv")
    pts = gpd.GeoDataFrame(u[["UPRN"]], geometry=gpd.points_from_xy(u.X_COORDINATE, u.Y_COORDINATE), crs=CRS)
    pts = gpd.sjoin(pts, oa[["OA21CD", "LSOA21CD", "geometry"]], predicate="within").drop(columns="index_right")
    pts = assign_bands(pts.reset_index(drop=True), layers)
    pts.to_file(OUT, layer="uprn")
    log(f"  address points in Oxford: {len(pts):,}")
    return pts


def build_buildings(oa, layers):
    """Dasymetric population: OA residents shared over residential-candidate buildings
    in proportion to footprint area (sheds < 30 m2 and buildings inside
    non-residential functional sites are excluded)."""
    oml = RAW / "os" / "openmap_local_oxford.gpkg"
    b = gpd.read_file(oml, layer="Building")[["geometry"]]
    fs = gpd.read_file(oml, layer="FunctionalSite")
    b["area"] = b.area
    b = b[b.area >= 30].copy()
    cent = b.copy()
    cent["geometry"] = b.representative_point()
    nonres = gpd.sjoin(cent, fs[["geometry"]], predicate="within").index.unique()
    b["nonres_site"] = b.index.isin(nonres)
    cent = gpd.sjoin(cent, oa[["OA21CD", "LSOA21CD", "geometry"]], predicate="within").drop(columns="index_right")
    b = b.loc[cent.index].join(cent[["OA21CD", "LSOA21CD"]])
    pop = pd.read_csv(RAW / "census2021" / "ts001_residents_oa.csv")
    cat = [c for c in pop.columns if c.startswith("C2021") and c.endswith("_NAME")][0]
    pop = pop[pop[cat].str.contains("Total")].set_index("GEOGRAPHY_CODE").OBS_VALUE
    res = b[~b.nonres_site]
    share = res.area / res.groupby("OA21CD").area.transform("sum")
    b["pop"] = 0.0
    b.loc[res.index, "pop"] = share * res.OA21CD.map(pop).values
    # OAs whose buildings all sit in functional sites (e.g. colleges): use all buildings.
    missing = set(pop.index) - set(res.OA21CD)
    if missing:
        m = b.OA21CD.isin(missing)
        b.loc[m, "pop"] = b[m].area / b[m].groupby("OA21CD").area.transform("sum") * b[m].OA21CD.map(pop)
        log(f"  {len(missing)} OAs fell back to all buildings")
    b = b.reset_index(drop=True)
    pts = b.copy()
    pts["geometry"] = b.representative_point()
    pts = assign_bands(pts, layers)
    for name in layers:
        b[name] = pts[name].values
    b.to_file(OUT, layer="buildings")
    log(f"  buildings {len(b):,}; population allocated {b['pop'].sum():,.0f} of {pop.sum():,.0f}")
    for lyr in ("SurfaceWater_Area", "SurfaceWater_Line", "Road", "RailwayTrack", "NamedPlace", "Woodland"):
        gpd.read_file(oml, layer=lyr).to_file(OUT, layer=f"os_{lyr.lower()}")


def census_share(name: str, num: list[str], denom: str = "Total") -> pd.Series:
    d = pd.read_csv(RAW / "census2021" / f"{name}_lsoa.csv")
    cat = [c for c in d.columns if c.startswith("C2021") and c.endswith("_NAME")][0]
    p = d.pivot_table(index="GEOGRAPHY_CODE", columns=cat, values="OBS_VALUE", aggfunc="sum")
    tot = p[[c for c in p.columns if c.startswith(denom)][0]]
    cols = [c for c in p.columns if c in num]  # exact names: parents also exist as rows
    if not cols:
        raise KeyError(f"{name}: none of {num} in {list(p.columns)}")
    return 100 * p[cols].sum(axis=1) / tot


def build_census():
    ind = pd.DataFrame({
        "pct_under5": census_share("ts007a_age5", ["Aged 4 years and under"]),
        "pct_75plus": census_share("ts007a_age5", ["Aged 75 to 79 years", "Aged 80 to 84 years", "Aged 85 years and over"]),
        "pct_bad_health": census_share("ts037_health", ["Bad health", "Very bad health"]),
        "pct_disabled": census_share("ts038_disability", ["Disabled under the Equality Act"]),
        "pct_lone_pensioner": census_share("ts003_hh_composition", ["One-person household: Aged 66 years and over"]),
        "pct_social_rent": census_share("ts054_tenure", ["Social rented"]),
        "pct_private_rent": census_share("ts054_tenure", ["Private rented"]),
        "pct_no_car": census_share("ts045_cars", ["No cars or vans in household"]),
        "pct_poor_english": census_share("ts029_english", ["Main language is not English (English or Welsh in Wales): Cannot speak English well",
                                                           "Main language is not English (English or Welsh in Wales): Cannot speak English"]),
        "pct_hh_dep3plus": census_share("ts011_hh_deprivation", ["Household is deprived in three dimensions",
                                                                 "Household is deprived in four dimensions"]),
        "pct_recent_arrival": census_share("ts016_length_residence", ["Less than 2 years"]),
        "pct_flat": census_share("ts044_accommodation", ["In a purpose-built block of flats or tenement",
                                                         "Part of a converted or shared house, including bedsits",
                                                         "Part of another converted building, for example, former school, church or warehouse",
                                                         "In a commercial building, for example, in an office building, hotel or over a shop"]),
    })
    ind.index.name = "LSOA21CD"
    ind.round(3).to_csv(PROCESSED / "lsoa_census.csv")
    log(f"  census indicators {ind.shape}")


def build_imd(lsoa):
    d = pd.read_csv(RAW / "imd" / "IoD2025_File7.csv")
    code = [c for c in d.columns if "LSOA code" in c][0]
    d = d[d[code].isin(lsoa.LSOA21CD)].rename(columns={code: "LSOA21CD"})
    d.to_csv(PROCESSED / "lsoa_imd.csv", index=False)
    log(f"  IMD rows {len(d)}")


def build_terrain(lad):
    """Resample the 2 m LIDAR DTM to 5 m and derive a relative elevation model:
    each cell's height above the water surface of its nearest Main River cell,
    where the river surface is the local minimum DTM along the channel."""
    src = RAW / "lidar" / "dtm_2m.tif"
    with rasterio.open(src) as r:
        scale = 2 / 5
        h, w = int(r.height * scale), int(r.width * scale)
        dtm = r.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype("float32")
        transform = r.transform * r.transform.scale(r.width / w, r.height / h)
        meta = r.meta | {"height": h, "width": w, "transform": transform, "dtype": "float32",
                         "nodata": -9999.0, "compress": "deflate"}
    # Drainage = EA statutory Main Rivers plus the OS water polygons they flow
    # through (channel width). Ponds, lakes and minor ditches are excluded so
    # that hill-top water bodies do not become false "nearest rivers".
    oml = RAW / "os" / "openmap_local_oxford.gpkg"
    main = gpd.read_file(RAW / "ea" / "main_rivers.gpkg").to_crs(CRS)
    areas = gpd.read_file(oml, layer="SurfaceWater_Area")
    areas = areas[areas.intersects(main.buffer(5).union_all())]
    water = pd.concat([areas.geometry, main.geometry.buffer(3)])
    wmask = rasterize(((g, 1) for g in water), out_shape=(h, w), transform=transform, fill=0,
                      all_touched=True).astype(bool) & ~dtm.mask
    # Water-surface level: the lowest channel DTM within ~200 m (41 cells), which
    # removes bridge decks and culverted reaches where LIDAR sees the ground above.
    wl = np.where(wmask, dtm.filled(1e4), 1e4)
    # Culverted reaches: drop channel cells standing more than 3 m above the
    # lowest channel within ~500 m (LIDAR sees streets over a piped brook).
    culvert = wmask & (dtm.filled(1e4) - ndimage.minimum_filter(wl, size=101) > 3.0)
    wmask &= ~culvert
    wl = np.where(wmask, dtm.filled(1e4), 1e4)
    wl = np.where(wmask, ndimage.minimum_filter(wl, size=41), np.nan)
    log(f"  dropped {culvert.sum():,} culverted channel cells")
    _, (iy, ix) = ndimage.distance_transform_edt(~wmask, return_indices=True)
    rem = dtm.filled(np.nan) - wl[iy, ix]
    rem = np.where(dtm.mask, -9999.0, rem).astype("float32")
    with rasterio.open(PROCESSED / "dtm_5m.tif", "w", **meta) as d:
        d.write(dtm.filled(-9999.0), 1)
    with rasterio.open(PROCESSED / "rem_5m.tif", "w", **meta) as d:
        d.write(rem, 1)
    dist = ndimage.distance_transform_edt(~wmask) * 5
    with rasterio.open(PROCESSED / "dist_water_5m.tif", "w", **meta) as d:
        d.write(np.where(dtm.mask, -9999.0, dist).astype("float32"), 1)
    log(f"  terrain {h}x{w}; REM range {np.nanmin(rem[rem > -9999]):.1f} to {np.nanmax(rem):.1f} m")


def build_baseline_2015(lad):
    """Area by band from the 2015 RoFRS release, kept locally under licence.
    Only these aggregate numbers are used; the layer itself is never mapped."""
    shp = RAW / "legacy_rofrs_2015" / "E07000178_Oxford_catchment.shp"
    if not shp.exists():
        log("  2015 baseline not available; skipped")
        return
    g = gpd.read_file(shp).to_crs(CRS)
    g = gpd.clip(g.dissolve("prob_4band").reset_index(), lad)
    out = pd.DataFrame({"band": g.prob_4band.str.title(), "area_km2": g.area / 1e6})
    pc = gpd.read_file(RAW / "legacy_rofrs_2015" / "Oxford_Postcode_Clip.gpkg")
    props = {"High": pc.tot_cnt_hi.sum(), "Medium": pc.tot_cnt_me.sum(), "Low": pc.tot_cnt_lo.sum(),
             "Very Low": pc.tot_cnt_vl.sum()}
    res = {"High": pc.res_cnt_hi.sum(), "Medium": pc.res_cnt_me.sum(), "Low": pc.res_cnt_lo.sum(),
           "Very Low": pc.res_cnt_vl.sum()}
    out["properties_ea"] = out.band.map(props)
    out["residential_ea"] = out.band.map(res)
    out.to_csv(PROCESSED / "baseline_2015.csv", index=False)
    log("  2015 baseline:\n" + out.to_string(index=False))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["bounds", "flood", "addr", "bldg", "census", "imd", "terrain", "base"]
    log("Boundaries")
    lad, lsoa, oa = build_boundaries()
    layers = None
    if {"flood", "addr", "bldg"} & set(steps):
        log("Flood layers")
        layers = build_flood(lad)
    if "addr" in steps:
        log("Address points")
        build_addresses(lad, lsoa, oa, layers)
    if "bldg" in steps:
        log("Buildings and dasymetric population")
        build_buildings(oa, layers)
    if "census" in steps:
        log("Census")
        build_census()
    if "imd" in steps:
        log("IMD")
        build_imd(lsoa)
    if "terrain" in steps:
        log("Terrain")
        build_terrain(lad)
    if "base" in steps:
        log("2015 baseline")
        build_baseline_2015(lad)
    log("done")
