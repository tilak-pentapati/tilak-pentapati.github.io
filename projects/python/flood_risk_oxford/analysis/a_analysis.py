"""Exposure, terrain, vulnerability and inequality analysis for Oxford.

Reads processed/ and writes small result tables to results/tables/ (CSV) that
the project page reads. Run after prep/01_build.py:

    /Users/jay/anaconda3/envs/envs563/bin/python -I projects/python/flood_risk_oxford/analysis/a_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from scipy import stats  # noqa: E402

from _common import BAND_ORDER, PROCESSED, RESULTS, log  # noqa: E402

GPKG = PROCESSED / "oxford.gpkg"
TAB = RESULTS / "tables"
TAB.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20251205)
LAYERS = ["rofrs", "rofrs_cc", "rofsw", "rofsw_cc"]
LABEL = {"rofrs": "Rivers (present day)", "rofrs_cc": "Rivers (2050s)",
         "rofsw": "Surface water (present day)", "rofsw_cc": "Surface water (2050s)"}
MED = 3  # rank of "Medium": Medium or High = annual chance of 1% or more
FACTS: dict = {}


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TAB / f"{name}.csv", index=False)


# --------------------------------------------------------------------------- exposure
def exposure(uprn: gpd.GeoDataFrame, bld: gpd.GeoDataFrame) -> None:
    rows = []
    for lyr in LAYERS:
        for rank, band in enumerate(BAND_ORDER, start=1):
            rows.append({"layer": lyr, "band": band,
                         "addresses": int((uprn[lyr] == rank).sum()),
                         "people": float(bld.loc[bld[lyr] == rank, "pop"].sum())})
    t = pd.DataFrame(rows)
    t = t[~((t.layer.str.startswith("rofsw")) & (t.band == "Very Low"))]
    save(t, "exposure_city")
    # Medium-or-high from any source (rivers or surface water)
    for sfx, (r, s) in {"present": ("rofrs", "rofsw"), "2050s": ("rofrs_cc", "rofsw_cc")}.items():
        any_mh_b = (bld[r] >= MED) | (bld[s] >= MED)
        any_mh_u = (uprn[r] >= MED) | (uprn[s] >= MED)
        FACTS[f"people_any_mh_{sfx}"] = float(bld.loc[any_mh_b, "pop"].sum())
        FACTS[f"addr_any_mh_{sfx}"] = int(any_mh_u.sum())
        for lyr in (r, s):
            FACTS[f"people_mh_{lyr}"] = float(bld.loc[bld[lyr] >= MED, "pop"].sum())
            FACTS[f"people_any_{lyr}"] = float(bld.loc[bld[lyr] >= 1, "pop"].sum())
            FACTS[f"addr_mh_{lyr}"] = int((uprn[lyr] >= MED).sum())
            FACTS[f"addr_any_{lyr}"] = int((uprn[lyr] >= 1).sum())
    FACTS["population"] = float(bld["pop"].sum())
    FACTS["addresses"] = int(len(uprn))

    # Transition of addresses between present and 2050s river bands
    tr = pd.crosstab(uprn.rofrs, uprn.rofrs_cc).rename(index=dict(enumerate(["None"] + BAND_ORDER)),
                                                         columns=dict(enumerate(["None"] + BAND_ORDER)))
    tr.index.name = "present"
    save(tr.reset_index(), "transition_rofrs_addresses")

    # LSOA exposure shares (dasymetric population)
    g = bld.groupby("LSOA21CD")
    lsoa = pd.DataFrame({"pop": g["pop"].sum()})
    for lyr in LAYERS:
        lsoa[f"p_mh_{lyr}"] = g.apply(lambda d, l=lyr: d.loc[d[l] >= MED, "pop"].sum(), include_groups=False)
        lsoa[f"p_any_{lyr}"] = g.apply(lambda d, l=lyr: d.loc[d[l] >= 1, "pop"].sum(), include_groups=False)
    for sfx, (r, s) in {"present": ("rofrs", "rofsw"), "2050s": ("rofrs_cc", "rofsw_cc")}.items():
        lsoa[f"p_mh_any_{sfx}"] = g.apply(lambda d: d.loc[(d[r] >= MED) | (d[s] >= MED), "pop"].sum(),
                                          include_groups=False)
    for c in [c for c in lsoa.columns if c.startswith("p_")]:
        lsoa[c.replace("p_", "pct_", 1)] = 100 * lsoa[c] / lsoa["pop"]
    lsoa = lsoa.reset_index()
    save(lsoa, "exposure_lsoa")

    # Sensitivity: address-based vs dasymetric shares by LSOA
    ua = uprn.groupby("LSOA21CD").apply(lambda d: 100 * ((d.rofrs >= MED) | (d.rofsw >= MED)).mean(),
                                         include_groups=False).rename("pct_addr_mh_any_present")
    m = lsoa.set_index("LSOA21CD").join(ua)
    rho = stats.spearmanr(m.pct_mh_any_present, m.pct_addr_mh_any_present)
    FACTS["rho_addr_vs_dasy"] = float(rho.statistic)
    log(f"  people M/H any source: {FACTS['people_any_mh_present']:,.0f} -> {FACTS['people_any_mh_2050s']:,.0f}")


def baseline_compare(lad_area_km2: float) -> None:
    f = PROCESSED / "baseline_2015.csv"
    if not f.exists():
        return
    b = pd.read_csv(f).set_index("band")
    rows = []
    for lyr in ("rofrs", "rofrs_cc"):
        g = gpd.read_file(GPKG, layer=lyr).set_index("band")
        for band in BAND_ORDER:
            rows.append({"band": band, "release": lyr,
                         "area_km2": float(g.area_km2.get(band, 0.0))})
    for band in BAND_ORDER:
        rows.append({"band": band, "release": "rofrs_2015", "area_km2": float(b.area_km2.get(band, 0.0))})
    t = pd.DataFrame(rows).pivot(index="band", columns="release", values="area_km2").reindex(BAND_ORDER).reset_index()
    save(t, "area_by_release")
    FACTS["lad_area_km2"] = lad_area_km2
    FACTS["props_2015_ea"] = {k: int(v) for k, v in b.properties_ea.items()}
    FACTS["res_2015_ea"] = {k: int(v) for k, v in b.residential_ea.items()}


# --------------------------------------------------------------------------- validation
def validation(lad: gpd.GeoDataFrame) -> None:
    rec = gpd.read_file(GPKG, layer="recorded")
    rec["year"] = pd.to_datetime(rec.start_date, errors="coerce").dt.year
    rofrs = gpd.read_file(GPKG, layer="rofrs")
    rows = []
    groups = {"All recorded outlines": rec}
    for y in sorted(rec.year.dropna().unique()):
        groups[str(int(y))] = rec[rec.year == y]
    for name, sub in groups.items():
        u = sub.union_all()
        if u.is_empty:
            continue
        total = u.area
        row = {"event": name, "n_outlines": len(sub), "area_km2": total / 1e6}
        covered = 0.0
        for band in BAND_ORDER:
            geom = rofrs.loc[rofrs.band == band].union_all() if (rofrs.band == band).any() else None
            a = u.intersection(geom).area if geom is not None else 0.0
            row[f"pct_{band}"] = 100 * a / total
            covered += a
        row["pct_outside"] = 100 * (total - covered) / total
        rows.append(row)
    t = pd.DataFrame(rows)
    save(t, "validation_recorded")
    # How much of the present-day High/Medium river floodplain has been recorded flooding?
    u = rec.union_all()
    for band in ("High", "Medium", "Low"):
        geom = rofrs.loc[rofrs.band == band].union_all()
        FACTS[f"pct_{band.lower()}_recorded"] = 100 * geom.intersection(u).area / geom.area
    log(t[["event", "n_outlines", "area_km2", "pct_outside"]].to_string(index=False))


# --------------------------------------------------------------------------- terrain
def terrain(lad: gpd.GeoDataFrame, uprn: gpd.GeoDataFrame) -> None:
    with rasterio.open(PROCESSED / "rem_5m.tif") as r:
        rem = r.read(1, masked=True)
        transform, shape = r.transform, r.shape
    inside = ~geometry_mask(lad.geometry, shape, transform)
    band = np.zeros(shape, dtype="int8")
    from rasterio.features import rasterize
    for lyr_rank, gb in gpd.read_file(GPKG, layer="rofrs").sort_values("rank").groupby("rank"):
        band = np.maximum(band, rasterize(((g, lyr_rank) for g in gb.geometry), out_shape=shape,
                                          transform=transform, fill=0, dtype="int8"))
    ok = inside & ~rem.mask
    v, b = rem.data[ok], band[ok]
    # Distribution of REM by river band (cells), sub-sampled for the figure
    rows = []
    for rank, name in [(0, "Outside")] + list(enumerate(BAND_ORDER, start=1)):
        x = v[b == rank]
        if len(x) == 0:
            continue
        q = np.percentile(x, [5, 25, 50, 75, 95])
        rows.append({"band": name, "cells": len(x), "area_km2": len(x) * 25 / 1e6,
                     "p05": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4]})
    save(pd.DataFrame(rows), "rem_by_band")
    samp = RNG.choice(len(v), size=min(200_000, len(v)), replace=False)
    pd.DataFrame({"rem": v[samp].round(2), "rank": b[samp]}).to_csv(TAB / "rem_sample.csv", index=False)
    # ROC: does low REM identify the mapped floodplain (any band; Medium+High)?
    from sklearn.metrics import roc_auc_score, roc_curve
    clip = np.clip(v, -5, 60)
    roc_rows = []
    for tgt, y in {"any": b >= 1, "mh": b >= MED}.items():
        auc = roc_auc_score(y, -clip)
        fpr, tpr, thr = roc_curve(y, -clip)
        idx = np.linspace(0, len(fpr) - 1, 400).astype(int)
        roc_rows.append(pd.DataFrame({"target": tgt, "fpr": fpr[idx], "tpr": tpr[idx], "thr": -thr[idx]}))
        FACTS[f"auc_rem_{tgt}"] = float(auc)
        j = np.argmax(tpr - fpr)
        FACTS[f"rem_youden_{tgt}"] = float(-thr[j])
    save(pd.concat(roc_rows), "rem_roc")
    # Low-lying land outside every band: candidate defended / disconnected areas
    low = (v < 2.0)
    FACTS["low_ground_km2"] = float(low.sum() * 25 / 1e6)
    FACTS["low_ground_outside_pct"] = float(100 * (low & (b == 0)).sum() / low.sum())
    # Addresses: REM at each point
    rows_, cols_ = rasterio.transform.rowcol(transform, uprn.geometry.x.values, uprn.geometry.y.values)
    rows_, cols_ = np.clip(rows_, 0, shape[0] - 1), np.clip(cols_, 0, shape[1] - 1)
    ur = rem.data[rows_, cols_]
    FACTS["addr_low_outside"] = int(((ur < 1.5) & (uprn.rofrs.values == 0)).sum())
    FACTS["addr_low"] = int((ur < 1.5).sum())
    log(f"  AUC REM any={FACTS['auc_rem_any']:.3f} mh={FACTS['auc_rem_mh']:.3f}")


# --------------------------------------------------------------------------- vulnerability
SUSC = ["pct_under5", "pct_75plus", "pct_bad_health", "pct_disabled"]
ABIL = ["income_score", "pct_lone_pensioner", "pct_social_rent", "pct_private_rent",
        "pct_no_car", "pct_poor_english", "pct_recent_arrival", "pct_hh_dep3plus"]


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    return (x - x.mean()) / x.std(ddof=0)


def minmax(x: pd.DataFrame) -> pd.DataFrame:
    return (x - x.min()) / (x.max() - x.min())


def sfvi(ind: pd.DataFrame, susc=SUSC, abil=ABIL, norm=zscore, w=None) -> pd.Series:
    """Two-domain social flood vulnerability index (after Sayers et al. 2018):
    mean of the susceptibility and ability-to-cope domain means."""
    z = norm(ind[susc + abil])
    if w is None:
        w = pd.Series(1.0, index=susc + abil)
    s = (z[susc] * w[susc]).sum(axis=1) / w[susc].sum()
    a = (z[abil] * w[abil]).sum(axis=1) / w[abil].sum()
    return (s + a) / 2


def vulnerability(lsoa: gpd.GeoDataFrame) -> pd.DataFrame:
    cen = pd.read_csv(PROCESSED / "lsoa_census.csv").set_index("LSOA21CD")
    imd = pd.read_csv(PROCESSED / "lsoa_imd.csv").set_index("LSOA21CD")

    def col(key):
        return [c for c in imd.columns if key in c][0]

    ind = cen.join(pd.DataFrame({
        "income_score": imd[col("Income Score")],
        "imd_score": imd[col("Index of Multiple Deprivation (IMD) Score")],
        "imd_rank": imd[col("Index of Multiple Deprivation (IMD) Rank")],
        "imd_decile": imd[col("Index of Multiple Deprivation (IMD) Decile")],
    }))
    ind["sfvi"] = sfvi(ind)
    ind["sfvi_z"] = (ind.sfvi - ind.sfvi.mean()) / ind.sfvi.std(ddof=0)
    # Student-sensitive variant: drop private renting and recent arrivals,
    # both inflated by Oxford's large student population.
    abil_ns = [c for c in ABIL if c not in ("pct_private_rent", "pct_recent_arrival")]
    ind["sfvi_nostudent"] = sfvi(ind, abil=abil_ns)
    FACTS["rho_sfvi_nostudent"] = float(stats.spearmanr(ind.sfvi, ind.sfvi_nostudent).statistic)

    # Monte Carlo uncertainty (Tate 2012): random weights, normalisation and one dropped indicator
    n = 5000
    allv = SUSC + ABIL
    ranks = np.empty((n, len(ind)))
    for k in range(n):
        w = pd.Series(RNG.dirichlet(np.ones(len(allv))) * len(allv), index=allv)
        drop = RNG.choice(allv)
        s = [c for c in SUSC if c != drop]
        a = [c for c in ABIL if c != drop]
        norm = zscore if RNG.random() < 0.5 else minmax
        v = sfvi(ind, s, a, norm, w)
        ranks[k] = v.rank(ascending=False).values
    unc = pd.DataFrame({"LSOA21CD": ind.index, "rank_median": np.median(ranks, axis=0),
                        "rank_p05": np.percentile(ranks, 5, axis=0),
                        "rank_p95": np.percentile(ranks, 95, axis=0),
                        "p_top_quintile": (ranks <= len(ind) / 5).mean(axis=0)})
    save(unc, "sfvi_uncertainty")
    out = ind.reset_index()
    save(out, "lsoa_vulnerability")
    # Indicator correlation matrix (for the methods appendix)
    save(ind[allv].corr(method="spearman").round(2).reset_index(names="indicator"), "indicator_corr")
    return out


# --------------------------------------------------------------------------- inequality
def concentration_index(y: np.ndarray, w: np.ndarray, rank_var: np.ndarray) -> float:
    """Population-weighted concentration index of y, ranking from most to least deprived
    (negative = concentrated among the more deprived)."""
    order = np.argsort(-rank_var)  # highest deprivation score first
    y, w = y[order], w[order]
    cw = np.cumsum(w) / w.sum()
    r = cw - w / (2 * w.sum())  # fractional rank
    mu = np.average(y, weights=w)
    return float(2 * np.average((y - mu) * (r - np.average(r, weights=w)), weights=w) / mu)


def inequality(lsoa_geo: gpd.GeoDataFrame, vul: pd.DataFrame) -> gpd.GeoDataFrame:
    ex = pd.read_csv(TAB / "exposure_lsoa.csv")
    d = lsoa_geo.merge(ex, on="LSOA21CD").merge(vul, on="LSOA21CD")
    rows = []
    for e in ["pct_mh_rofrs", "pct_mh_rofsw", "pct_mh_any_present", "pct_mh_any_2050s",
              "pct_mh_rofrs_cc", "pct_mh_rofsw_cc"]:
        y, w = d[e].values, d["pop"].values
        ci = concentration_index(y / 100, w, d.imd_score.values)
        boots = []
        for _ in range(2000):
            i = RNG.integers(0, len(d), len(d))
            if y[i].sum() > 0:
                boots.append(concentration_index(y[i] / 100, w[i], d.imd_score.values[i]))
        rho = stats.spearmanr(d.imd_score, d[e])
        rho_v = stats.spearmanr(d.sfvi, d[e])
        rows.append({"exposure": e, "conc_index": ci, "ci_lo": np.percentile(boots, 2.5),
                     "ci_hi": np.percentile(boots, 97.5), "rho_imd": rho.statistic, "p_imd": rho.pvalue,
                     "rho_sfvi": rho_v.statistic, "p_sfvi": rho_v.pvalue})
    save(pd.DataFrame(rows), "inequality_stats")
    # Exposure by national IMD decile group (population weighted)
    d["imd_group"] = pd.cut(d.imd_decile, [0, 3, 7, 10], labels=["Deciles 1–3 (most deprived)",
                                                                  "Deciles 4–7", "Deciles 8–10 (least deprived)"])
    grp = d.groupby("imd_group", observed=True).agg(
        lsoas=("LSOA21CD", "count"), pop=("pop", "sum"),
        p_mh_rofrs=("p_mh_rofrs", "sum"), p_mh_rofsw=("p_mh_rofsw", "sum"),
        p_mh_any_present=("p_mh_any_present", "sum"), p_mh_any_2050s=("p_mh_any_2050s", "sum")).reset_index()
    for c in ["p_mh_rofrs", "p_mh_rofsw", "p_mh_any_present", "p_mh_any_2050s"]:
        grp[c.replace("p_", "pct_", 1)] = 100 * grp[c] / grp["pop"]
    save(grp, "exposure_by_imd_group")
    # Concentration curve points (any source, present and 2050s)
    cc = []
    for e in ["p_mh_any_present", "p_mh_any_2050s"]:
        o = d.sort_values("imd_score", ascending=False)
        cc.append(pd.DataFrame({"exposure": e, "cum_pop": np.r_[0, o["pop"].cumsum() / o["pop"].sum()],
                                "cum_exposed": np.r_[0, o[e].cumsum() / o[e].sum()]}))
    save(pd.concat(cc), "concentration_curve")

    # Flood disadvantage: bivariate tertiles of exposure x vulnerability
    d["exp_t"] = pd.qcut(d.pct_mh_any_present.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    d["vul_t"] = pd.qcut(d.sfvi.rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    d["disadvantaged"] = (d.exp_t == 3) & (d.vul_t == 3)
    FACTS["n_lsoa"] = int(len(d))
    FACTS["n_disadvantaged"] = int(d.disadvantaged.sum())
    FACTS["people_mh_in_disadv"] = float(d.loc[d.disadvantaged, "p_mh_any_present"].sum())
    return d


def spatial(d: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    from esda.moran import Moran, Moran_BV, Moran_Local, Moran_Local_BV
    from libpysal.weights import Queen
    from scipy.stats import false_discovery_control
    w = Queen.from_dataframe(d, use_index=False)
    w.transform = "r"
    rows = []
    for v in ["pct_mh_any_present", "pct_mh_rofrs", "pct_mh_rofsw", "sfvi", "imd_score"]:
        m = Moran(d[v].values, w, permutations=9999)
        rows.append({"variable": v, "I": m.I, "p_sim": m.p_sim, "z": m.z_sim})
    bv = Moran_BV(d.sfvi.values, d.pct_mh_any_present.values, w, permutations=9999)
    rows.append({"variable": "bivariate: SFVI vs lag(exposure)", "I": bv.I, "p_sim": bv.p_sim, "z": bv.z_sim})
    save(pd.DataFrame(rows), "moran")
    lm = Moran_Local(d.pct_mh_any_present.values, w, permutations=9999, seed=1)
    q = false_discovery_control(lm.p_sim, method="bh")
    lab = {1: "High–High", 2: "Low–High", 3: "Low–Low", 4: "High–Low"}
    d["lisa_exp"] = np.where(q < 0.05, pd.Series(lm.q).map(lab).values, "Not significant")
    lb = Moran_Local_BV(d.sfvi.values, d.pct_mh_any_present.values, w, permutations=9999, seed=1)
    qb = false_discovery_control(lb.p_sim, method="bh")
    d["lisa_bv"] = np.where(qb < 0.05, pd.Series(lb.q).map(lab).values, "Not significant")
    d["lisa_bv_raw"] = np.where(lb.p_sim < 0.05, pd.Series(lb.q).map(lab).values, "Not significant")
    FACTS["lisa_exp_hh"] = int((d.lisa_exp == "High–High").sum())
    FACTS["lisa_bv_hh_fdr"] = int((d.lisa_bv == "High–High").sum())
    FACTS["lisa_bv_hh_raw"] = int((d.lisa_bv_raw == "High–High").sum())
    return d


def label_places(d: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Name each LSOA by the nearest OS populated place, and save the LSOA table."""
    n = gpd.read_file(GPKG, layer="os_namedplace")
    n = n[n.CLASSIFICA == "Populated Place"][["DISTNAME", "geometry"]]
    c = d[["LSOA21CD", "geometry"]].copy()
    c["geometry"] = d.representative_point()
    j = gpd.sjoin_nearest(c, n, how="left").drop_duplicates("LSOA21CD").set_index("LSOA21CD")
    d["place"] = j.loc[d.LSOA21CD, "DISTNAME"].str.title().replace({"Oxford": "City centre"}).values
    unc = pd.read_csv(TAB / "sfvi_uncertainty.csv")
    t = d.drop(columns="geometry").merge(unc, on="LSOA21CD")
    t["delta_mh_any"] = t.p_mh_any_2050s - t.p_mh_any_present
    save(t, "lsoa_table")
    grp = pd.read_csv(TAB / "exposure_by_imd_group.csv")
    FACTS["growth_by_imd_group"] = dict(zip(grp.imd_group, 100 * (grp.p_mh_any_2050s / grp.p_mh_any_present - 1)))
    return d


if __name__ == "__main__":
    lad = gpd.read_file(GPKG, layer="lad")
    lsoa = gpd.read_file(GPKG, layer="lsoa")
    uprn = gpd.read_file(GPKG, layer="uprn")
    bld = gpd.read_file(GPKG, layer="buildings")
    log("Exposure")
    exposure(uprn, bld)
    baseline_compare(float(lad.area.sum() / 1e6))
    log("Validation")
    validation(lad)
    log("Terrain")
    terrain(lad, uprn)
    log("Vulnerability")
    vul = vulnerability(lsoa)
    log("Inequality")
    d = inequality(lsoa, vul)
    log("Spatial")
    d = spatial(d)
    d = label_places(d)
    d.to_file(RESULTS / "lsoa_results.gpkg", layer="lsoa")
    (TAB / "facts.json").write_text(json.dumps(FACTS, indent=2, default=float))
    log(json.dumps(FACTS, indent=2, default=float))
