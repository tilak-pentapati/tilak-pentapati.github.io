"""Draw the web figures for the project page into ../figures/ (150 dpi PNG) and
the listing thumbnail (SVG). Run after a_analysis.py:

    /Users/jay/anaconda3/envs/envs563/bin/python -I projects/python/flood_risk_oxford/analysis/c_page_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import LightSource, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from _common import BAND_ORDER, PROCESSED, RESULTS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
GPKG = PROCESSED / "oxford.gpkg"
TAB = RESULTS / "tables"
FACTS = json.loads((TAB / "facts.json").read_text())

INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
RIVER = {"Very Low": "#deebf7", "Low": "#9ecae1", "Medium": "#4292c6", "High": "#08306b"}
SURF = {"Low": "#dadaeb", "Medium": "#9e9ac8", "High": "#54278f"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

lad = gpd.read_file(GPKG, layer="lad")
X0, Y0, X1, Y1 = lad.total_bounds
PAD = 300


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def base_axes(ax):
    ax.set_xlim(X0 - PAD, X1 + PAD)
    ax.set_ylim(Y0 - PAD, Y1 + PAD)
    ax.set_aspect("equal")
    ax.set_axis_off()


def hillshade(ax, alpha=0.55):
    with rasterio.open(PROCESSED / "dtm_5m.tif") as r:
        dtm = r.read(1, masked=True)
        b = r.bounds
    hs = LightSource(azdeg=315, altdeg=40).hillshade(dtm.filled(float(np.ma.median(dtm))), vert_exag=4, dx=5, dy=5)
    ax.imshow(hs, cmap="Greys_r", extent=(b.left, b.right, b.bottom, b.top), alpha=alpha, vmin=0, vmax=1.2,
              zorder=0)


def outline(ax, lw=1.0):
    lad.boundary.plot(ax=ax, color=INK, lw=lw, zorder=6)


def rivers(ax):
    w = gpd.read_file(GPKG, layer="os_surfacewater_area")
    w.clip(lad.buffer(PAD)).plot(ax=ax, color="#0ea5e9", lw=0, zorder=5)


def scalebar(ax, length=2000):
    x, y = X0 + 200, Y0 - PAD + 250
    ax.add_patch(Rectangle((x, y), length, 80, color=INK, zorder=7))
    ax.text(x + length / 2, y + 180, f"{length // 1000} km", ha="center", fontsize=8, color=INK, zorder=7)


def flood_layer(ax, name, colors):
    g = gpd.read_file(GPKG, layer=name)
    for band in [b for b in BAND_ORDER if b in colors]:
        s = g[g.band == band]
        if len(s):
            s.plot(ax=ax, color=colors[band], lw=0, zorder=2 + BAND_ORDER.index(band) * 0.1)


# --------------------------------------------------------------------------- 1 study area
def fig_study_area():
    fig, ax = plt.subplots(figsize=(8, 8.6))
    hillshade(ax)
    flood_layer(ax, "rofrs", RIVER)
    rivers(ax)
    outline(ax, 1.4)
    names = gpd.read_file(GPKG, layer="os_namedplace")
    tcol = [c for c in names.columns if c.lower() in ("distname", "name", "text")][0]
    kind = [c for c in names.columns if c.lower() in ("classifica", "classification", "fontheight")]
    keep = ["Botley", "Osney", "Jericho", "Grandpont", "New Hinksey", "Wolvercote", "Marston", "Headington",
            "Cowley", "Blackbird Leys", "Iffley", "Summertown", "Littlemore", "Kennington", "Port Meadow",
            "Binsey", "Rose Hill", "Barton", "Kidlington", "Abingdon Road"]
    n = names[names[tcol].isin(keep)].drop_duplicates(tcol)
    n = n[n.within(lad.buffer(800).union_all())]
    for _, r in n.iterrows():
        p = r.geometry.representative_point()
        ax.text(p.x, p.y, r[tcol], fontsize=7.5, color=INK, ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    handles = [Patch(color=RIVER[b], label=b) for b in reversed(BAND_ORDER)] + \
              [Patch(color="#0ea5e9", label="River / water body"), Line2D([], [], color=INK, label="Oxford district")]
    ax.legend(handles=handles, loc="upper right", title="Rivers: annual chance of flooding",
              title_fontsize=8.5, fontsize=8, frameon=True, facecolor="white", framealpha=0.9)
    base_axes(ax)
    scalebar(ax)
    save(fig, "study_area")


# --------------------------------------------------------------------------- 2 scenarios
def fig_scenarios():
    fig, axes = plt.subplots(2, 2, figsize=(10, 11))
    spec = [("rofrs", RIVER, "Rivers, present day"), ("rofrs_cc", RIVER, "Rivers, 2050s (central allowance)"),
            ("rofsw", SURF, "Surface water, present day"), ("rofsw_cc", SURF, "Surface water, 2050s")]
    for ax, (name, cols, title) in zip(axes.flat, spec):
        hillshade(ax, 0.35)
        flood_layer(ax, name, cols)
        outline(ax, 0.8)
        base_axes(ax)
        ax.set_title(title)
    axes[0, 0].legend(handles=[Patch(color=RIVER[b], label=b) for b in reversed(BAND_ORDER)], loc="lower left",
                      fontsize=8, frameon=True, facecolor="white")
    axes[1, 0].legend(handles=[Patch(color=SURF[b], label=b) for b in ("High", "Medium", "Low")], loc="lower left",
                      fontsize=8, frameon=True, facecolor="white")
    fig.subplots_adjust(wspace=0.02, hspace=0.08)
    save(fig, "scenarios")


# --------------------------------------------------------------------------- 3 exposure bars
def fig_exposure():
    t = pd.read_csv(TAB / "exposure_city.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, src, cols in [(axes[0], "rofrs", RIVER), (axes[1], "rofsw", SURF)]:
        bands = [b for b in reversed(BAND_ORDER) if b in cols and b != "Very Low"]
        x = np.arange(len(bands))
        for k, (lyr, lab, hatch) in enumerate([(src, "Present day", None), (src + "_cc", "2050s", "///")]):
            v = t[t.layer == lyr].set_index("band").reindex(bands).people.values
            bars = ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=[cols[b] for b in bands], hatch=hatch,
                          edgecolor="white" if hatch else "none", label=lab)
            for bx, bv in zip(bars, v):
                ax.text(bx.get_x() + bx.get_width() / 2, bv, f"{bv:,.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, bands)
        ax.set_title("Rivers" if src == "rofrs" else "Surface water")
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Residents (building-weighted estimate)")
    axes[1].legend(handles=[Patch(fc="#94a3b8", label="Present day"),
                            Patch(fc="#94a3b8", hatch="///", ec="white", label="2050s")], loc="upper left")
    save(fig, "exposure_bars")


# --------------------------------------------------------------------------- 4 terrain
def fig_terrain():
    with rasterio.open(PROCESSED / "rem_5m.tif") as r:
        rem = r.read(1, masked=True)
        b = r.bounds
    fig = plt.figure(figsize=(11, 5.6))
    ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
    hillshade(ax, 0.4)
    im = ax.imshow(np.ma.masked_greater(rem, 8), cmap="YlGnBu_r", vmin=0, vmax=8,
                   extent=(b.left, b.right, b.bottom, b.top), alpha=0.85, zorder=1)
    g = gpd.read_file(GPKG, layer="rofrs")
    g[g.band.isin(["High", "Medium"])].boundary.plot(ax=ax, color="#b91c1c", lw=0.5, zorder=3)
    outline(ax)
    base_axes(ax)
    cax = ax.inset_axes([0.62, 0.93, 0.33, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Height above nearest river (m)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title("Relative elevation; red = Medium/High river band edge")
    s = pd.read_csv(TAB / "rem_sample.csv")
    ax2 = fig.add_axes([0.58, 0.12, 0.4, 0.76])
    labels = ["Outside"] + BAND_ORDER
    data = [s.loc[s["rank"] == k, "rem"].clip(-2, 30).values for k in range(5)]
    keep = [i for i, d in enumerate(data) if len(d) > 50]
    bp = ax2.boxplot([data[i] for i in keep], orientation="horizontal", whis=(5, 95), showfliers=False, patch_artist=True,
                     widths=0.55, medianprops=dict(color=INK))
    for patch, i in zip(bp["boxes"], keep):
        patch.set_facecolor("#e2e8f0" if i == 0 else RIVER[BAND_ORDER[i - 1]])
    ax2.set_yticks(range(1, len(keep) + 1), [labels[i] for i in keep])
    ax2.set_xlabel("Height above nearest river (m), 5th–95th percentile whiskers")
    ax2.set_title(f"River bands sit within a few metres of the channel (AUC {FACTS['auc_rem_any']:.2f})")
    ax2.xaxis.grid(True, color=GRID)
    save(fig, "terrain")


# --------------------------------------------------------------------------- 5 validation
def fig_validation():
    t = pd.read_csv(TAB / "validation_recorded.csv")
    t = t[t.area_km2 > 0.05].copy()
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.2))
    left = np.zeros(len(t))
    for band in reversed(BAND_ORDER):
        v = t[f"pct_{band}"].values
        ax.barh(t.event, v, left=left, color=RIVER[band], label=band)
        left += v
    ax.barh(t.event, t.pct_outside, left=left, color="#fca5a5", label="Outside all river bands")
    for y, (a, n) in enumerate(zip(t.area_km2, t.n_outlines)):
        ax.text(101, y, f"{a:.2f} km²", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, 112)
    ax.invert_yaxis()
    ax.set_xlabel("Share of recorded flood extent (%)")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=8)
    save(fig, "validation")


# --------------------------------------------------------------------------- 6 LSOA maps
def lsoa_results():
    return gpd.read_file(RESULTS / "lsoa_results.gpkg", layer="lsoa")


def fig_lsoa_maps(d):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    import mapclassify
    for ax, col, cmap, title, lab in [
        (axes[0], "pct_mh_any_present", "Blues", "Residents at Medium/High risk, any source (%)", "%"),
        (axes[1], "sfvi_z", "OrRd", "Social flood vulnerability index (z)", "z")]:
        k = mapclassify.FisherJenks(d[col], k=5)
        d.assign(c=k.yb).plot(ax=ax, column="c", cmap=cmap, edgecolor="#94a3b8", lw=0.3, categorical=False)
        base_axes(ax)
        outline(ax, 0.8)
        ax.set_title(title)
        edges = [d[col].min()] + list(k.bins)
        cm = plt.get_cmap(cmap)
        hs = [Patch(color=cm(i / 4), label=f"{edges[i]:.1f} – {edges[i + 1]:.1f}") for i in range(5)]
        ax.legend(handles=hs, loc="lower left", fontsize=8, frameon=True, facecolor="white", title=lab)
    save(fig, "lsoa_maps")


BIV = {  # Stevens' blue–red 3x3 (exposure on x, vulnerability on y)
    (1, 1): "#e8e8e8", (2, 1): "#b5c0da", (3, 1): "#6c83b5",
    (1, 2): "#dfb0d6", (2, 2): "#a5add3", (3, 2): "#5698b9",
    (1, 3): "#be64ac", (2, 3): "#8c62aa", (3, 3): "#3b4994"}


def fig_bivariate(d):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_axes([0, 0, 0.75, 1])
    d.plot(ax=ax, color=[BIV[(e, v)] for e, v in zip(d.exp_t, d.vul_t)], edgecolor="white", lw=0.4)
    d[d.disadvantaged].boundary.plot(ax=ax, color=INK, lw=1.4)
    hillshade(ax, 0.0)
    base_axes(ax)
    outline(ax, 0.8)
    lg = fig.add_axes([0.76, 0.35, 0.18, 0.25])
    for (e, v), c in BIV.items():
        lg.add_patch(Rectangle((e - 1, v - 1), 1, 1, color=c))
    lg.set_xlim(0, 3)
    lg.set_ylim(0, 3)
    lg.set_xticks([0.5, 2.5], ["low", "high"])
    lg.set_yticks([0.5, 2.5], ["low", "high"])
    lg.set_xlabel("Flood exposure →")
    lg.set_ylabel("Social vulnerability →")
    for s in lg.spines.values():
        s.set_visible(False)
    fig.text(0.76, 0.24, "Outlined: highest tertile of both\n(flood disadvantage)", fontsize=8.5, color=INK, va="top")
    save(fig, "bivariate")


def fig_inequality():
    cc = pd.read_csv(TAB / "concentration_curve.csv")
    grp = pd.read_csv(TAB / "exposure_by_imd_group.csv")
    st = pd.read_csv(TAB / "inequality_stats.csv").set_index("exposure")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", label="Equal share")
    for e, c, lab in [("p_mh_any_present", "#1d4ed8", "Present day"), ("p_mh_any_2050s", "#7c3aed", "2050s")]:
        s = cc[cc.exposure == e]
        ci = st.loc[e.replace("p_", "pct_", 1), "conc_index"]
        ax.plot(s.cum_pop, s.cum_exposed, color=c, lw=2, label=f"{lab} (C = {ci:+.2f})")
    ax.set_xlabel("Cumulative share of residents, most deprived LSOA first")
    ax.set_ylabel("Cumulative share of residents\nat Medium/High risk")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Concentration curve, any source")
    ax = axes[1]
    x = np.arange(len(grp))
    for k, (c, lab, col) in enumerate([("pct_mh_rofrs", "Rivers", RIVER["Medium"]),
                                       ("pct_mh_rofsw", "Surface water", SURF["Medium"]),
                                       ("pct_mh_any_present", "Any source", "#475569"),
                                       ("pct_mh_any_2050s", "Any source, 2050s", "#cbd5e1")]):
        bars = ax.bar(x + (k - 1.5) * 0.21, grp[c], 0.19, color=col, label=lab)
        for b_, v in zip(bars, grp[c]):
            ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [g.replace(" (", "\n(") for g in grp.imd_group], fontsize=8.5)
    ax.set_ylabel("Residents at Medium/High risk (%)")
    ax.set_title("Exposure by national IMD 2025 decile group")
    ax.legend(fontsize=8.5)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    save(fig, "inequality")


def fig_uncertainty(d):
    u = pd.read_csv(TAB / "sfvi_uncertainty.csv").merge(d[["LSOA21CD", "LSOA21NM", "exp_t", "pct_mh_any_present"]],
                                                       on="LSOA21CD")
    u = u.sort_values("rank_median").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    col = {1: "#cbd5e1", 2: "#93c5fd", 3: "#1d4ed8"}
    for i, r in u.iterrows():
        ax.plot([i, i], [r.rank_p05, r.rank_p95], color=col[r.exp_t], lw=1.6, alpha=0.9)
        ax.plot(i, r.rank_median, "o", ms=3, color=col[r.exp_t])
    ax.invert_yaxis()
    ax.axhline(len(u) / 5, color=MUTED, lw=0.8, ls="--")
    ax.text(len(u) - 1, len(u) / 5 - 1.5, "top fifth", ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("LSOAs ordered by median vulnerability rank")
    ax.set_ylabel("Vulnerability rank (1 = most)")
    ax.legend(handles=[Line2D([], [], color=col[k], lw=2, label=l) for k, l in
                       [(3, "High exposure tertile"), (2, "Middle"), (1, "Low")]], loc="lower left", fontsize=8.5)
    ax.set_title("Rank uncertainty under 5,000 alternative index constructions (90% intervals)")
    save(fig, "uncertainty")


def fig_lisa(d):
    cols = {"High–High": "#b91c1c", "Low–Low": "#1d4ed8", "High–Low": "#fca5a5", "Low–High": "#93c5fd",
            "Not significant": "#f1f5f9"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, c, t in [(axes[0], "lisa_exp", "Local Moran: exposure (FDR 5%)"),
                     (axes[1], "lisa_bv_raw", "Bivariate local Moran: vulnerability vs\nneighbours' exposure (p < 0.05, uncorrected)")]:
        d.plot(ax=ax, color=d[c].map(cols), edgecolor="white", lw=0.4)
        base_axes(ax)
        outline(ax, 0.8)
        ax.set_title(t)
    axes[0].legend(handles=[Patch(color=v, label=k) for k, v in cols.items()], loc="lower left", fontsize=8,
                   frameon=True, facecolor="white")
    save(fig, "lisa")


# --------------------------------------------------------------------------- thumbnail
def thumbnail():
    g = gpd.read_file(GPKG, layer="rofrs")
    g["geometry"] = g.geometry.simplify(12)
    scale = 560 / (Y1 - Y0)
    ox = 40 + (560 - (X1 - X0) * scale) / 2

    def path(geom):
        polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        out = []
        for p in polys:
            for ring in [p.exterior, *p.interiors]:
                pts = [(ox + (x - X0) * scale, 45 + (Y1 - y) * scale) for x, y in ring.coords]
                out.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
        return "".join(out)

    shapes = "\n".join(f'<path d="{path(r.geometry)}" fill="{RIVER[r.band]}" fill-rule="evenodd"/>'
                       for _, r in g.sort_values("rank").iterrows())
    border = path(lad.geometry.simplify(20).iloc[0])
    pres = FACTS["people_any_mh_present"]
    fut = FACTS["people_any_mh_2050s"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 650" width="100%" height="100%" style="background-color: #f8fafc; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
<rect width="1000" height="650" fill="#f8fafc"/>
<path d="{border}" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>
{shapes}
<text x="600" y="210" font-size="30" font-weight="600" fill="#0f172a">Who lives with</text>
<text x="600" y="250" font-size="30" font-weight="600" fill="#0f172a">flood risk in Oxford?</text>
<text x="600" y="320" font-size="19" fill="#475569">Residents at ≥1% annual chance</text>
<text x="600" y="345" font-size="19" fill="#475569">from rivers or surface water</text>
<text x="600" y="410" font-size="44" font-weight="700" fill="#08306b">{pres / 1000:.1f}k → {fut / 1000:.1f}k</text>
<text x="600" y="440" font-size="17" fill="#475569">present day → 2050s</text>
<g font-size="15" fill="#334155">
<rect x="600" y="490" width="22" height="16" fill="{RIVER['High']}"/><text x="630" y="503">High</text>
<rect x="700" y="490" width="22" height="16" fill="{RIVER['Medium']}"/><text x="730" y="503">Medium</text>
<rect x="820" y="490" width="22" height="16" fill="{RIVER['Low']}"/><text x="850" y="503">Low</text>
</g>
</svg>"""
    (OUT.parent / "thumbnail.svg").write_text(svg)


if __name__ == "__main__":
    fig_study_area()
    fig_scenarios()
    fig_exposure()
    fig_terrain()
    fig_validation()
    d = lsoa_results()
    fig_lsoa_maps(d)
    fig_bivariate(d)
    fig_inequality()
    fig_uncertainty(d)
    fig_lisa(d)
    thumbnail()
    print("figures written to", OUT)
