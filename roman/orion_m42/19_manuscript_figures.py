#!/usr/bin/env python3
"""Phase 19: figures of the reanalysis (scripts 09-18) for the manuscript.

Reads finished products only and writes PNG previews.  The SVG files in outputs/figures are the vector versions of
the same figures.

Colours keep one meaning throughout: blue = Roman sources of this study, amber = background model or lost flux,
magenta = known substellar objects, grey = field stars and context.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

import reanalysis_lib as rl
from astro_models import eval_honaker26_color
from config import FIG_DIR, FILTERS, REANALYSIS_DIR, TABLE_DIR, TILES, get_l3_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import svg_style  # noqa: E402

BLUE, AMBER, MAGENTA, GREY, LIGHT, INK = "#1d4ed8", "#d97706", "#be185d", "#64748b", "#cbd5e1", "#1f2937"
T_BLUE, T_AMBER, T_GREY = "#dbeafe", "#fde7c7", "#eef1f5"
RA0, DEC0 = 83.8186, -5.3897


def style() -> None:
    svg_style.apply_tutorial_rcparams(fonttype="none")
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8.2, "axes.labelsize": 7.8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
                         "axes.linewidth": 0.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3, "legend.handlelength": 1.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.borderpad": 0.35, "legend.labelspacing": 0.35, "axes.titlelocation": "left"})


def table(name: str):
    p = TABLE_DIR / name
    return json.loads(p.read_text()) if name.endswith(".json") else pd.read_csv(p)


def offsets(ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """Offsets from theta1 Ori C in arcmin, east positive."""
    return (np.asarray(ra, float) - RA0) * np.cos(np.deg2rad(DEC0)) * 60.0, (np.asarray(dec, float) - DEC0) * 60.0


# ----------------------------------------------------------------------------------------------------------
def fig_integrity() -> None:
    p11, p09 = rl.phase("11_coadd_integrity_and_registration"), rl.phase("09_contamination_control_field")
    maps, fp = p11.load_validity("science"), p09.Footprint(TILES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.25), gridspec_kw={"width_ratios": [1.62, 1.0], "wspace": 0.2})
    c = (np.arange(p11.NB) + 0.5) * p11.BLOCK - 0.5
    xx, yy = np.meshgrid(c, c)
    for t in TILES:
        st = p11.combine([maps[t][f] for f in p11.TIER_B_BANDS])
        ra, dec = fp.wcs[t].pixel_to_world_values(xx.ravel(), yy.ravel())
        X, Y = (v.reshape(xx.shape)[::2, ::2] for v in offsets(ra, dec))
        for mask, col in ((st == 1, T_BLUE), ((st == -1) | (st == 0), T_AMBER), ((st == -2) | (st == -3), T_GREY)):
            m = mask[::2, ::2].astype(float)
            if m.any():
                a.contourf(X, Y, m, levels=[0.5, 1.5], colors=[col])
        cr, cd = fp.wcs[t].pixel_to_world_values(np.array([0, 4999, 4999, 0, 0.0]), np.array([0, 0, 4999, 4999, 0.0]))
        a.plot(*offsets(cr, cd), color=GREY, lw=0.6)
        cx, cy = offsets(*fp.wcs[t].pixel_to_world_values(2500, 4560))
        a.text(cx, cy, t[-6:], ha="center", va="top", fontsize=6.4, color=INK, zorder=7, path_effects=[withStroke(linewidth=2.2, foreground="white")])
    v = table("phase11_candidate_validity.csv")
    v = v[v["is_pmo_dropout_cand"].astype(bool)]
    x, y = offsets(v["ra"], v["dec"])
    ok = (v["status_tier_b_filters"] == "good").to_numpy()
    a.scatter(x[~ok], y[~ok], s=11, facecolors="none", edgecolors=AMBER, linewidths=0.8, zorder=4)
    a.scatter(x[ok], y[ok], s=11, color=BLUE, edgecolors="white", linewidths=0.3, zorder=5)
    a.plot(0, 0, marker="*", color=INK, ms=7, mec="white", mew=0.5, zorder=6)
    a.text(-0.25, 0.1, r"$\theta^1$ Ori C", fontsize=6.4, color=INK)
    a.set_xlim(7.0, -7.2)
    a.set_aspect("equal")
    a.set_xlabel("offset east (arcmin)")
    a.set_ylabel("offset north (arcmin)")
    a.set_title("(a) Where the photometry is verified")
    a.legend(handles=[Patch(fc=T_BLUE, ec=GREY, lw=0.4, label="verified"), Patch(fc=T_AMBER, ec=GREY, lw=0.4, label="misaligned or inconclusive"), Patch(fc=T_GREY, ec=GREY, lw=0.4, label="no data / untested"),
                      Line2D([], [], marker="o", ls="", color=BLUE, ms=3.6, label=f"dropout, verified ({ok.sum()})"),
                      Line2D([], [], marker="o", ls="", mfc="none", color=AMBER, ms=3.6, label=f"dropout, not verified ({(~ok).sum()})")],
             loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, columnspacing=1.2, handletextpad=0.5)

    h, hc = table("phase11_zone_health_science.csv"), table("phase11_zone_health_control.csv")
    rng = np.random.default_rng(1)
    top = 2.3
    for i, f in enumerate(("F106", "F146", "F158", "F213")):
        for d, n_in, col, off, kw in ((hc, "multi", LIGHT, -0.27, {"s": 9}), (h, "one", BLUE, 0.0, {"s": 15, "marker": "s"}), (h, "multi", AMBER, 0.27, {"s": 17})):
            g = d[(d["filter"] == f) & (d["n_flux"] >= 4) & ((d["n_inputs"] == 1) if n_in == "one" else (d["n_inputs"] > 1))]
            z = g["flux_loss_mag"].to_numpy()
            px = i + off + rng.uniform(-0.07, 0.07, len(z))
            b.scatter(px[z <= top], z[z <= top], color=col, edgecolors="white", linewidths=0.3, zorder=3, **kw)
            b.scatter(px[z > top], np.full((z > top).sum(), top), marker="^", color=col, s=20, zorder=3)
    b.axhspan(-0.45, p11.FLUX_GOOD_MAX, color=T_BLUE, zorder=0, lw=0)
    b.axhline(p11.FLUX_BAD_MIN, color=GREY, lw=0.7, ls=(0, (4, 3)))
    b.set_xticks(range(4), ["F106", "F146", "F158", "F213"])
    b.set_xlim(-0.55, 3.55)
    b.set_ylim(-0.45, 2.45)
    b.set_ylabel("median flux lost in zone (mag)")
    b.set_title("(b) Flux loss by number of input images")
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=LIGHT, ms=4, label="control field, two or three inputs"), Line2D([], [], marker="s", ls="", color=BLUE, ms=4, label="cluster field, one input"),
                      Line2D([], [], marker="o", ls="", color=AMBER, ms=4, label="cluster field, two or three inputs")],
             loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
    fig.canvas.draw()
    pa, pb = a.get_position(), b.get_position()
    b.set_position([pb.x0, pa.y0, pb.width, pa.height])
    fig.savefig(FIG_DIR / "fig14_coadd_integrity.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
CUTOUT_ROWS = (("star_x41y56", "Star, skycell x41y56"), ("star_x39y57", "Star, skycell x39y57"), (775, "Dropout #775 (M8)\nverified photometry"), (1547, "Dropout #1547\nF158 flux lost"),
               (1183, "#1183 with #262"))


def fig_cutouts() -> None:
    import asdf

    master = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    half = 30
    g = master[master["gaia_matched"].astype(bool) & master["gaia_phot_g_mean_mag"].between(17.5, 20.5) & (master["nn_arcsec"] > 2.5) & (master["edge_dist_px"] > 150)]
    pick = {}
    zones = rl.phase("11_coadd_integrity_and_registration")
    z = zones.build_zones(TILES)
    for key, tile, filt, want in (("star_x41y56", "083m06x41y56", "F213", (17, 21, 65)), ("star_x39y57", "083m06x39y57", "F158", (3,))):
        s = g[g["tile"] == tile]
        zid = zones.zone_of(z[tile], filt, s["x_gaia"].to_numpy(), s["y_gaia"].to_numpy()).astype(int)
        s = s[np.isin(zid, want)]
        pick[key] = int(s["mag_F158"].sub(16.2).abs().idxmin())
    fig, axs = plt.subplots(len(CUTOUT_ROWS), 5, figsize=(5.6, 5.75), gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for r, (key, label) in enumerate(CUTOUT_ROWS):
        s = master.loc[pick.get(key, key)]
        for k, f in enumerate(FILTERS):
            with asdf.open(get_l3_path(s["tile"], f), lazy_load=True, memmap=True) as af:
                img = np.asarray(af["roman"]["data"], dtype=np.float32)
            x, y = int(round(s["x_gaia"])), int(round(s["y_gaia"]))
            st = img[y - half: y + half + 1, x - half: x + half + 1]
            fin = st[np.isfinite(st)]
            ax = axs[r, k]
            ax.set_facecolor("#1f2937")
            if len(fin):
                med = np.median(fin)
                sd = 1.4826 * np.median(np.abs(fin - med))
                hi = med + max(14 * sd, 0.15 * (np.percentile(fin, 99.7) - med))
                ax.imshow(st, origin="lower", cmap="gray", vmin=med - 2 * sd, vmax=hi, interpolation="nearest")
            ax.add_patch(plt.Circle((half, half), 6, fill=False, ec="#fbbf24", lw=0.8))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
            if r == 0:
                ax.set_title(f, fontsize=8, loc="center")
            if k == 0:
                ax.set_ylabel(label, fontsize=6.8, rotation=0, ha="right", va="center", labelpad=6)
    ax = axs[-1, -1]
    ax.plot([38, 38 + 1 / 0.055], [5, 5], color="white", lw=1.4)
    ax.text(38 + 9, 8, '1"', color="white", fontsize=6.5, ha="center")
    fig.savefig(FIG_DIR / "fig15_misalignment_cutout_gallery.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("  cutout stars:", pick)


# ----------------------------------------------------------------------------------------------------------
def fig_zero_points() -> None:
    d = table("phase10_summary.json")["d_zero_points"]["stratified_by_tile_group"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.75), gridspec_kw={"wspace": 0.24, "width_ratios": [1.05, 1.0]})
    pub = {"F106": 0.580, "F158": 0.674, "F213": 0.447}
    bands = ("F106", "F158", "F213")
    for i, f in enumerate(bands):
        ctl, east = d[f]["control_field"], d[f]["science_east_x39"]["hawki_drass16"]["pristine_profile"]
        oth = d[f]["science_other_four"]["hawki_drass16"]["all_clean"]
        a.scatter(i - 0.3, pub[f], marker="x", color=INK, s=34, linewidths=1.5, zorder=3)
        a.errorbar(i - 0.1, oth["median"], oth["se_boot"], fmt="o", color=AMBER, ms=5, capsize=0, lw=1.2)
        a.errorbar(i + 0.1, east["median"], east["se_boot"], fmt="s", color=BLUE, ms=5, capsize=0, lw=1.2)
        a.errorbar(i + 0.3, ctl["weighted_mean_native"], ctl["spread_between_anchors_sd"], fmt="o", color=GREY, ms=5, capsize=0, lw=1.2)
        a.scatter(i + 0.3, ctl["rescaled_to_control_ee"], marker="o", facecolors="white", edgecolors=GREY, s=24, linewidths=1.1, zorder=3)
    a.axhline(0, color=GREY, lw=0.7)
    a.set_xticks(range(3), bands)
    a.set_ylim(-0.03, 0.86)
    a.set_ylabel("Roman minus ground-based (mag)")
    a.set_title("(a) Zero point of the catalog magnitudes")
    a.legend(handles=[Line2D([], [], marker="x", ls="", color=INK, ms=5, mew=1.5, label="v0.1.0 of this paper"), Line2D([], [], marker="o", ls="", color=AMBER, ms=4.5, label="cluster, other four skycells"),
                      Line2D([], [], marker="s", ls="", color=BLUE, ms=4.5, label="cluster, eastern skycells, stellar profiles"), Line2D([], [], marker="o", ls="", color=GREY, ms=4.5, label="control field"),
                      Line2D([], [], marker="o", ls="", mfc="white", color=GREY, ms=4.5, label="control field, own aperture correction")],
             loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, columnspacing=1.0)
    t = table("phase10_isochrones_roman.csv")
    t = t[(t["model"] == "ATMO2020") & (t["atmosphere"] == "ATMO 2020 CEQ")]
    for age, col in ((1.0, "#93b4f5"), (3.0, "#3b6fe0"), (10.0, "#16357f")):
        g = t[np.isclose(t["age_myr"], age)].sort_values("mass_mjup")
        b.plot(g["mass_mjup"], g["M_F213_AB"], color=col, lw=1.7)
        x0, right = {1.0: (2.7, False), 3.0: (3.45, True), 10.0: (6.6, True)}[age]
        y0 = float(np.interp(x0, g["mass_mjup"], g["M_F213_AB"]))
        b.text(x0 * (1.04 if right else 0.96), y0 + (0.12 if right else -0.12), f"{age:g} Myr", ha="left" if right else "right", va="top" if right else "bottom", fontsize=6.8, color=INK)
    b.scatter([13, 5, 2.5], [12.0, 13.8, 15.2], marker="x", color=INK, s=30, linewidths=1.4, zorder=4, label="mass labels of v0.1.0")
    r = table("phase12_refit_summary.json")["luminosity"]["M_F213_0_calibrated_percentiles_0_16_50_84_100"]
    b.axhspan(r[0], r[4], color=T_BLUE, zorder=0, lw=0)
    b.text(52, r[4] - 0.12, "F062-dropouts,\nif cluster members", fontsize=6.6, color=INK, ha="right", va="bottom")
    b.axvline(13, color=GREY, lw=0.7, ls=(0, (4, 3)))
    b.set_xscale("log")
    b.set_xlim(1, 60)
    b.set_ylim(17.5, 7.2)
    b.set_xticks([1, 2, 5, 13, 30], ["1", "2", "5", "13", "30"])
    b.minorticks_off()
    b.set_xlabel(r"mass ($M_{\mathrm{Jup}}$)")
    b.set_ylabel(r"$M_{F213}$ (AB)")
    b.set_title("(b) ATMO 2020 isochrones in F213")
    b.legend(loc="upper left", frameon=False)
    fig.savefig(FIG_DIR / "fig16_zero_points_isochrones.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def fig_extinction() -> None:
    from scipy.ndimage import map_coordinates

    s = table("phase13_reddening_slope.json")
    vec = table("phase10_summary.json")["b_extinction"]["slope_vs_rv_T3500_AV5"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.45), gridspec_kw={"wspace": 0.42, "width_ratios": [1.3, 1.0, 0.95]})
    z = np.load(REANALYSIS_DIR / "extinction" / "nicer_fullcov_map.npz")
    X, Y = np.meshgrid(*[offsets(z["ra_grid"], np.full(len(z["ra_grid"]), DEC0))[0], offsets(np.full(len(z["dec_grid"]), RA0), z["dec_grid"])[1]])
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eff5ff", "#93b4f5", "#1d4ed8", "#0f2a6b"])
    cf = a.contourf(X, Y, z["av_2d"], levels=np.arange(0, 22.1, 2), cmap=blues, extend="max")
    cb = fig.colorbar(cf, ax=a, orientation="horizontal", fraction=0.055, pad=0.26, ticks=[0, 5, 10, 15, 20])
    cb.set_label(r"$A_V$ (mag)", fontsize=7.4, labelpad=1)
    cb.outline.set_linewidth(0.5)
    a.plot(0, 0, marker="*", color=INK, ms=6, mec="white", mew=0.5)
    a.set_xlim(X.max(), X.min())
    a.set_aspect("equal")
    a.set_xlabel("offset east (arcmin)")
    a.set_ylabel("offset north (arcmin)")
    a.set_title("(a) Extinction, verified stars")

    # (b) slopes against the laws
    for law, col in (("G23", BLUE), ("F99", AMBER)):
        rv, sl = np.array(vec[law]["rv"]), np.array(vec[law]["slope_optnir"])
        b.plot(rv[rv >= 2.9], sl[rv >= 2.9], color=col, lw=1.7)
        b.text(5.68, float(np.interp(5.6, rv, sl)) + (0.05 if law == "F99" else 0.0), law, fontsize=7, color=INK, va="center")
    f = s["rv_conclusion"]["photometric_members"]["f213/zone_good"]
    null = s["control_field_null_test"]["f213"]["published_selection_on_control_field"]["paper_clipped_rma"]
    b.axhspan(f["lo68"], f["hi68"], color=T_BLUE, lw=0, zorder=0)
    b.axhline(f["debiased"], color=INK, lw=0.9)
    b.text(3.02, f["lo68"] + 0.02, "members, 68%", fontsize=6.6, va="bottom", color=INK)
    b.axhline(null, color=GREY, lw=0.8, ls=(0, (4, 3)))
    b.text(6.0, null + 0.012, "v0.1.0 method, field\nwithout reddening", fontsize=6.0, va="bottom", ha="right", color=INK, linespacing=0.95)
    b.set_xlim(2.95, 6.05)
    b.set_ylim(0.9, 1.95)
    b.set_xlabel(r"$R_V$")
    b.set_ylabel("E(F062$-$F106) / E(F106$-$F213)")
    b.set_title("(b) Reddening slope")

    # (c) single stars against the published map
    m = pd.read_parquet(rl.MASTER_PATH)
    t = m[m["av_map_tracer"].astype(bool)]
    q = np.load(rl.DERIVED_DIR / "orion_m42_nicer_av_map.npz")
    ix, iy = np.interp(t["ra"], q["ra_grid"], np.arange(len(q["ra_grid"]))), np.interp(t["dec"], q["dec_grid"], np.arange(len(q["dec_grid"])))
    d = t["av_nicer"].to_numpy() - map_coordinates(np.nan_to_num(q["av_2d"], nan=np.nanmedian(q["av_2d"])), [iy, ix], order=1, mode="nearest")
    n, e = np.histogram(d, bins=np.arange(-12, 24.1, 1.5))
    c.bar(0.5 * (e[:-1] + e[1:]), n, width=1.32, color=[BLUE if x < 1.5 else AMBER for x in e[:-1] + 0.01], lw=0)
    frac = table("phase13_nicer_validation.json")["validation"]["single_stars_versus_map"]["published"]["fraction_above_map_plus_1p5"]
    c.text(8.0, n.max() * 0.78, f"{100 * frac:.0f}% of stars lie\nmore than 1.5 mag\nabove the map", fontsize=6.8, color=INK)
    c.set_xlabel(r"star minus map, $A_V$ (mag)")
    c.set_ylabel("stars")
    c.set_title("(c) Not an upper bound")
    fig.savefig(FIG_DIR / "fig17_reddening_and_extinction_map.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def fig_contamination() -> None:
    s = table("phase9_contamination_summary.json")
    f = pd.read_parquet(REANALYSIS_DIR / "control" / "forward_tier_b_passes.parquet")
    m = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    v = table("phase11_candidate_validity.csv")
    o = m.loc[v.loc[(v["status_tier_b_filters"] == "good") & v["is_pmo_dropout_cand"].astype(bool), "source_id"]]
    rel = s["adopted"]["sigma"] / s["adopted"]["expected"]
    fig = plt.figure(figsize=(7.4, 2.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.12, 0.95, 0.95, 0.12, 0.95], wspace=0.4)
    a, b, c, d = (fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 4))
    ex = s["point_source_excess_by_magnitude"]
    lo, hi = np.array([e["mag"] for e in ex]).T
    wd = hi - lo
    for e, l, h, q in zip(ex, lo, hi, wd):
        a.fill_between([l, h], [(e["background"] - e["background_sigma"]) / q] * 2, [(e["background"] + e["background_sigma"]) / q] * 2, color=T_AMBER, lw=0)
        a.plot([l, h], [e["background"] / q] * 2, color=AMBER, lw=1.6, solid_capstyle="butt")
    n = np.array([e["observed"] for e in ex])
    a.errorbar(0.5 * (lo + hi), n / wd, np.sqrt(np.maximum(n, 1)) / wd, fmt="o", color=BLUE, ms=3.8, lw=1.1)
    a.set_xlabel("F213 (AB)")
    a.set_ylabel("sources per magnitude")
    a.set_title("(a) All point sources")
    a.set_ylim(0, 60)
    a.text(19.9, 8.6, "background", fontsize=6.4, color=INK, va="top")
    a.annotate("cluster", xy=(18.75, 44), xytext=(19.6, 53), fontsize=6.6, color=INK, arrowprops={"arrowstyle": "-", "lw": 0.6, "color": GREY})

    def steps(ax, obs, pred, pw, edges, label):
        wid = np.diff(edges)
        p, _ = np.histogram(pred, bins=edges, weights=pw)
        k, _ = np.histogram(obs, bins=edges)
        ax.stairs(p * (1 + rel), edges, baseline=p * (1 - rel), fill=True, color=T_AMBER, lw=0)
        ax.stairs(p, edges, color=AMBER, lw=1.6)
        ax.errorbar(0.5 * (edges[:-1] + edges[1:]), k, np.sqrt(np.maximum(k, 1)), fmt="o", color=BLUE, ms=3.8, lw=1.1)
        ax.set_xlabel(label)
        ax.set_ylim(0, None)
        return wid

    steps(b, o["mag_F213"], f["rec_mag_F213"], f["adopted"], np.arange(20.0, 24.01, 0.5), "F213 (AB)")
    b.set_ylabel("F062-dropouts")
    b.set_title("(b) Dropouts")
    steps(c, o["mag_F158"] - o["mag_F213"], f["rec_mag_F158"] - f["rec_mag_F213"], f["adopted"], np.arange(-0.3, 2.11, 0.3), "F158$-$F213 (AB)")
    c.set_title("(c) Dropout colors")
    # (d) by skycell: the mapped column taken at face value, and the column inferred from colours
    cells = [(t, s["skycells"][t]) for t in ("083m06x39y56", "083m06x39y57", "083m06x40y56")]
    for i, (t, r) in enumerate(cells[::-1]):
        face = np.mean([r["expected_for_mapped_column"][k] for k in ("L14", "S11")])
        d.errorbar(r["observed"], i + 0.2, xerr=np.sqrt(r["observed"]), fmt="o", color=BLUE, ms=3.8, lw=1.1)
        d.errorbar(r["expected"], i, xerr=rel * r["expected"], fmt="o", color=AMBER, ms=3.8, lw=1.1)
        d.plot(face, i - 0.2, marker="o", ls="", mfc="white", color=AMBER, ms=3.8)
    d.set_yticks(range(3), [t[-6:] for t, _ in cells[::-1]], fontsize=6.6)
    d.tick_params(axis="y", length=0)
    d.set_xlim(0, 30)
    d.set_ylim(-0.6, 2.6)
    d.set_xlabel("F062-dropouts")
    d.set_title("(d) By skycell")
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ms=4, lw=1.1, label="observed"), Line2D([], [], marker="o", color=AMBER, ms=4, lw=1.6, label="background model (band, bar: 1 sigma)"),
                        Line2D([], [], marker="o", ls="", mfc="white", color=AMBER, ms=4, label="background model, mapped column")],
               loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False)
    fig.savefig(FIG_DIR / "fig18_background_model.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def fig_water() -> None:
    d = pd.read_parquet(REANALYSIS_DIR / "external_catalogs" / "nircam_forced_photometry.parquet")
    s = table("phase17_independent_tests.json")
    t = table("phase17_tier_b_external_photometry.csv")
    slope = rl.phase("17_independent_catalog_tests").reddening_slope()
    d["W"] = (d["F140M"] - d["F162M"]) - slope * (d["F162M"] - d["F182M"])
    good = (d["snr_F140M"] > 5) & (d["snr_F162M"] > 5) & (d["snr_F182M"] > 5)
    d["sptn"] = d["spt"].map(rl.phase("17_independent_catalog_tests").spt_number)
    fld, late = d[good & (d["kind"] == "field") & (d["luhman24_list"] == "")], d[good & (d["kind"] == "T1_known") & (d["sptn"] >= 6.5)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.22})
    m = t[t["water_nircam"].isin(["water", "no_water"])]
    cut = s["nircam"]["cut"]
    a.axhspan(cut, 1.6, color="#fdf0f6", lw=0, zorder=0)
    a.scatter(fld["F162M"], fld["W"], s=9, color=LIGHT, lw=0)
    a.scatter(late["F162M"], late["W"], s=15, marker="D", color=MAGENTA, edgecolors="white", linewidths=0.3)
    a.errorbar(m["jwst_F162M"], m["W_nircam"], m["W_nircam_err"], fmt="none", ecolor=BLUE, elinewidth=0.5, alpha=0.5, zorder=3)
    for ver, fc in ((True, BLUE), (False, "white")):
        g = m[m["verified"] == ver]
        a.scatter(g["jwst_F162M"], g["W_nircam"], s=19, facecolors=fc, edgecolors=BLUE, linewidths=0.9, zorder=4)
    lst = m[m["luhman24_list"].fillna("") != ""]
    a.scatter(lst["jwst_F162M"], lst["W_nircam"], s=62, facecolors="none", edgecolors=INK, linewidths=0.7, zorder=5)
    a.set_ylim(-1.25, 1.55)
    a.set_xlim(15.4, 23.6)
    a.set_xlabel("F162M (Vega)")
    a.set_ylabel("water index (mag)")
    a.set_title("(a) JWST/NIRCam, 1.40 / 1.62 / 1.85 micron")
    a.text(23.5, 1.45, "water absorption", ha="right", va="top", fontsize=6.8, color=INK)

    L = [ln.rstrip("\n").split("\t") for ln in open(REANALYSIS_DIR / "external_catalogs" / "robberto2020_wfc3_table2.tsv", encoding="utf-8", errors="replace") if ln.strip() and not ln.startswith("#")]
    h = pd.DataFrame([r for r in L[3:] if len(r) == len(L[0])], columns=L[0]).apply(pd.to_numeric, errors="coerce")
    h = h[(h["e_color"] < 0.15) & h["mag130"].between(12, 22.5)]
    q = s["hst_wfc3"]
    b.axhspan(-1.2, q["cut"], color="#fdf0f6", lw=0, zorder=0)
    b.scatter(h["mag130"], h["color"], s=3, color=LIGHT, lw=0)
    g = t[t["water_hst"] != "no_measurement"]
    b.errorbar(g["hst_F130N"], g["hst_F130N_F139M"], g["hst_F130N_F139M_err"], fmt="none", ecolor=BLUE, elinewidth=0.5, alpha=0.5)
    for ver, fc in ((True, BLUE), (False, "white")):
        k = g[g["verified"] == ver]
        b.scatter(k["hst_F130N"], k["hst_F130N_F139M"], s=19, facecolors=fc, edgecolors=BLUE, linewidths=0.9, zorder=4)
    ta = table("phase17_tier_a_audit.csv").dropna(subset=["hst_F130N_F139M"])
    b.scatter(ta["hst_F130N"], ta["hst_F130N_F139M"], marker="^", s=24, facecolors="white", edgecolors=AMBER, linewidths=1.1, zorder=4)
    b.set_ylim(0.95, -1.2)
    b.set_xlim(12, 22.6)
    b.set_xlabel("F130N (Vega)")
    b.set_ylabel("F130N$-$F139M (mag)")
    b.set_title("(b) HST/WFC3, 1.30 / 1.39 micron")
    b.text(12.15, -1.1, "water absorption", ha="left", va="top", fontsize=6.8, color=INK)
    mk = lambda **k: Line2D([], [], ls="", **k)  # noqa: E731
    fig.legend(handles=[mk(marker="o", color=BLUE, ms=4.4, label="F062-dropout, Roman photometry verified"), mk(marker="o", mfc="white", color=BLUE, ms=4.4, label="F062-dropout, not verified"),
                        mk(marker="D", color=MAGENTA, ms=4, label="known types M6.5 and later"), mk(marker="o", mfc="none", color=INK, ms=7.5, mew=0.7, label="listed as substellar by Luhman (2024)"),
                        mk(marker="^", mfc="white", color=AMBER, ms=5, label="Tier A source"), mk(marker="o", color=LIGHT, ms=3.5, label="other sources in the field")],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, columnspacing=1.6, handletextpad=0.5)
    fig.savefig(FIG_DIR / "fig19_water_band_tests.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def fig_classification() -> None:
    p12 = rl.phase("12_classification_refit")
    s = table("phase12_refit_summary.json")
    r = table("phase12_refit_142.csv")
    r = r[r["photometry_verified"].astype(bool)]
    zp = p12.zero_points()["colour_shifts"]["control_field"]
    c1, c2 = r["mag_F106"] - r["mag_F158"] - zp[0], r["mag_F158"] - r["mag_F213"] - zp[1]
    f = pd.read_parquet(REANALYSIS_DIR / "control" / "forward_tier_b_passes.parquet")
    f = f[f["rec_snr_F106"] >= 3]
    fw = f["adopted"]
    fig = plt.figure(figsize=(7.4, 2.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 0.3, 0.95, 0.95], wspace=0.36)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in (0, 2, 3))
    H, xe, ye = np.histogram2d(f["rec_mag_F158"] - f["rec_mag_F213"] - zp[1], f["rec_mag_F106"] - f["rec_mag_F158"] - zp[0], bins=[np.arange(-0.6, 2.01, 0.1), np.arange(0, 4.01, 0.15)], weights=fw)
    from scipy.ndimage import gaussian_filter

    H = gaussian_filter(H, 0.9).T
    lev = np.sort(H.ravel())[::-1]
    cum = np.cumsum(lev) / lev.sum()
    levels = [lev[np.searchsorted(cum, q)] for q in (0.95, 0.68, 0.38)] + [H.max() * 1.01]
    a.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), H, levels=levels, colors=["#fef3df", "#fbdcab", "#f5bf72"])
    ls1, ls2, _ = p12.stellar_locus()
    a.plot(ls2, ls1, color=INK, lw=1.6)
    sp = np.linspace(7, 16, 40)
    a.plot(eval_honaker26_color("F158-F213", sp, "young"), eval_honaker26_color("F106-F158", sp, "young"), color=MAGENTA, lw=1.8)
    k1, k2, _ = (float(v) for v in p12.real_ratios(4000.0, np.array(5.0)))
    for x0, y0 in ((float(ls2[0]), float(ls1[0])), (float(ls2[-1]), float(ls1[-1]))):
        a.plot([x0, x0 + 12 * k2], [y0, y0 + 12 * k1], color=GREY, lw=0.8, ls=(0, (4, 3)))
    a.annotate("", xy=(1.62, 0.25 + 5 * k1), xytext=(1.62 - 5 * k2, 0.25), arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": INK, "shrinkA": 0, "shrinkB": 0})
    a.text(1.37, 0.32, r"$A_V$ = 5", fontsize=6.6, color=INK)
    h = r["mag_F106"].notna()
    a.scatter(c2[h], c1[h], s=16, color=BLUE, edgecolors="white", linewidths=0.4, zorder=4)
    a.text(-0.52, 0.42, "stars", fontsize=6.8, color=INK, va="bottom")
    a.text(0.63, 1.10, "young M7-L6", fontsize=6.8, color=INK)
    a.set_xlim(-0.55, 1.8)
    a.set_ylim(-0.05, 3.6)
    a.set_xlabel("F158$-$F213 (AB)")
    a.set_ylabel("F106$-$F158 (AB)")
    a.set_title("(a) Verified dropouts and model")
    lab = {"Young_L0_L6_PMO": "young L0-L6", "Young_M7_M9_BD": "young M7-M9", "F106_Dropout_Red_PMO": "F106 dropout", "T_PMO_or_CompactGal": "T or compact gal.", "Embedded_YSO_or_RedBG": "embedded or red"}
    bg, ob = s["background_model"]["published_class_fractions"], s["background_model"]["observed_class_fractions_validated"]
    n = s["interpretation_verified"]
    n = sum(n.values())
    for i, k in enumerate(list(lab)[::-1]):
        b.barh(i + 0.18, 100 * bg[k], height=0.32, color=AMBER, lw=0)
        b.barh(i - 0.18, 100 * ob[k], height=0.32, color=BLUE, lw=0)
        b.errorbar(100 * ob[k], i - 0.18, xerr=100 * np.sqrt(max(ob[k] * (1 - ob[k]), 0.02) / n), fmt="none", ecolor=INK, elinewidth=0.8)
    b.set_yticks(range(5), list(lab.values())[::-1], fontsize=6.6)
    b.tick_params(axis="y", length=0)
    b.set_xlabel("share of sources (%)")
    b.set_title("(b) Share of each class")
    b.legend(handles=[Patch(color=AMBER, label="background model"), Patch(color=BLUE, label="observed, verified")], loc="lower right", frameon=False, bbox_to_anchor=(1.04, -0.02))
    v = table("phase6_honaker26_inflight_validation.csv")
    m = pd.read_parquet(rl.MASTER_PATH)
    vv = p12.published_classifier(p12.photometry_frame(v[["source_id"]].merge(m, on="source_id", how="left")))
    c.plot([6, 17], [6, 17], color=GREY, lw=0.8, ls=(0, (4, 3)))
    c.errorbar(v["spt_num"], vv["spt"], yerr=[vv["spt"] - vv["spt_lo68"], vv["spt_hi68"] - vv["spt"]], fmt="D", color=MAGENTA, ms=3.2, lw=0.7, mec="white", mew=0.3)
    tk = [7, 10, 13, 16]
    c.set_xticks(tk, ["M7", "L0", "L3", "L6"])
    c.set_yticks(tk, ["M7", "L0", "L3", "L6"])
    c.set_xlim(5.8, 13.2)
    c.set_ylim(5.8, 17.0)
    c.set_xlabel("spectroscopic type")
    c.set_ylabel("photometric type")
    c.set_title("(c) Known brown dwarfs")
    fig.savefig(FIG_DIR / "fig20_classification_test.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def fig_pairs() -> None:
    t = table("phase15_pair_recovery.csv")
    fig, a = plt.subplots(figsize=(3.45, 2.35))
    for (lo, hi), col, mk in zip(((0, 1), (1, 2), (2, 3)), ("#93b4f5", "#3b6fe0", "#16357f"), ("o", "s", "^")):
        g = t[(t["dm_lo"] == lo) & (t["dm_hi"] == hi)]
        x = np.sqrt(g["sep_lo"] * g["sep_hi"])
        y = g["both_selected"] / g["primary_selected"]
        a.plot(x, y, color=col, marker=mk, ms=4.2, lw=1.6)
        a.text(2.25, float(y.iloc[-1]), f"{lo}-{hi} mag", fontsize=6.8, va="center", color=INK)
    a.set_xscale("log")
    a.set_xlim(0.21, 3.7)
    a.set_ylim(0, 0.8)
    a.set_xticks([0.25, 0.5, 1.0, 2.0], ["0.25", "0.5", "1", "2"])
    a.minorticks_off()
    a.set_xlabel("separation (arcsec)")
    a.set_ylabel("fraction of companions recovered")
    a.set_title("Recovery by brightness difference")
    fig.savefig(FIG_DIR / "fig21_pair_recovery.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    style()
    for f in (fig_integrity, fig_cutouts, fig_zero_points, fig_extinction, fig_contamination, fig_water, fig_classification, fig_pairs):
        style()
        f()
        print("  ", f.__name__, flush=True)


if __name__ == "__main__":
    main()
