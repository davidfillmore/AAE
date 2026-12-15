#!/usr/bin/env python3
"""Phase 10: figures of the tests with a control field and with JWST (scripts 06 to 09).

Run directly for PNG previews, or through ../render_study_svgs.py for the vector versions:

    python ../render_study_svgs.py carina 10_test_figures.py

Colours: blue = young stars that remain, amber = ordinary stars, dust, and the control field, grey = context.
"""
import json
import sys
from pathlib import Path

import asdf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

import tests_lib as tl
from config import DERIVED_DIR, FIG_DIR, LANDMARKS, REANALYSIS_DIR, TABLE_DIR, get_l3_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import svg_style  # noqa: E402

BLUE, AMBER, GREY, LIGHT, INK, T_AMBER, T_GREY = "#1d4ed8", "#d97706", "#64748b", "#cbd5e1", "#1f2937", "#fde7c7", "#e2e8f0"
p9 = tl.phase("09_revised_candidates")


def style() -> None:
    svg_style.apply_tutorial_rcparams(fonttype="none")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.8, "axes.labelsize": 8.2, "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "legend.fontsize": 7.2, "axes.linewidth": 0.8, "legend.handlelength": 1.6,
                         "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left"})


def fig_dust(core: pd.DataFrame, p7: dict) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.2, 3.7), gridspec_kw={"width_ratios": [1.3, 0.85, 1.2], "wspace": 0.3})
    y1 = core[core["published"] & core["class1"] & core["four"] & (core["d_front_pc"] >= 0)]
    verdicts = ((y1[~y1["verdict"].isin(["excess", "none"])], "white", GREY, 12, 6), (y1[y1["verdict"] == "none"], AMBER, "white", 20, 7), (y1[y1["verdict"] == "excess"], BLUE, "white", 20, 8))

    def cloud(ax, x, y, bx, by):
        h, xe, ye = np.histogram2d(x, y, bins=[bx, by])
        ax.contourf(0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1]), np.log10(gaussian_filter(h, 0.8).T + 0.1), levels=[0.0, 0.6, 1.2, 1.8, 2.4, 4], colors=["#f1f5f9", "#e2e8f0", "#cbd5e1", "#94a3b8", "#64748b"])

    o = core[core["four"] & core["l3c_F213"].between(17, 23.5) & ~core["published"]]
    cloud(a, o["red"], o["ex_jhk"], np.arange(-0.3, 4.01, 0.1), np.arange(-0.6, 1.61, 0.04))
    t = p7["trend_core"]
    g = np.array([p7["predicted"][n]["ex_jhk"] for n in ("G23 K0III", "G23 M0III", "F99 K0III", "F99 M0III")])
    a.fill_between(p7["at_F158_F213"], g.min(axis=0), g.max(axis=0), color=T_AMBER, lw=0, zorder=2)
    a.plot(t["F158_F213"], t["ex_jhk"], color=AMBER, lw=2, zorder=5)
    a.axhline(0.28, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=4)
    for q, fc, ec, size, zo in verdicts:
        a.scatter(q["red"], q["ex_jhk"], s=size, color=fc, edgecolors=ec, linewidths=0.7 if fc == "white" else 0.4, zorder=zo)
    a.set(xlim=(-0.3, 3.5), ylim=(-0.5, 1.45), xlabel="F158−F213 (mag): more dust to the right", ylabel="published excess index (mag)", title="(a) Dust raises the index of ordinary stars")
    a.text(3.46, 0.30, "published limit", ha="right", va="bottom", fontsize=7, color=INK)
    a.legend(handles=[Patch(fc="#94a3b8", label="ordinary stars"), Line2D([], [], color=AMBER, lw=2, label="their median"), Patch(fc=T_AMBER, label="predicted from dust laws")], loc="upper left", frameon=False)

    d = pd.DataFrame(p7["control_field_behind_dust"])
    b.fill_between(d["added_A_V"], d["class1_per_1000_F99"], d["class1_per_1000_G23"], color=T_AMBER, lw=0)
    for law, name, dy in (("G23", "law G23", 1.45), ("F99", "law F99", 0.42)):
        b.plot(d["added_A_V"], d[f"class1_per_1000_{law}"], color=AMBER, lw=1.6, marker="o", ms=4, mec="white", mew=0.6)
        b.text(21, d.set_index("added_A_V")[f"class1_per_1000_{law}"][20] * dy, name, ha="right" if dy > 1 else "left", va="center", fontsize=7.2, color=INK)
    b.set_yscale("log")
    b.set(xlabel="dust placed in front, $A_V$ (mag)", ylabel="“Class I” per 1000 sources", title="(b) Control field behind dust", ylim=(0.05, 400))
    b.text(0.97, 0.06, "no young cluster\nin this field", transform=b.transAxes, ha="right", va="bottom", fontsize=7.2, color=GREY)

    core["blue"], core["k4"] = core["l3c_F129"] - core["l3c_F158"], core["F200W"] - core["F444W"]
    o = core[(core["dust_from"] == "F129-F158") & ~core["published"]]
    cloud(c, o["blue"], o["k4"], np.arange(-0.3, 3.31, 0.1), np.arange(-0.2, 4.61, 0.12))
    r = core[(core["dust_from"] == "F129-F158") & (core["blue"] > 0.2)].sort_values("blue")
    c.plot(r["blue"], r["k4"] - r["e44"], color=AMBER, lw=2, zorder=5)
    for q, fc, ec, size, zo in verdicts:
        q = core.loc[q.index]
        q = q[q["dust_from"] == "F129-F158"]
        c.scatter(q["blue"], q["k4"], s=size, color=fc, edgecolors=ec, linewidths=0.7 if fc == "white" else 0.4, zorder=zo)
    c.set(xlim=(-0.2, 3.3), ylim=(-0.2, 4.6), xlabel="F129−F158 (mag): more dust to the right", ylabel="F200W−F444W (mag, JWST)", title="(c) JWST shows which ones have warm dust")
    c.legend(handles=[Line2D([], [], color=AMBER, lw=2, label="ordinary stars behind dust"), Line2D([], [], marker="o", ls="", color=BLUE, ms=4.6, label="“Class I” behind the edge: excess"), Line2D([], [], marker="o", ls="", color=AMBER, ms=4.6, label="… no excess"),
                      Line2D([], [], marker="o", ls="", mfc="white", color=GREY, ms=4, label="… unclear, or no JWST data")], loc="upper left", frameon=False)
    fig.savefig(FIG_DIR / "fig08_carina_dust_effect.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_candidates(core: pd.DataFrame, r8: dict, r9: dict) -> None:
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0, 1.05], "wspace": 0.3})
    n = np.load(DERIVED_DIR / "carina_ngc3324_nicer_av_map.npz")
    ra0, de0 = LANDMARKS["HD 92206 A/B (NGC 3324 Core)"]
    off = lambda ra, de: ((np.asarray(ra, float) - ra0) * tl.COSD * 60.0, (np.asarray(de, float) - de0) * 60.0)
    X, Y = np.meshgrid(*[np.asarray(v, float) for v in (n["ra_grid"], n["dec_grid"])])
    X, Y = off(X, Y)
    av = gaussian_filter(np.nan_to_num(n["av_map"], nan=5.0), 1.5)
    a.contourf(X, Y, av, levels=[6.5, 10, 15, 60], colors=["#f1f5f9", "#e2e8f0", "#cbd5e1"])
    a.contour(X, Y, av, levels=[6.5], colors=[GREY], linewidths=0.7)
    j = pd.read_parquet(REANALYSIS_DIR / "jwst_positions.parquet")
    p = np.column_stack([j["x"] / 60 - ra0 * tl.COSD * 60, j["y"] / 60 - de0 * 60])
    v = p[ConvexHull(p).vertices]
    a.add_patch(Polygon(v, closed=True, fill=False, ec=INK, lw=0.8, ls=(0, (4, 3)), zorder=3))
    q, red = core[core["published"]], p[j["reddest"].to_numpy()]
    yes, cand = q[q["result"] == "infrared excess confirmed with JWST"], q[q["result"] == "candidate, not measured by JWST"]
    a.scatter(*red.T, s=17, marker="^", color=INK, edgecolors="white", linewidths=0.4, zorder=4)
    a.scatter(*off(cand["ra"], cand["dec"]), s=17, facecolors="white", edgecolors=BLUE, linewidths=1.0, zorder=5)
    a.scatter(*off(yes["ra"], yes["dec"]), s=19, color=BLUE, edgecolors="white", linewidths=0.4, zorder=6)
    a.plot(0, 0, marker="*", color=AMBER, ms=13, mec="white", mew=0.7, zorder=7)
    a.text(-5.25, 4.4, "JWST field", fontsize=7.2, color=INK, ha="left")
    x0, x1 = (f(off(core["ra"], core["dec"])[0]) for f in (np.min, np.max))
    y0, y1 = (f(off(core["ra"], core["dec"])[1]) for f in (np.min, np.max))
    a.set(xlabel="offset east (arcmin)", ylabel="offset north (arcmin)", title="(a) Where the young stars are", xlim=(x1 + 0.1, x0 - 0.1), ylim=(y0 - 0.1, y1 + 0.1))
    a.set_aspect("equal")
    a.set_anchor("N")
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=4.6, label=f"excess confirmed with JWST ({len(yes)})"), Line2D([], [], marker="o", ls="", mfc="white", color=BLUE, ms=4.4, label=f"candidates without JWST data ({len(cand)})"),
                      Line2D([], [], marker="^", ls="", color=INK, ms=4.6, label=f"reddest JWST sources ({len(red)})"), Line2D([], [], marker="*", ls="", color=AMBER, mec="white", ms=9, label="massive star HD 92206"), Patch(fc="#e2e8f0", label="cloud ($A_V$ > 6.5)")], loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, ncol=1)

    z = r8["census"]
    x = np.arange(len(z))
    old = [q["published_class1_in_the_same_area"] / q["area_pc2"] for q in z]
    b.bar(x - 0.2, old, width=0.37, color=LIGHT)
    b.bar(x + 0.2, [q["per_pc2"] for q in z], width=0.37, color=BLUE, yerr=[q["per_pc2_error"] for q in z], error_kw={"ecolor": INK, "elinewidth": 0.9})
    b.plot([2.5, 2.5], [0, 11.2], color=INK, lw=0.8, ls=(0, (4, 3)))
    b.text(2.42, 10.4, "in front", ha="right", fontsize=7.4, color=INK)
    b.text(2.58, 10.4, "behind the edge", ha="left", fontsize=7.4, color=INK)
    b.set_xticks(x, ["> 0.9", "0.9–\n0.45", "0.45–\n0", "0–\n0.45", "0.45–\n0.9", "> 0.9"])
    b.set(xlabel="distance from the edge of the cloud (pc)", ylabel="sources per pc²", title="(b) No surge behind the edge", ylim=(0, 14.2))
    b.legend(handles=[Patch(fc=LIGHT, label="first version: “Class I”"), Patch(fc=BLUE, label="JWST: excess above 1 mag")], loc="upper left", frameon=False)

    g = ["F213 < 20", "F213 20-21", "F213 21-22.5", "F213 22.5-23.5", "F213 > 23.5"]
    x = np.arange(len(g))
    for dx, f, col in ((-0.2, "core", BLUE), (0.2, "control", AMBER)):
        v = [r9["counts"][i][f]["star_like"] for i in g]
        c.bar(x + dx, v, width=0.37, color=col)
        for i, w in enumerate(v):
            c.text(i + dx, w + 0.7, str(w), ha="center", fontsize=7, color=INK)
    c.axvspan(2.5, 4.5, color="#f1f5f9", zorder=0, lw=0)
    c.text(3.5, 47.5, "not used", ha="center", fontsize=7.2, color=GREY)
    c.set_xticks(x, ["< 20", "20–21", "21–22.5", "22.5–\n23.5", "> 23.5"])
    c.set(xlabel="F213 (AB mag)", ylabel="sources passing all Roman checks", title="(c) Carina against the control field", ylim=(0, 51), xlim=(-0.5, 4.5))
    c.legend(handles=[Patch(fc=BLUE, label="Carina field"), Patch(fc=AMBER, label="control field")], loc="upper left", frameon=False)
    fig.savefig(FIG_DIR / "fig09_carina_revised_candidates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_extended(core: pd.DataFrame) -> None:
    show, bands, half, cache = [(41977, "CAR-VLM-01"), (45959, "CAR-VLM-02"), (2873, "CAR-CI-12")], ["F106", "F129", "F158", "F184", "F213"], 14, {}
    fig, ax = plt.subplots(6, 5, figsize=(6.2, 7.9), gridspec_kw={"wspace": 0.05, "hspace": 0.1})
    for r, (i, name) in enumerate(show):
        o = core.loc[i]
        near = core[(core["tile"] == o["tile"]) & (core["l3c_F213"] - o["l3c_F213"]).abs().lt(0.12) & core["above_jhk"].abs().lt(0.1) & ~core["extended"] & ~core["published"]]
        s = near.loc[np.hypot((near["ra"] - o["ra"]) * tl.COSD, near["dec"] - o["dec"]).idxmin()]
        for k, (src, lab) in enumerate(((o, f"{name}\nF213 = {o['l3c_F213']:.1f}"), (s, f"star with\nF213 = {s['l3c_F213']:.1f}"))):
            for j, f in enumerate(bands):
                if (src["tile"], f) not in cache:
                    with asdf.open(get_l3_path(src["tile"], f), lazy_load=True, memmap=True) as af:
                        cache[src["tile"], f] = (np.array(af["roman"]["data"], np.float32), af["roman"]["meta"]["wcs"])
                img, w = cache[src["tile"], f]
                x, y = (int(round(float(v))) for v in w.world_to_pixel_values(src["ra"], src["dec"]))
                d = img[y - half:y + half + 1, x - half:x + half + 1]
                b = np.nanmedian(d)
                q = ax[2 * r + k, j]
                q.imshow((d - b) / (np.nanmax(d[half - 3:half + 4, half - 3:half + 4]) - b), origin="lower", cmap="magma", vmin=-0.05, vmax=1.0)
                q.set_xticks([])
                q.set_yticks([])
                if j == 0:
                    q.set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center", labelpad=6)
                if r == 0 and k == 0:
                    q.set_title(f, fontsize=8, loc="center")
    fig.savefig(FIG_DIR / "fig10_carina_extended_candidates_cutout_gallery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    style()
    master = pd.read_parquet(tl.MASTER_PATH).set_index("source_id")
    core = p9.load("core").join(master[["d_front_pc", "r_hd92206_pc"]]).join(pd.read_parquet(REANALYSIS_DIR / "jwst_excess.parquet"))
    core["roman_check"] = p9.roman_check(core)
    core["result"] = p9.result(core)
    r7, r8, r9 = (json.loads((TABLE_DIR / n).read_text()) for n in ("phase7_dust_effect.json", "phase8_jwst_comparison.json", "phase9_revised_candidates.json"))
    fig_dust(core, r7)
    fig_candidates(core, r8, r9)
    fig_extended(core)
