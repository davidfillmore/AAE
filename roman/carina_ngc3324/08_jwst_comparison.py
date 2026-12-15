#!/usr/bin/env python3
"""Phase 8: an independent test of the published young stars with JWST.

Crompvoets et al. (2024, AJ 168, 63; VizieR J/AJ/168/63) published NIRCam magnitudes of 19,497 point sources at the Cosmic
Cliffs.  Warm dust around a young star adds far more light at 4.4 micron than at 2.1 micron, and dust along the line of sight
reddens less there.  Only the magnitudes are used here, not the classification of that paper.

  match      pixel positions of the JWST table are fitted to the Roman positions of bright stars with a cubic polynomial, because
             the listed coordinates are rounded to 0.36 arcsec.  Counterparts lie within 0.12 arcsec.
  excess     F200W - F444W minus the colour of ordinary stars behind the same dust.  Dust is measured with Roman's F129 - F158, or
             with F158 - F184 where F129 is missing or contains light of the nebula.  Warm dust hardly changes either colour.
  verdict    "excess": at least 0.5 mag and 3 sigma;  "none": below 0.3 mag;  "unclear": anything else.
  census     sources with excess by distance from the edge of the cloud.  This does not use Roman's F213 excess, includes
             sources that were never published, and compares equal brightness after correction for dust.
  JWST alone sources much redder in F200W - F444W than their neighbours, which lie behind the same dust.  They show how many
             sources with excess Roman does not measure, and where the reddest ones are.

Products: Derived/literature/crompvoets24_jwst.parquet, Derived/reanalysis/jwst_excess.parquet,
outputs/tables/phase8_jwst_comparison.json.
"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from scipy.stats import beta

import tests_lib as tl
from config import DERIVED_DIR, REANALYSIS_DIR, TABLE_DIR

TABLE = DERIVED_DIR / "literature" / "crompvoets24_jwst.parquet"
ZONES = ((-2.7, -0.9), (-0.9, -0.45), (-0.45, 0.0), (0.0, 0.45), (0.45, 0.9), (0.9, 2.7))        # distance from the edge (pc), negative: in front
BRIGHT = 19.5                                  # census limit in F213 after correction for dust; complete up to about 25 mag of extinction
PC_PER_ARCSEC = 2350.0 / 206265.0
LAW = {"F129": 0.255, "F158": 0.181, "F184": 0.139, "F200W": 0.123, "F213": 0.110, "F444W": 0.033}        # A_lambda / A_V, Gordon et al. (2023), R_V = 3.1


def jwst_table() -> pd.DataFrame:
    if not TABLE.exists():
        p0 = tl.phase("00_fetch_gaia_and_calib")
        t = p0.parse_vizier_tsv_tables(p0.curl_fetch(p0.VIZIER_MIRROR, data={"-source": "J/AJ/168/63/table3", "-out.all": "1", "-out.max": "unlimited"}, timeout=300))[0]
        cols = ["Seq", "RAJ2000", "DEJ2000", "xpix", "ypix"] + [f"{e}{f}" for f in ("F200W", "F335M", "F444W") for e in ("", "e_")]
        t[cols].apply(pd.to_numeric, errors="coerce").to_parquet(TABLE, index=False)
    return pd.read_parquet(TABLE)


def to_roman_frame(j: pd.DataFrame, m: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Positions of the JWST sources in the matching plane of the Roman catalogue (arcsec)."""
    u, v = (j["xpix"].to_numpy() - 7000) / 7000, (j["ypix"].to_numpy() - 4000) / 4000
    design = lambda o: np.column_stack([u ** a * v ** b for a in range(o + 1) for b in range(o + 1 - a)])
    sky, good = tl.plane(j["RAJ2000"], j["DEJ2000"]), m["mag_F213"] < 20
    ref, bright, c = tl.plane(m.loc[good, "ra"], m.loc[good, "dec"]), j["F200W"].to_numpy() < 18.2, sky.mean(axis=0)
    tree, pos = cKDTree(ref), design(1) @ np.linalg.lstsq(design(1), sky - c, rcond=None)[0] + c
    for order, radius in ((1, 0.25), (2, 0.25), (3, 0.2), (3, 0.2)):
        d, i = tree.query(pos[bright])
        k, w = d < radius, np.where(bright)[0][d < radius]
        pos = design(order) @ np.linalg.lstsq(design(order)[w], ref[i[k]] - c, rcond=None)[0] + c
    d, i = tree.query(pos[bright])
    k = d < 0.2
    return pos, {"sources": len(j), "bright_stars": int(k.sum()), "scatter_mas": (1482.6 * np.median(np.abs(ref[i[k]] - pos[bright][k]), axis=0)).tolist()}


def ordinary(x: pd.Series, y: pd.Series, use: pd.Series, fit_from: float) -> tuple[pd.Series, pd.Series, float, float]:
    """Colour y of ordinary stars at colour x: running median with clipping, and a straight line beyond the last bin; scatter, slope, last bin."""
    X, Y, S = [], [], []
    step = 0.1 if x[use].quantile(0.99) > 1.0 else 0.05
    for a in np.arange(-0.2, 3.5, step):
        q = use & x.between(a - step, a + 2 * step)
        if q.sum() < 30:
            continue
        t = y[q]
        for _ in range(6):
            s = max(1.4826 * (t - t.median()).abs().median(), 0.03)
            t = t[(t - t.median()).abs() < 2.5 * s]
        X.append(x[q].median())
        Y.append(t.median())
        S.append(s)
    X, Y, S = map(np.array, (X, Y, S))
    slope = float(np.polyfit(X[X > fit_from], Y[X > fit_from], 1)[0])
    line = np.where(x <= X[-1], np.interp(x, X, Y), Y[-1] + slope * (x - X[-1]))
    return pd.Series(line, index=x.index), pd.Series(np.interp(x, X, S), index=x.index), slope, float(X[-1])


def excess(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Excess at 4.4 micron over ordinary stars behind the same dust, its error, and the extinction at F213 relative to the cavity.

    The error includes the scatter of ordinary stars and, beyond their reddest bin, the difference between the measured slope and
    that of the extinction law.
    """
    y, err = d["F200W"] - d["F444W"], lambda a, b: 1.0857 * np.hypot(1 / d[f"l3s_{a}"], 1 / d[f"l3s_{b}"])
    good = (d["e_F200W"] < 0.15) & (d["e_F444W"] < 0.15)
    out, info = {}, {}
    for a, b, ok, start in (("F129", "F158", d["four"] & d["f129_is_star"], 0.3), ("F158", "F184", d["three"], 0.15)):
        x = d[f"l3c_{a}"] - d[f"l3c_{b}"]
        line, scatter, slope, last = ordinary(x, y, good & ok & ~d["published"], start)
        beyond = (x - last).clip(lower=0) * abs((LAW["F200W"] - LAW["F444W"]) / (LAW[a] - LAW[b]) - slope)
        base = x[good & ok & (d["d_front_pc"] < 0) & d["l3c_F213"].between(18, 21)].median()
        out[a] = (y - line, np.sqrt(scatter ** 2 + beyond ** 2 + (slope * err(a, b)) ** 2 + d["e_F200W"] ** 2 + d["e_F444W"] ** 2), (x - base).clip(lower=0) * LAW["F213"] / (LAW[a] - LAW[b]), good & ok & np.isfinite(x))
        info[f"{a}-{b}"] = {"slope": slope, "measured_up_to": last, "scatter": float(scatter[good & ok].median())}
    first = out["F129"][3]
    r = pd.DataFrame({n: np.where(first, out["F129"][i], np.where(out["F158"][3], out["F158"][i], np.nan)) for i, n in enumerate(("e44", "s44", "a213"))}, index=d.index)
    r["dust_from"] = np.where(first, "F129-F158", np.where(out["F158"][3], "F158-F184", ""))
    r["verdict"] = np.where(r["e44"].isna(), "", np.where((r["e44"] >= 0.5) & (r["e44"] >= 3 * r["s44"]), "excess", np.where(r["e44"] < 0.3, "none", "unclear")))
    return r, info


def ratio(n1: int, a1: float, n2: int, a2: float) -> list[float]:
    """Ratio of two densities with its 95% range (binomial)."""
    f = lambda p: float(p / (1 - p) * a2 / a1)
    return [f(n1 / (n1 + n2)), f(beta.ppf(0.025, n1, n2 + 1)), f(beta.ppf(0.975, n1 + 1, n2))]


def main() -> None:
    m = pd.read_parquet(tl.MASTER_PATH).set_index("source_id")
    j, xy, edge = jwst_table(), tl.plane(m["ra"], m["dec"]), m["d_front_pc"].to_numpy()
    pos, match = to_roman_frame(j, m)
    roman, jwst = cKDTree(xy), cKDTree(pos)
    sep, i = roman.query(pos)
    j["source_id"], j["sep"], j["d_front_pc"] = np.where(sep < 0.12, m.index[i], -1), sep, edge[i]
    match["matched"] = int((j["source_id"] > 0).sum())
    print("match:", match)

    core = tl.assess(pd.read_parquet(REANALYSIS_DIR / "core_selected.parquet").set_index("source_id"), pd.read_parquet(REANALYSIS_DIR / "diagnostics_core.parquet")).join(m["d_front_pc"])
    core["published"] = core["yso"] & core["net"]
    hull = Delaunay(pos[ConvexHull(pos).vertices])
    inside = lambda p: (hull.find_simplex(p) >= 0) & (jwst.query(p)[0] < 6)
    core["in_jwst_field"] = inside(tl.plane(core["ra"], core["dec"]))
    d = core.join(j[j["source_id"] > 0].sort_values("sep").drop_duplicates("source_id").set_index("source_id")[["F200W", "e_F200W", "F335M", "e_F335M", "F444W", "e_F444W"]])
    r, info = excess(d)
    d = d.join(r)
    d[["in_jwst_field", "F200W", "F335M", "F444W", "e44", "s44", "a213", "dust_from", "verdict"]].to_parquet(REANALYSIS_DIR / "jwst_excess.parquet")
    print("colour of ordinary stars:", info)

    # published sources and ordinary stars
    has, count = d["verdict"] != "", lambda k: {"measured": int((k & has).sum()), **{v: int((k & (d["verdict"] == v)).sum()) for v in ("excess", "none", "unclear")}}
    behind, front, pub, c1 = d["d_front_pc"].between(0, 0.9), d["d_front_pc"] < 0, d["published"], d["class1"]
    red = d["four"] & d["f129_is_star"] & ((d["l3c_F129"] - d["l3c_F158"]) >= 1.5)
    out = {"match": match, "ordinary_stars": info, "verdicts": {
        "published": count(pub), "published_class1": count(pub & c1), "published_class2": count(pub & ~c1), "published_class1_0_to_0p9_pc_behind_the_edge": count(pub & c1 & behind),
        "published_class1_behind_0p9_pc": count(pub & c1 & (d["d_front_pc"] >= 0.9)), "published_in_front_of_the_edge": count(pub & front), "published_class1_in_front": count(pub & c1 & front),
        "published_0_to_0p9_pc_behind_the_edge": count(pub & behind), "F129_F158_above_1p5_published_0_to_0p9_pc": count(pub & red & behind), "F129_F158_above_1p5_not_published_0_to_0p9_pc": count(~pub & red & behind), "not_published": count(~pub)}}
    for n, v in out["verdicts"].items():
        print(f"  {n:48s} {v}")

    # census: area of every zone in the common field from random points, distance to the edge from the nearest source
    rng, lo, hi = np.random.default_rng(1), xy.min(axis=0), xy.max(axis=0)
    g = rng.uniform(lo, hi, (400000, 2))
    g = g[inside(g)]
    g_edge, pc2 = edge[roman.query(g)[1]], float(np.prod(hi - lo)) * PC_PER_ARCSEC ** 2 / 400000
    use, rows = has & (d["l3c_F213"] - d["a213"] < BRIGHT) & ~d["bad_core"], []
    sig = d["e44"].abs() >= 3 * d["s44"]
    for a, b in ZONES:
        z, area = use & d["d_front_pc"].between(a, b, inclusive="left"), float(pc2 * ((g_edge >= a) & (g_edge < b)).sum())
        strong, half = z & sig & (d["e44"] >= 1), z & sig & (d["e44"] >= 0.5)
        rows.append({"d_front_pc": [a, b], "area_pc2": area, "sources": int(z.sum()), "excess_above_1_mag": int(strong.sum()), "opposite_above_1_mag": int((z & sig & (d["e44"] <= -1)).sum()),
                     "per_pc2": float(strong.sum() / area), "per_pc2_error": float(np.sqrt(max(strong.sum(), 1)) / area), "excess_above_half_mag": int(half.sum()), "opposite_above_half_mag": int((z & sig & (d["e44"] <= -0.5)).sum()),
                     "published_class1_in_the_same_area": int((pub & c1 & d["in_jwst_field"] & d["d_front_pc"].between(a, b, inclusive="left")).sum())})
        print("  %+.2f to %+.2f pc: %.1f pc2, %4d sources | excess > 1 mag %2d (opposite %d) = %.1f +- %.1f per pc2 | > 0.5 mag %2d (%d) | published Class I here %d" % (
            a, b, area, z.sum(), strong.sum(), rows[-1]["opposite_above_1_mag"], rows[-1]["per_pc2"], rows[-1]["per_pc2_error"], half.sum(), rows[-1]["opposite_above_half_mag"], rows[-1]["published_class1_in_the_same_area"]))
    out["census"] = rows
    n = lambda a, b, key: sum(r[key] for r in rows if a <= r["d_front_pc"][0] and r["d_front_pc"][1] <= b)
    A, N = "area_pc2", "excess_above_1_mag"
    out["density_0_to_0p45_pc_behind_over_0p9_pc_in_front"] = ratio(n(0, 0.45, N), n(0, 0.45, A), n(-0.9, 0, N), n(-0.9, 0, A))
    out["density_0_to_0p45_pc_behind_over_farther_in"] = ratio(n(0, 0.45, N), n(0, 0.45, A), n(0.45, 2.7, N), n(0.45, 2.7, A))
    print("behind over in front, with the 95% range:", np.round(out["density_0_to_0p45_pc_behind_over_0p9_pc_in_front"], 2), "| over farther in:", np.round(out["density_0_to_0p45_pc_behind_over_farther_in"], 2))
    out["share_with_excess_by_F213"] = [{"F213": [a, b], **{name: [int((k & (d["verdict"] == "excess")).sum()), int((k & has).sum())] for name, z in (("0p9_pc_in_front", (-0.9, 0.0)), ("0_to_0p45_pc_behind", (0.0, 0.45)), ("farther_in", (0.45, 2.7))) for k in [d["l3c_F213"].between(a, b, inclusive="left") & d["d_front_pc"].between(*z, inclusive="left")]}} for a, b in ((15, 20), (20, 22), (22, 24.5))]
    for r in out["share_with_excess_by_F213"]:
        print("  sources with excess:", r)
    k = has & (d["e44"] >= 1) & sig & (d["l3c_F213"] < 21.5) & ~d["bad_core"]
    out["strong_excess_F213_below_21p5"] = {"sources": int(k.sum()), "published": int((k & pub).sum())}
    s, q = d[(d["verdict"] == "excess") & pub], lambda k: {"sources": int(k.sum()), "called_class1": int((k & s["class1"]).sum()), "median_excess": float(s.loc[k, "e44"].median())}
    out["class_label_of_confirmed_sources"] = {"in_front_of_the_edge": q(s["d_front_pc"] < 0), "0_to_0p9_pc_behind": q(s["d_front_pc"].between(0, 0.9))}

    # JWST alone.  "extra": F335M - F444W beyond ordinary stars of the same F200W - F335M, which hardly depends on dust (0.29: slope of the law)
    colour, x, y = j["F200W"] - j["F444W"], j["F200W"] - j["F335M"], j["F335M"] - j["F444W"]
    good = (j[["e_F200W", "e_F335M", "e_F444W"]] < 0.15).all(axis=1) & np.all((pos > lo) & (pos < hi), axis=1)
    extra = y - ordinary(x.clip(upper=1.2), y, good & (j["F444W"] < 17), 0.5)[0] - 0.29 * (x - 1.2).clip(lower=0)
    calm = (good & j["F200W"].between(15, 21.5) & (extra < 0.3)).to_numpy()                                                # ordinary neighbours
    dist, i = cKDTree(pos[calm]).query(pos, k=31)
    near = np.where(dist < 1e-6, np.nan, colour.to_numpy()[calm][i])
    strong, measured = good & (j["F444W"] < 16) & (colour - np.nanpercentile(near, 90, axis=1) >= 1), j["source_id"].isin(d.index[has])
    out["jwst_excess_sources_measured_by_roman"] = {name: [int((strong & k & measured).sum()), int((strong & k).sum())] for name, k in (("0p9_pc_in_front", j["d_front_pc"].between(-0.9, 0, inclusive="left")), ("0_to_0p45_pc_behind", j["d_front_pc"].between(0, 0.45, inclusive="left")), ("farther_in", j["d_front_pc"] >= 0.45))}
    print("excess sources of JWST alone (measured by Roman, all):", out["jwst_excess_sources_measured_by_roman"])
    red = good & (j["F444W"] < 17) & (colour - np.nanpercentile(near, 84, axis=1) >= 2) & (extra >= 0.3)
    lit = pd.read_parquet(DERIVED_DIR / "literature" / "reiter22_jwst_cliffs_parsed.parquet")
    lit = lit[lit["kind"] == "JWST_Driving_Source"]
    near = cKDTree(tl.plane(lit["ra"], lit["dec"])).query(pos[red.to_numpy()])[0]
    zones = ((-2.7, -0.225), (-0.225, 0.0), (0.0, 0.225), (0.225, 2.7))
    out["reddest_jwst_sources"] = {"sources": int(red.sum()), "by_distance_from_the_edge": [{"d_front_pc": [a, b], "sources": int((red & j["d_front_pc"].between(a, b, inclusive="left")).sum())} for a, b in zones],
                                   "within_1_arcsec_of_a_proposed_outflow_driving_source": int((near < 1).sum()), "measured_by_roman_in_F158_F184_F213": int(d["three"].reindex(j.loc[red, "source_id"]).fillna(False).sum())}
    j["reddest"] = red
    j.assign(x=pos[:, 0], y=pos[:, 1])[["Seq", "x", "y", "source_id", "d_front_pc", "reddest"]].to_parquet(REANALYSIS_DIR / "jwst_positions.parquet", index=False)
    print("strong excess, F213 < 21.5:", out["strong_excess_F213_below_21p5"], "\nlabels:", out["class_label_of_confirmed_sources"], "\nreddest:", out["reddest_jwst_sources"])
    (TABLE_DIR / "phase8_jwst_comparison.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
