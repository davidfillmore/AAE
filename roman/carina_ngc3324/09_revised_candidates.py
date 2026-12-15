#!/usr/bin/env python3
"""Phase 9: what became of the 239 published young stars and the 29 published discoveries.

Roman alone.  The same checks are applied to the core and to the control field (script 06):

  dust       the excess has to lie 0.28 mag and 3.8 sigma above the index of ordinary stars of the same F158 - F213, not above
             zero, because dust alone raises the index (script 07).
  profile    the source has to look like a star.  Extended sources are probably galaxies.  Next to the bright edge of the cloud
             the F129 aperture often contains light of the nebula.  A few bright stars have far too much light in the central
             pixels of one filter, in both fields.
  brightness F158 >= 18 and F213 <= 22.5.  JWST confirms only half of the brighter sources, and about half of the fainter ones
             are expected from the background.
  Where F129 is not usable, the second index F158 - F184 - F213 decides (0.15 mag and 3.8 sigma, star-like in all three).

JWST.  Where script 08 measured the 4.4 micron excess, it decides.  Its verdicts also show how reliable the Roman checks are.
Fainter than F213 = 22 an excess is as common deep in the cloud as around the cluster, so these sources may be galaxies.

Further tests: the number of background sources that would pass behind the dust of the core, for two extinction laws; changes of
brightness since the VISTA survey; young stars known from Spitzer; and the proposed driving sources of outflows.

Products: outputs/tables/phase9_revised_candidates.json, outputs/tables/carina_ngc3324_candidates_revised.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import tests_lib as tl
from config import DERIVED_DIR, REANALYSIS_DIR, TABLE_DIR

LIT = DERIVED_DIR / "literature"
F158_MIN, F213_MAX = 18.0, 22.5
OPEN = 22.0                                                                       # fainter sources with a JWST excess may be galaxies (script 08)
EXCESS, SIGMA = 0.28, 3.8                                                         # the published thresholds
EXCESS3 = 0.15                                                                    # for the second index, whose scatter is half as large
PASS, PASS3 = "passes all checks", "passes without F129"
BLENDED = {65872: "blended with a brighter star"}                                 # CAR-VLM-07, 0.45 arcsec away, seen in the cutouts


def load(name: str, trends: tuple | None = None) -> pd.DataFrame:
    s = tl.assess(pd.read_parquet(REANALYSIS_DIR / f"{name}_selected.parquet").set_index("source_id"), pd.read_parquet(REANALYSIS_DIR / f"diagnostics_{name}.parquet"), trends)
    s["published"] = s["yso"] & s["net"]
    s["above"] = s["four"] & (s["above_jhk"] >= EXCESS) & (s["sigma_jhk"] >= SIGMA)
    s["above3"] = s["three"] & (s["above_h18k"] >= EXCESS3) & (s["sigma_h18k"] >= SIGMA) & s["red3_is_star"]
    s["clean"] = s["f129_is_star"] & ~s["extended"] & ~s["bad_core"]
    s["range"] = (s["l3c_F158"] >= F158_MIN) & (s["l3c_F213"] <= F213_MAX)
    s["kept"] = s["published"] & s["above"] & s["clean"] & s["range"]
    return s


def roman_check(s: pd.DataFrame) -> pd.Series:
    use3 = ~s["f129_is_star"] | ~s["four"]                                        # no usable F129: the second index decides
    ok = np.where(use3, s["above3"], s["above"])
    d = pd.Series(np.where(ok, np.where(use3, PASS3, PASS), np.where(use3, "F129 not usable, undecided", "no significant excess beyond dust")), index=s.index)
    d[ok & (s["l3c_F158"] < F158_MIN)] = "too bright for reliable photometry"
    d[ok & (s["l3c_F213"] > F213_MAX)] = "too faint to exclude the background"
    d[s["bad_core"]] = "central pixels too bright"
    d[s["extended"]] = "extended, probably a galaxy"
    for i, txt in BLENDED.items():
        d[i] = txt
    return d


def result(s: pd.DataFrame) -> pd.Series:
    r = pd.Series("undecided", index=s.index)
    r[s["roman_check"].isin([PASS, PASS3])] = "candidate, not measured by JWST"
    r[s["roman_check"].isin([PASS, PASS3]) & (s["verdict"] == "unclear")] = "undecided"
    r[s["roman_check"].isin(["central pixels too bright", *BLENDED.values()])] = "artefact or blend"
    r[s["verdict"] == "none"] = "no infrared excess with JWST"
    r[s["verdict"] == "excess"] = np.where(s.loc[s["verdict"] == "excess", "l3c_F213"] <= OPEN, "infrared excess confirmed with JWST", "infrared excess with JWST, may be a galaxy")
    r[s["extended"]] = "probably a galaxy"
    return r


def expected_background(core: pd.DataFrame, ctrl: pd.DataFrame, law: str, runs: int = 10) -> dict:
    """How many sources would pass the checks with F129 in the core if it held only the population of the control field.

    In five zones of local extinction the control field is put behind the additional column that the median colour of the
    ordinary stars of the zone requires, with the sky noise of the core.  The share that passes is applied to the number of
    measured sources of the zone.  Control stars brighter than F158 = 18 are left out, because their measurement errors would be
    carried into the reliable range, although a star dimmed by real dust would not suffer from them.
    """
    p7 = tl.phase("07_dust_effect")
    fz, dim = tl.frozen(), p7.magnitudes(p7.spectra()["K0III"], law, 3.1, p7.passbands())
    parents, rng = p7.control_parents(ctrl, dim), np.random.default_rng(8)
    parents = parents[parents["l3m_F158"] + fz["apcor"]["F158"] >= F158_MIN]
    clean, red0 = ctrl["clean"].reindex(parents.index).to_numpy(), dim["F158"] - dim["F213"]
    noise = core.loc[core["three"], [f"sig_{f}" for f in tl.NIR5]].dropna()
    eff, typical = core.loc[core["yso"], "net"].mean(), lambda s: s.loc[s["four"] & s["l3c_F213"].between(20, 22), "red"].median()
    groups = {"reliable range": lambda c: (c["l3c_F158"] >= F158_MIN) & (c["l3c_F213"] <= F213_MAX), "F213 22.5-23.5": lambda c: c["l3c_F213"].between(F213_MAX, 23.5, inclusive="right"), "F213 > 23.5": lambda c: c["l3c_F213"] > 23.5}
    total = dict.fromkeys(groups, 0.0)
    for lo, hi in ((0, 5), (5, 7), (7, 10), (10, 14), (14, 40)):
        z = core["av_nicer_local"].between(lo, hi, inclusive="left")
        av = max(0.0, float(np.interp(typical(core[z]), red0, p7.AV) - np.interp(typical(ctrl), red0, p7.AV)))
        n, k = dict.fromkeys(groups, 0), dict.fromkeys(groups, 0)
        for _ in range(runs):
            c = p7.behind_dust(parents, noise, dim, av, fz, rng)
            red = c["l3c_F158"] - c["l3c_F213"]
            x, y = tl.trend(c, "ex_jhk", c["four"] & np.isfinite(c["ex_jhk"]), 0.25)
            above = c["ex_jhk"] - np.where(red <= x[-1], np.interp(red, x, y), y[-1] + tl.TREND_SLOPE * (red - x[-1]))
            ok = c["four"] & c["yso"] & (above >= EXCESS) & (above / (c["ex_jhk"] / c["z_jhk"]) >= SIGMA) & clean
            for g, inside in groups.items():
                n[g] += int((c["four"] & inside(c)).sum())
                k[g] += int((ok & inside(c)).sum())
        for g, inside in groups.items():
            total[g] += float(eff * (z & core["four"] & inside(core)).sum() * k[g] / n[g])
    return total


def variability(s: pd.DataFrame) -> dict:
    """Share of sources whose H or K brightness changed between VISTA (Preibisch et al. 2014) and Roman by 4 sigma of the scatter of similar ordinary stars."""
    h = pd.read_parquet(LIT / "preibisch14_hawki__table_1.parquet").apply(pd.to_numeric, errors="coerce")
    a, b, o = tl.plane(s["ra"], s["dec"]), tl.plane(h["_RA"], h["_DE"]), (s["four"] & s["l3c_F213"].between(16, 19)).to_numpy()
    t = cKDTree(b)
    d, i = t.query(a)
    a = a - np.median(a[o & (d < 0.6)] - b[i[o & (d < 0.6)]], axis=0)
    d, i = t.query(a)
    dh, dk = s["l3c_F158"] - h["Hmag"].to_numpy()[i], s["l3c_F213"] - h["Ksmag"].to_numpy()[i]
    q = s["four"] & (d < 0.3) & np.isfinite(dh) & np.isfinite(dk) & (h["S/N(Ks)"].to_numpy()[i] >= 10) & s["l3c_F213"].between(17, 20.5)
    o, X, change = q & ~s["published"], np.column_stack([s["l3c_F213"] / 0.3, s["red"] / 0.15]), pd.Series(False, index=s.index)
    near = cKDTree(X[o.to_numpy()]).query(X[q.to_numpy()], k=61)[1][:, 1:]
    for v in (dh, dk):
        w = v[o].to_numpy()[near]
        med = np.median(w, axis=1)
        change[q] |= np.abs(v[q].to_numpy() - med) >= 4 * np.hypot(1.4826 * np.median(np.abs(w - med[:, None]), axis=1), 0.05)
    g = {"ordinary": o, "published, confirmed with JWST": q & s["published"] & (s["verdict"] == "excess"), "published, no excess with JWST": q & s["published"] & (s["verdict"] == "none"), "passes the Roman checks": q & s["kept"]}
    return {n: {"measured": int(k.sum()), "changed": int(change[k].sum())} for n, k in g.items()}


def known_objects(s: pd.DataFrame, m: pd.DataFrame, seed: int = 8) -> dict:
    """Recovery of Spitzer's young stars (Kuhn et al. 2021), and matches with proposed driving sources of outflows (Reiter et al. 2022)."""
    xy, out = tl.plane(m["ra"], m["dec"]), {}
    t, sp = cKDTree(xy), pd.read_parquet(LIT / "spicy_kuhn21__t0.parquet")
    p = tl.plane(pd.to_numeric(sp["RA_ICRS"]), pd.to_numeric(sp["DE_ICRS"]))
    p, best, mag = p[t.query(p)[0] < 3.0], [], m["mag_F213"].to_numpy()
    for j in t.query_ball_point(p, 1.2):
        if j:
            best.append(int(m.index[min(j, key=lambda k: mag[k])]))
    out["spitzer_spicy"] = {"in_field": len(p), "measured": int(sum(b in s.index and bool(s.at[b, "three"]) for b in best)), "published": int(sum(b in s.index and bool(s.at[b, "published"]) for b in best))}
    r = pd.read_parquet(LIT / "reiter22_jwst_cliffs_parsed.parquet")
    r = r[r["kind"] == "JWST_Driving_Source"].drop_duplicates("id")
    p = tl.plane(r["ra"], r["dec"])
    p = p[t.query(p)[0] < 3.0]
    q = s[s["published"]]
    c, rng = cKDTree(tl.plane(q["ra"], q["dec"])), np.random.default_rng(seed)
    d, i = c.query(p)
    sim = []
    for _ in range(4000):
        th, a = rng.uniform(0, 2 * np.pi, len(p)), rng.uniform(15, 45, len(p))
        sim.append(int((c.query(p + np.column_stack([a * np.cos(th), a * np.sin(th)]))[0] < 1).sum()))
    out["proposed_outflow_driving_sources"] = {"in_field": len(p), "published_within_1_arcsec": sorted(int(q.index[k]) for k in i[d < 1]), "expected_by_chance": float(np.mean(sim)), "p": float(np.mean(np.array(sim) >= (d < 1).sum())),
                                           "with_a_source_measured_in_F158_F184_F213": int(sum(any(b in s.index and bool(s.at[b, "three"]) for b in m.index[j]) for j in t.query_ball_point(p, 1.0)))}
    span = (xy.max(axis=0) - xy.min(axis=0)).prod()
    out["chance_of_a_catalogued_neighbour_within_0p8_arcsec"] = float(1 - np.exp(-len(m) / span * np.pi * 0.8 ** 2))
    return out


def main() -> None:
    m = pd.read_parquet(tl.MASTER_PATH).set_index("source_id")
    core = load("core")
    trends = (core.attrs["trend_jhk"], core.attrs["trend_h18k"])
    ctrl = load("control", trends)
    core = core.join(m[["d_front_pc", "av_nicer_local", "r_hd92206_pc"]]).join(pd.read_parquet(REANALYSIS_DIR / "jwst_excess.parquet"))
    core["roman_check"] = roman_check(core)
    core["result"] = result(core)
    out = {"trend": {"F158_F213": trends[0][0], "ex_jhk": trends[0][1]}, "counts": {}}

    # the core against the control field
    f158, f213 = (lambda s: s["l3c_F158"] >= F158_MIN), (lambda s: s["l3c_F213"])
    groups = {"F158 < 18": lambda s: ~f158(s), "F213 < 20": lambda s: f158(s) & (f213(s) < 20), "F213 20-21": lambda s: f158(s) & f213(s).between(20, 21, inclusive="left"), "F213 21-22.5": lambda s: f158(s) & f213(s).between(21, F213_MAX),
              "reliable range": lambda s: s["range"], "F213 22.5-23.5": lambda s: f213(s).between(F213_MAX, 23.5, inclusive="right"), "F213 > 23.5": lambda s: f213(s) > 23.5}
    print("core | control: published, above the dust trend, star-like")
    for g, sel in groups.items():
        out["counts"][g] = {n: {"measured": int((sel(s) & s["four"]).sum()), "published": int((sel(s) & s["published"]).sum()), "above_dust_trend": int((sel(s) & s["published"] & s["above"]).sum()), "star_like": int((sel(s) & s["published"] & s["above"] & s["clean"]).sum())} for n, s in (("core", core), ("control", ctrl))}
        print(f"  {g:16s}: " + " | ".join("{published:3d} {above_dust_trend:3d} {star_like:3d} (of {measured})".format(**r) for r in out["counts"][g].values()))
    out["expected_background_in_core"] = {law: expected_background(core, ctrl, law) for law in ("G23", "F99")}
    print("expected in the core from the control population behind its dust:", {law: {k: round(v, 1) for k, v in r.items()} for law, r in out["expected_background_in_core"].items()})

    # how reliable the Roman checks are
    pub = core[core["published"]]
    out["jwst_verdict_by_roman_check"] = {c: {"published": len(g), "measured_by_jwst": int((g["verdict"] != "").sum()), **{v: int((g["verdict"] == v).sum()) for v in ("excess", "none", "unclear")}} for c, g in pub.groupby("roman_check")}
    out["results_of_239"] = pub["result"].value_counts().to_dict()
    out["results_of_class1"] = pub.loc[pub["class1"], "result"].value_counts().to_dict()
    for c, r in sorted(out["jwst_verdict_by_roman_check"].items(), key=lambda q: -q[1]["published"]):
        print(f"  {c:38s} {r}")
    print("results of the 239:", out["results_of_239"])

    w, r = core["four"] & core["range"], core["r_hd92206_pc"]
    out["passing_by_distance_from_HD92206"] = [{"pc": [a, b], "passing": int((core["kept"] & r.between(a, b, inclusive="left")).sum()), "measured": int((w & r.between(a, b, inclusive="left")).sum())} for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 7))]
    out["variability"], out["known_objects"] = variability(core), known_objects(core, m)
    for k in ("passing_by_distance_from_HD92206", "variability", "known_objects"):
        print(k, json.dumps(out[k]))

    v = pd.read_csv(TABLE_DIR / "carina_ngc3324_master_vetted_catalog.csv")
    t = core.loc[core.index[core["published"] | core.index.isin(v["source_id"])]].copy()
    t["discovery_id"] = v.set_index("source_id")["cand_id"].reindex(t.index).fillna("")
    t["published_class"] = np.where(~t["published"], "", np.where(t["class1"], "Class I", "Class II"))
    cols = {"discovery_id": "discovery_id", "tile": "tile", "ra": "ra_deg", "dec": "dec_deg", "l3c_F129": "mag_F129", "l3c_F158": "mag_F158", "l3c_F184": "mag_F184", "l3c_F213": "mag_F213", "published_class": "published_class", "result": "result",
            "roman_check": "roman_check", "in_jwst_field": "in_jwst_field", "e44": "jwst_excess_4p4um", "s44": "jwst_excess_error", "verdict": "jwst_verdict", "F200W": "jwst_F200W_vega", "F444W": "jwst_F444W_vega", "ex_jhk": "published_index",
            "trend_jhk": "index_of_ordinary_stars", "above_jhk": "excess_beyond_dust", "sigma_jhk": "excess_sigma", "above_h18k": "second_index_excess", "sigma_h18k": "second_index_sigma", "sharp_F158": "sharpness_F158_sigma",
            "sharp_F213": "sharpness_F213_sigma", "f129_is_star": "F129_is_centred_star", "d_front_pc": "d_front_pc", "av_nicer_local": "local_A_V", "r_hd92206_pc": "r_hd92206_pc"}
    t = t[list(cols)].rename(columns=cols)
    order = ["infrared excess confirmed with JWST", "candidate, not measured by JWST", "infrared excess with JWST, may be a galaxy", "undecided", "no infrared excess with JWST", "probably a galaxy", "artefact or blend"]
    t["_o"] = t["result"].map({d: i for i, d in enumerate(order)})
    t = t.sort_values(["_o", "mag_F213"]).drop(columns="_o")
    t.round({c: 5 if c.endswith("_deg") else 2 for c in t.select_dtypes("number").columns}).to_csv(TABLE_DIR / "carina_ngc3324_candidates_revised.csv")
    d29 = t[t["discovery_id"].ne("") & t["discovery_id"].ne("CAR-VLM-03")].sort_values("discovery_id")                       # CAR-VLM-03 had been rejected before publication
    num = lambda x, n: None if pd.isna(x) else round(float(x), n)
    out["discoveries"] = {q.discovery_id: {"source_id": int(i), "F213": num(q.mag_F213, 2), "result": q.result, "roman_check": q.roman_check, "in_jwst_field": bool(q.in_jwst_field), "jwst_excess": num(q.jwst_excess_4p4um, 2), "jwst_excess_error": num(q.jwst_excess_error, 2),
                                           "excess_beyond_dust": num(q.excess_beyond_dust, 2), "excess_sigma": num(q.excess_sigma, 1), "second_index_sigma": num(q.second_index_sigma, 1)} for i, q in d29.iterrows()}
    out["results_of_29"] = d29["result"].value_counts().to_dict()
    print("results of the 29:", out["results_of_29"])
    print(d29[["discovery_id", "mag_F213", "roman_check", "in_jwst_field", "jwst_excess_4p4um", "jwst_excess_error", "result"]].to_string())
    (TABLE_DIR / "phase9_revised_candidates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
