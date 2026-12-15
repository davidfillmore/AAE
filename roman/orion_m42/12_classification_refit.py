#!/usr/bin/env python3
"""Phase 12: what the photometry of the F062-dropouts can and cannot say about their nature.

Review items: Valency W1/C1 (intrinsic luminosity), W5/C5 (extinction prior), W6/C6 (colour zero points) and
internal CR1 (no stellar branch, boundary solutions) and CR2 (types contradict luminosities, hand-set masses).

  1. The published classifier (script 06) is re-implemented with the extinction prior and the colour zero point
     as options.  With the published options (catalog colours, no zero-point correction) it must return the
     published class of all 142 sources; the other combinations give the class counts and migrations the
     reviews ask for.  Random zero points drawn from their uncertainties propagate the calibration error,
     which is correlated between the two colours because both contain F158.
  2. Each source is fitted with a reddened ordinary star (F-M dwarf locus) and with 1-5 Myr isochrones at the
     distance of the cluster, where mass and extinction must reproduce the three magnitudes together.  The
     fits use calibrated zero points and the extinction of the real passbands.  The extinction of the star is
     compared with the dust column inferred in the skycell (script 09).
  3. The identical code is run on (a) the background sources that the forward model of script 09 sends through
     the published selection and (b) the spectroscopically typed ONC brown dwarfs.  The first gives the rate at
     which a background source receives each label, the second the rate for true members.
  4. Dereddened luminosities of the 142 sources on the native and the calibrated scale, the intrinsic-luminosity
     cut applied to them, and isochrone masses that hold only if a source is a cluster member.

Products: outputs/tables/phase12_refit_142.csv, outputs/tables/phase12_refit_summary.json.
"""
import json
import time

import numpy as np
import pandas as pd

import reanalysis_columns as rc
import reanalysis_lib as rl
from astro_models import HONAKER26_ROMAN_POLYS, compute_roman_extinction_ratios, eval_honaker26_color
from config import DIST_MOD, REANALYSIS_DIR, TABLE_DIR, ensure_dirs

FORWARD_PASSES = REANALYSIS_DIR / "control" / "forward_tier_b_passes.parquet"
AGES = (1.0, 2.0, 3.0, 5.0)
CLASSES = ("Young_L0_L6_PMO", "Young_M7_M9_BD", "F106_Dropout_Red_PMO", "T_PMO_or_CompactGal", "Embedded_YSO_or_RedBG")
P95_1DOF = 3.84
# scatter adopted for the loci (mag): intrinsic width of the stellar locus at fixed type, and of young photospheres
# about model colours (dusty L dwarfs are up to 0.15 mag redder in F158-F213 than the models; script 10)
SIG_STAR = (0.08, 0.08)
SIG_MODEL = (0.20, 0.15)
SIG_MAG = 0.20                # absolute F213: cluster depth, age spread inside a bin, zero point
SIG_ZP = 0.04                 # colour zero points in the control field (script 10)
TOLERANCE = 1.5               # a star may need this multiple of the column inferred at its position (structure below the map resolution)
N_ZP_DRAWS = 200


# ----------------------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------------------
def zero_points() -> dict:
    """Roman minus reference, in the two colours (F106-F158, F158-F213) and per band, for every calibration."""
    old = json.loads((TABLE_DIR / "phase6_honaker26_summary.json").read_text())["commissioning_zeropoint_audit"]
    new = json.loads((TABLE_DIR / "phase10_summary.json").read_text())["d_zero_points"]["stratified_by_tile_group"]
    band = {f: new[f]["control_field"]["weighted_mean_native"] for f in ("F106", "F158", "F213")}
    audit = json.loads((TABLE_DIR / "phase10_zeropoint_audit.json").read_text())["control_field"]["summary_by_band"]
    h, v = old["vlt_hawki_drass16"], old["vision_vista16"]
    return {
        "band_native_minus_true": band, "band_uncertainty": {f: audit[f]["spread_between_anchors_sd"] for f in band},
        "colour_shifts": {
            "native": (0.0, 0.0),
            "control_field": (band["F106"] - band["F158"], band["F158"] - band["F213"]),
            "hawki_log_lambda": (h["dCol_106_158"], h["dCol_158_213"]),
            "hawki_log_lambda_faint": (h["dCol_106_158"], h["faint_dCol_158_213"]),
            "vision_log_lambda": (v["dCol_106_158"], v["dCol_158_213"]),
        },
    }


def photometry_frame(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Magnitudes, errors, F106 limit and map extinction in the form the fits need."""
    out = pd.DataFrame(index=df.index)
    for f in ("F106", "F158", "F213"):
        out[f"m{f[1:]}"] = df[f"{prefix}mag_{f}"].to_numpy(float)
        out[f"e{f[1:]}"] = 1.085736 / df[f"{prefix}snr_{f}"].to_numpy(float)
    out["has106"] = np.isfinite(out["m106"]) & (df[f"{prefix}snr_F106"].to_numpy(float) >= 3.0)
    out["lim106"] = df["lim3_F106"].to_numpy(float)
    interp_av, interp_err = rl.phase("06_honaker26_spectral_typing").load_nicer_interpolators()
    pts = np.column_stack([df[f"{prefix}dec"].to_numpy(float), df[f"{prefix}ra"].to_numpy(float)])
    out["av_map"], out["av_map_err"] = interp_av(pts), interp_err(pts)
    return out.reset_index(drop=True)


def map_scatter(master: pd.DataFrame) -> float:
    """Robust scatter of single-star extinctions about the map, as a fraction of the map value."""
    t = master[master["av_map_tracer"].astype(bool)]
    interp_av, _ = rl.phase("06_honaker26_spectral_typing").load_nicer_interpolators()
    m = interp_av(np.column_stack([t["dec"], t["ra"]]))
    d = t["av_nicer"].to_numpy() - m
    var = (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 - np.median(t["av_nicer_err"].to_numpy() ** 2)
    return float(np.sqrt(max(var, 0.0)) / np.median(m))


# ----------------------------------------------------------------------------------------------------------
# The published classifier with options
# ----------------------------------------------------------------------------------------------------------
def _ratios() -> tuple[float, float, float]:
    e = compute_roman_extinction_ratios(rv=5.5, teff_k=2800.0, av_ref=5.0, model_name="G23")
    return e["F106"] - e["F158"], e["F158"] - e["F213"], e["F213"]


def real_ratios(teff: float, av: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E(F106-F158)/A_V, E(F158-F213)/A_V and A_F213/A_V of the real passbands (G23, R_V = 5.5) at each A_V."""
    e = rc.BandExtinction(5.5, "G23", teff)
    r = {f: np.interp(av, e.av_grid, e.ratio[f]) for f in ("F106", "F158", "F213")}
    return r["F106"] - r["F158"], r["F158"] - r["F213"], r["F213"]


def prior_penalty(av: np.ndarray, p: pd.DataFrame, prior: str, scatter: float) -> np.ndarray:
    """Penalty (in units of chi^2, already halved as in script 06) on a grid of A_V, one row per source."""
    m = p["av_map"].to_numpy()[:, None]
    if prior == "one_sided":
        return 0.5 * np.where(av > m + 1.5, ((av - (m + 1.5)) / (np.maximum(p["av_map_err"].to_numpy(), 1.5)[:, None] + 1.5)) ** 2, 0.0)
    if prior == "two_sided":          # a sightline can lie above or below the beam-averaged map
        return 0.5 * (av - m) ** 2 / (np.maximum(p["av_map_err"].to_numpy(), 1.5)[:, None] ** 2 + (scatter * m) ** 2)
    if prior == "none":
        return np.zeros((len(p), len(av)))
    raise ValueError(prior)


def fit_track(p: pd.DataFrame, c1: np.ndarray, c2: np.ndarray, s1: np.ndarray, s2: np.ndarray, pen: np.ndarray, av: np.ndarray,
              shift: tuple, k: tuple) -> dict:
    """Best point of a colour track (c1, c2)(i) + A_V k for every source; ``s1``/``s2`` are the track scatters and
    ``k`` the colour excesses per A_V (constants, or arrays along ``av``)."""
    n, ni = len(p), len(c1)
    o1, o2 = p["m106"].to_numpy() - p["m158"].to_numpy() - shift[0], p["m158"].to_numpy() - p["m213"].to_numpy() - shift[1]
    lim = p["lim106"].to_numpy() - p["m158"].to_numpy() - shift[0]
    e1, e2 = np.hypot(p["e106"], p["e158"]).to_numpy(), np.hypot(p["e158"], p["e213"]).to_numpy()
    has = p["has106"].to_numpy()
    best = {q: np.empty(n) for q in ("i", "av", "chi2", "total")}
    prof = np.empty((n, ni))
    for j in range(n):
        m1, m2 = c1[:, None] + av[None, :] * k[0], c2[:, None] + av[None, :] * k[1]
        x2 = ((o2[j] - m2) / np.hypot(e2[j], s2)[:, None]) ** 2
        if has[j]:
            x1 = ((o1[j] - m1) / np.hypot(e1[j], s1)[:, None]) ** 2
        elif np.isfinite(lim[j]):
            x1 = np.where(m1 < lim[j], ((lim[j] - m1) / s1[:, None]) ** 2, 0.0)
        else:
            x1 = np.zeros_like(m1)
        tot = x1 + x2 + pen[j][None, :]
        i, a = np.unravel_index(np.argmin(tot), tot.shape)
        best["i"][j], best["av"][j], best["chi2"][j], best["total"][j] = i, av[a], x1[i, a] + x2[i, a], tot[i, a]
        prof[j] = tot.min(axis=1)
    best["i"] = best["i"].astype(int)
    best["profile"] = prof
    return best


def published_classifier(p: pd.DataFrame, shift: tuple = (0.0, 0.0), prior: str = "one_sided", scatter: float = 0.0) -> pd.DataFrame:
    k1, k2, k213 = _ratios()
    av = np.linspace(0.0, 24.0, 121) if prior == "one_sided" else np.linspace(0.0, 40.0, 201)
    pen = prior_penalty(av, p, prior, scatter)
    spt_y, spt_t = np.linspace(6.5, 16.5, 101), np.linspace(19.0, 28.0, 91)
    rms = lambda c, q: float(np.hypot(HONAKER26_ROMAN_POLYS[(c, q)]["rms"], 0.10))  # noqa: E731
    y = fit_track(p, eval_honaker26_color("F106-F158", spt_y, "young"), eval_honaker26_color("F158-F213", spt_y, "young"),
                  np.full(101, rms("F106-F158", "young")), np.full(101, rms("F158-F213", "young")), pen, av, shift, (k1, k2))
    t = fit_track(p, eval_honaker26_color("F106-F158", spt_t, "field"), eval_honaker26_color("F158-F213", spt_t, "field"),
                  np.full(91, rms("F106-F158", "field")), np.full(91, rms("F158-F213", "field")), pen, av, shift, (k1, k2))
    c2 = p["m158"].to_numpy() - p["m213"].to_numpy() - shift[1]
    q = p["m106"].to_numpy() - p["m158"].to_numpy() - shift[0] - (k1 / k2) * c2
    has, sy, cy, ct = p["has106"].to_numpy(), spt_y[y["i"]], y["chi2"], t["chi2"]
    cls = np.full(len(p), "Embedded_YSO_or_RedBG", dtype=object)
    av_m = y["av"].copy()
    tc = has & (q > 0.90) & (c2 < 0.45) & (ct < cy)
    emb = has & ~tc & (((c2 > 0.85) & (q < -0.25)) | ((cy > 6.5) & (q < -0.35)))
    good = has & ~tc & ~emb & (cy <= 6.5) & (y["av"] <= p["av_map"].to_numpy() + 4.5)
    late = has & ~tc & ~emb & ~good & (q > 0.90)
    cls[tc | late] = "T_PMO_or_CompactGal"
    av_m[tc | late] = t["av"][tc | late]
    cls[good] = np.where(sy[good] >= 10.0, "Young_L0_L6_PMO", "Young_M7_M9_BD")
    cls[~has] = "F106_Dropout_Red_PMO"
    prof = y["profile"] - y["profile"].min(axis=1, keepdims=True)
    inside = prof <= 1.0
    lo, hi = spt_y[inside.argmax(axis=1)], spt_y[100 - inside[:, ::-1].argmax(axis=1)]
    return pd.DataFrame({"cls": cls, "spt": sy, "spt_lo68": lo, "spt_hi68": hi, "av": y["av"], "av_for_m": av_m, "chi2": cy, "q_yhk": np.where(has, q, np.nan),
                         "M_F213_0": p["m213"].to_numpy() - DIST_MOD - av_m * k213})


# ----------------------------------------------------------------------------------------------------------
# Reddened stars, and cluster members on isochrones
# ----------------------------------------------------------------------------------------------------------
def stellar_locus() -> tuple[np.ndarray, np.ndarray, list]:
    """F-M6 dwarfs: BT-Settl synthetic colours above 3,900 K and the field polynomials for M0-M6.5."""
    t = pd.read_csv(TABLE_DIR / "phase10_synthetic_colour_loci.csv")
    b = t[(t["population"] == "MS_dwarf_model") & t["library"].str.startswith("BT-Settl") & t["teff"].between(3900, 7000)].sort_values("teff", ascending=False)
    s = np.linspace(0.0, 6.5, 27)
    return (np.concatenate([b["F106-F158"].to_numpy(), eval_honaker26_color("F106-F158", s, "field")]),
            np.concatenate([b["F158-F213"].to_numpy(), eval_honaker26_color("F158-F213", s, "field")]),
            [f"{x:.0f} K" for x in b["teff"]] + [f"M{x:.1f}" for x in s])


def fit_star(p: pd.DataFrame, shift: tuple) -> dict:
    c1, c2, lab = stellar_locus()
    av = np.linspace(0.0, 60.0, 301)
    k1, k2, _ = real_ratios(4000.0, av)
    s1, s2 = np.full(len(c1), np.hypot(SIG_STAR[0], SIG_ZP)), np.full(len(c1), np.hypot(SIG_STAR[1], SIG_ZP))
    r = fit_track(p, c1, c2, s1, s2, np.zeros((len(p), len(av))), av, shift, (k1, k2))
    r["label"] = np.array(lab)[r["i"]]
    return r


def isochrones() -> dict:
    """(age, atmosphere) -> mass grid and absolute F106, F158, F213 (AB) from ATMO 2020 tracks (script 10)."""
    t = pd.read_csv(TABLE_DIR / "phase10_isochrones_roman.csv")
    grid = np.geomspace(1.0, 70.0, 220)
    out = {}
    for age in AGES:
        for atm in ("ATMO 2020 CEQ", "BT-Settl CIFIST"):
            g = t[(t["model"] == "ATMO2020") & (t["atmosphere"] == atm) & np.isclose(t["age_myr"], age)].sort_values("mass_mjup")
            lm = np.log(g["mass_mjup"].to_numpy())
            use = (grid >= g["mass_mjup"].min()) & (grid <= g["mass_mjup"].max())
            out[(age, atm)] = {"mass": grid[use], "teff": np.interp(np.log(grid[use]), lm, g["teff"])} | {
                f: np.interp(np.log(grid[use]), lm, g[f"M_{f}_AB"]) for f in ("F106", "F158", "F213")}
    return out


def fit_member(p: pd.DataFrame, zp: dict, iso: dict) -> pd.DataFrame:
    """Mass and extinction that reproduce F106, F158 and F213 at the cluster distance, for each age."""
    av = np.linspace(0.0, 40.0, 201)
    k1, k2, k213 = real_ratios(2500.0, av)
    o1 = p["m106"].to_numpy() - p["m158"].to_numpy() - (zp["F106"] - zp["F158"])
    o2 = p["m158"].to_numpy() - p["m213"].to_numpy() - (zp["F158"] - zp["F213"])
    lim = p["lim106"].to_numpy() - p["m158"].to_numpy() - (zp["F106"] - zp["F158"])
    m0 = p["m213"].to_numpy() - zp["F213"] - DIST_MOD
    s1 = np.hypot(np.hypot(p["e106"], p["e158"]).to_numpy(), SIG_MODEL[0])
    s2 = np.hypot(np.hypot(p["e158"], p["e213"]).to_numpy(), SIG_MODEL[1])
    sm = np.hypot(p["e213"].to_numpy(), SIG_MAG)
    has = p["has106"].to_numpy()
    out = {}
    for age in AGES:
        res = np.full((len(p), 4), np.nan)
        res[:, 0] = np.inf
        for atm in ("ATMO 2020 CEQ", "BT-Settl CIFIST"):
            g = iso[(age, atm)]
            m1, m2 = (g["F106"] - g["F158"])[:, None] + av * k1, (g["F158"] - g["F213"])[:, None] + av * k2
            mm = g["F213"][:, None] + av * k213
            for j in range(len(p)):
                x = ((o2[j] - m2) / s2[j]) ** 2 + ((m0[j] - mm) / sm[j]) ** 2
                if has[j]:
                    x = x + ((o1[j] - m1) / s1[j]) ** 2
                elif np.isfinite(lim[j]):
                    x = x + np.where(m1 < lim[j], ((lim[j] - m1) / SIG_MODEL[0]) ** 2, 0.0)
                i, a = np.unravel_index(np.argmin(x), x.shape)
                if x[i, a] < res[j, 0]:
                    res[j] = (x[i, a], g["mass"][i], av[a], g["teff"][i])
        for q, name in enumerate(("chi2", "mass", "av", "teff")):
            out[f"member_{name}_{age:g}Myr"] = res[:, q]
    d = pd.DataFrame(out)
    young = np.column_stack([d[f"member_chi2_{a:g}Myr"] for a in (1.0, 2.0, 3.0)])
    d["member_chi2_best_1_3Myr"] = young.min(axis=1)
    return d


def neutral_label(chi_star: np.ndarray, chi_member: np.ndarray, av_star: np.ndarray, column: np.ndarray) -> np.ndarray:
    """Which of the two interpretations the three magnitudes allow (95% level, one degree of freedom)."""
    star = (chi_star < P95_1DOF) & (av_star <= TOLERANCE * column)      # enough dust behind which to hide it
    mem = chi_member < P95_1DOF
    return np.select([star & mem, star & ~mem, ~star & mem], ["either", "star_only", "member_only"], default="neither")


def dust_column_av(ra: np.ndarray, dec: np.ndarray, tile: np.ndarray) -> np.ndarray:
    """Dust column at each position, as A_V of the adopted law (R_V = 5.5): the mean of the two external maps, each
    scaled by the multiple that script 09 infers from colours in the skycell (the mean multiple where none could be)."""
    cm = rc.ColumnMaps()
    d = json.loads((TABLE_DIR / "phase9_contamination_summary.json").read_text())["dust_models"]
    out = []
    for name in ("L14", "S11"):
        mult = {t: v[1] for t, v in d[name]["column_multiple_p16_p50_p84"].items()}
        mean = float(np.mean([mult[t] for t in mult if not t.endswith("x40y57")]))      # x40y57 holds three faint sources only
        out.append(cm.a_ks(name, ra, dec) * np.array([mult.get(t, mean) for t in tile]))
    return np.nanmean(np.vstack(out), axis=0) / cm.k_ks_rv55


def refit(p: pd.DataFrame, ra: np.ndarray, dec: np.ndarray, tile: np.ndarray, zp: dict, iso: dict) -> pd.DataFrame:
    star = fit_star(p, zp["colour_shifts"]["control_field"])
    mem = fit_member(p, zp["band_native_minus_true"], iso)
    col = dust_column_av(ra, dec, tile)
    out = pd.DataFrame({"star_type": star["label"], "star_av": star["av"], "star_chi2": star["chi2"], "dust_column_av": col})
    out = pd.concat([out, mem], axis=1)
    out["interpretation"] = neutral_label(star["chi2"], mem["member_chi2_best_1_3Myr"].to_numpy(), star["av"], col)
    return out


def column_use(fit: pd.DataFrame, w: np.ndarray) -> dict:
    """How the extinction needed by an ordinary star compares with the dust column, among the sources that a star fits."""
    ok = (fit["star_chi2"] < P95_1DOF).to_numpy()
    r = (fit["star_av"] / fit["dust_column_av"]).to_numpy()
    f = lambda m: float(w[m].sum() / w.sum())  # noqa: E731
    i = np.argsort(r[ok])
    c = np.cumsum(w[ok][i])
    return {"star_fits_colours": f(ok), "star_fits_within_column": f(ok & (r <= 1.0)), "star_fits_within_tolerance": f(ok & (r <= TOLERANCE)), "star_fits_within_twice_the_column": f(ok & (r <= 2.0)),
            "median_A_V_over_column": float(r[ok][i][np.searchsorted(c, 0.5 * c[-1])])}


# ----------------------------------------------------------------------------------------------------------
def counts(x, keys) -> dict:
    s = pd.Series(list(x)).value_counts()
    return {k: int(s.get(k, 0)) for k in keys}


def weighted(x: np.ndarray, w: np.ndarray, keys) -> dict:
    return {k: float(w[np.asarray(x) == k].sum() / w.sum()) for k in keys}


INTERP = ("either", "star_only", "member_only", "neither")


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    zp, iso = zero_points(), isochrones()
    master = pd.read_parquet(rl.MASTER_PATH)
    pub = pd.read_csv(TABLE_DIR / "phase6_substellar_142_honaker26_typed.csv")
    valid = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id")
    cand = pub[["source_id"]].merge(master, on="source_id", how="left")
    p = photometry_frame(cand)
    scatter = map_scatter(master)
    good = (valid.loc[cand["source_id"], "status_tier_b_filters"] == "good").to_numpy()

    # 1. reproduce the published classes, then vary prior and zero point
    base = published_classifier(p)
    same = base["cls"].to_numpy() == pub["honaker_class"].to_numpy()
    if not same.all():
        raise RuntimeError(f"published classes not reproduced: {int(same.sum())}/142")
    if np.abs(base["spt"] - pub["honaker_spt_young"]).max() > 0.051 or np.abs(base["av"] - pub["honaker_av_fit"]).max() > 0.11:
        raise RuntimeError("published types or extinctions not reproduced")
    variants, migr = {}, {}
    for prior in ("one_sided", "two_sided", "none"):
        for zname, shift in zp["colour_shifts"].items():
            r = published_classifier(p, shift, prior, scatter)
            ch = r["cls"].to_numpy() != base["cls"].to_numpy()
            key = f"{prior} | {zname}"
            both = p["has106"].to_numpy()
            variants[key] = {"classes_142": counts(r["cls"], CLASSES), "classes_verified": counts(r["cls"][good], CLASSES), "n_changed_class": int(ch.sum()),
                             "median_abs_change_spt": float(np.median(np.abs(r["spt"] - base["spt"])[both])), "max_abs_change_spt": float(np.abs(r["spt"] - base["spt"])[both].max()),
                             "median_change_av": float(np.median((r["av"] - base["av"])[both])), "n_at_grid_edge": int(((r["spt"] <= 6.55) | (r["spt"] >= 16.45))[both].sum())}
            if ch.any():
                migr[key] = {f"{a} -> {b}": int(n) for (a, b), n in pd.DataFrame({"a": base["cls"][ch], "b": r["cls"][ch]}).value_counts().items()}
    stable = np.ones(142, dtype=bool)
    for zname, shift in zp["colour_shifts"].items():
        for prior in ("one_sided", "two_sided", "none"):
            stable &= published_classifier(p, shift, prior, scatter)["cls"].to_numpy() == base["cls"].to_numpy()

    # calibration error: one offset per filter, so the two colour shifts share the F158 term
    rng_zp = np.random.default_rng(12)
    e = rng_zp.normal(0.0, [zp["band_uncertainty"][f] for f in ("F106", "F158", "F213")], size=(N_ZP_DRAWS, 3))
    centre, ref = np.array(zp["colour_shifts"]["control_field"]), published_classifier(p, zp["colour_shifts"]["control_field"])["cls"].to_numpy()
    shifts = centre + np.column_stack([e[:, 0] - e[:, 1], e[:, 1] - e[:, 2]])
    flips = np.array([published_classifier(p, tuple(sh))["cls"].to_numpy() != ref for sh in shifts])
    three = p["has106"].to_numpy()
    zp_mc = {"n_draws": N_ZP_DRAWS, "correlation_of_colour_shifts": float(np.corrcoef(shifts.T)[0, 1]),
             "sd_of_colour_shifts": [float(v) for v in shifts.std(axis=0)],
             "n_changed_class_p16_p50_p84": [float(v) for v in np.percentile(flips.sum(axis=1), [16, 50, 84])],
             "n_three_band_changed_in_over_5_percent_of_draws": int((flips.mean(axis=0)[three] > 0.05).sum())}

    # 2. stellar, young and member fits
    fit = refit(p, cand["ra"].to_numpy(), cand["dec"].to_numpy(), cand["tile"].to_numpy(), zp, iso)
    cal = published_classifier(p, zp["colour_shifts"]["control_field"])

    # 3. the same code on modelled background sources and on spectroscopic brown dwarfs
    fw = pd.read_parquet(FORWARD_PASSES)
    fw = fw[fw["adopted"] > 0].reset_index(drop=True)
    from scipy.spatial import cKDTree
    ok = np.isfinite(master["lim3_F106"].to_numpy())
    cosd = np.cos(np.deg2rad(-5.39))
    tree = cKDTree(np.column_stack([master.loc[ok, "ra"] * cosd, master.loc[ok, "dec"]]))
    _, j = tree.query(np.column_stack([fw["rec_ra"] * cosd, fw["rec_dec"]]), k=5)
    fw["lim3_F106"] = np.median(master.loc[ok, "lim3_F106"].to_numpy()[j], axis=1)       # local depth where F106 is undetected
    pf = photometry_frame(fw, "rec_")
    w = fw["adopted"].to_numpy()
    f_cls, f_fit = published_classifier(pf), refit(pf, fw["rec_ra"].to_numpy(), fw["rec_dec"].to_numpy(), fw["rec_tile"].to_numpy(), zp, iso)

    bd = pd.read_csv(TABLE_DIR / "phase6_honaker26_inflight_validation.csv")
    b = bd[["source_id", "sample", "spt_str", "spt_num", "av_used", "has_disk_irex"]].merge(master, on="source_id", how="left")
    pb = photometry_frame(b)
    b_cls, b_fit = published_classifier(pb), refit(pb, b["ra"].to_numpy(), b["dec"].to_numpy(), b["tile"].to_numpy(), zp, iso)

    # 4. luminosities and masses
    k213 = _ratios()[2]
    m_native, m_cal = base["M_F213_0"].to_numpy(), cal["M_F213_0"].to_numpy() - zp["band_native_minus_true"]["F213"]
    tab = pub[["source_id", "tile", "ra", "dec", "mag_F106", "mag_F158", "mag_F213", "lit_class", "honaker_class"]].copy()
    tab["photometry_verified"] = good
    tab["A_V_map"] = p["av_map"]
    tab["published_fit_spt"], tab["published_fit_spt_lo68"], tab["published_fit_spt_hi68"] = base["spt"], base["spt_lo68"], base["spt_hi68"]
    tab["class_calibrated_zp"] = cal["cls"]
    tab["class_stable_all_variants"] = stable
    tab["M_F213_0_native"], tab["M_F213_0_calibrated"] = m_native, m_cal
    tab = pd.concat([tab, fit], axis=1)
    tab.to_csv(TABLE_DIR / "phase12_refit_142.csv", index=False, float_format="%.4f")

    has = p["has106"].to_numpy()
    edge = ((base["spt"] <= 6.55) | (base["spt"] >= 16.45)).to_numpy()
    width = (base["spt_hi68"] - base["spt_lo68"]).to_numpy()
    cut = 11.2
    rng = lambda x: [float(np.percentile(x, q)) for q in (0, 16, 50, 84, 100)]  # noqa: E731
    out = {
        "zero_points": zp, "map_relative_scatter_of_single_stars": scatter,
        "published_classes_reproduced": int(same.sum()), "published_classes": counts(base["cls"], CLASSES), "published_classes_validated": counts(base["cls"][good], CLASSES),
        "calibration_monte_carlo": zp_mc, "variants": variants, "migrations": migr, "n_class_unchanged_in_all_variants": int(stable.sum()),
        "n_three_band_unchanged_in_all_variants": int((stable & has).sum()), "n_three_band": int(has.sum()),
        "young_fit": {"n_three_band": int(has.sum()), "n_at_grid_edge": int((edge & has).sum()),
                      "median_width_68pct_interval_subtypes": float(np.median(width[has])), "n_interval_wider_than_5_subtypes": int((width[has] > 5).sum())},
        "interpretation_142": counts(fit["interpretation"], INTERP), "interpretation_verified": counts(fit["interpretation"][good], INTERP),
        "interpretation_validated_three_band": counts(fit["interpretation"][good & has], INTERP),
        "interpretation_validated_f106_dropouts": counts(fit["interpretation"][good & ~has], INTERP),
        "member_only_source_ids_validated": [int(s) for s in tab.loc[good & (fit["interpretation"] == "member_only").to_numpy(), "source_id"]],
        "background_model": {
            "n_simulated_sources": int(len(fw)), "published_class_fractions": weighted(f_cls["cls"], w, CLASSES),
            "observed_class_fractions_validated": {k: v / int(good.sum()) for k, v in counts(base["cls"][good], CLASSES).items()},
            "expected_counts_in_validated_area": {k: v * float(w.sum()) for k, v in weighted(f_cls["cls"], w, CLASSES).items()},
            "interpretation_fractions": weighted(f_fit["interpretation"], w, INTERP),
            "fraction_in_either_young_class_or_f106_dropout": float(w[f_cls["cls"].isin(["Young_L0_L6_PMO", "Young_M7_M9_BD", "F106_Dropout_Red_PMO"])].sum() / w.sum())},
        "extinction_needed_by_a_star": {"tolerance": TOLERANCE, "verified_dropouts": column_use(fit[good].reset_index(drop=True), np.ones(int(good.sum()))), "background_model": column_use(f_fit, w)},
        "spectroscopic_brown_dwarfs": {
            "n": int(len(b)), "published_classes": counts(b_cls["cls"], CLASSES), "interpretation": counts(b_fit["interpretation"], INTERP),
            "accepted_by_member_fit": int((b_fit["member_chi2_best_1_3Myr"] < P95_1DOF).sum()),
            "median_abs_error_published_fit_spt": float(np.median(np.abs(b_cls["spt"] - b["spt_num"]))), "robust_sd_error_published_fit_spt": float(1.4826 * np.median(np.abs((b_cls["spt"] - b["spt_num"]) - np.median(b_cls["spt"] - b["spt_num"])))),
            "correlation_fitted_vs_true_spt": float(np.corrcoef(b_cls["spt"], b["spt_num"])[0, 1])},
        "luminosity": {
            "M_F213_0_native_percentiles_0_16_50_84_100": rng(m_native), "M_F213_0_calibrated_percentiles_0_16_50_84_100": rng(m_cal),
            "n_fainter_than_11p2_native": int((m_native >= cut).sum()), "n_fainter_than_11p2_calibrated": int((m_cal >= cut).sum()),
            "n_fainter_than_11p2_calibrated_validated": int((m_cal[good] >= cut).sum()), "A_F213_over_AV": k213,
            "note": "M_F213_0 uses the extinction of the published young-track fit; it is a luminosity only if the source lies at the cluster distance"},
        "mass_if_member_mjup": {f"{a:g} Myr": rng(fit.loc[(fit[f'member_chi2_{a:g}Myr'] < P95_1DOF), f"member_mass_{a:g}Myr"]) + [int((fit[f"member_chi2_{a:g}Myr"] < P95_1DOF).sum())] for a in AGES},
        "published_type_vs_luminosity": {
            "note": "effective temperature of a cluster member with the source's M_F213_0 (calibrated) at 1 and 3 Myr, for the sources published as M7-M9",
            "n": int((base["cls"] == "Young_M7_M9_BD").sum())},
    }
    # is the mix of classes that of background sources?  Chi-square against the simulated shares, probability by resampling them
    share = np.array([out["background_model"]["published_class_fractions"][k] for k in CLASSES])
    n_cls = np.array([counts(base["cls"][good], CLASSES)[k] for k in CLASSES])
    chi = lambda x: ((x - n_cls.sum() * share) ** 2 / (n_cls.sum() * share)).sum(axis=-1)  # noqa: E731
    trial = np.random.default_rng(5).multinomial(int(n_cls.sum()), share / share.sum(), size=20000)
    out["background_model"]["class_mix_chi2"], out["background_model"]["class_mix_p"] = float(chi(n_cls)), float((chi(trial) >= chi(n_cls)).mean())
    for a in (1.0, 3.0):
        g = iso[(a, "ATMO 2020 CEQ")]
        o = np.argsort(g["F213"])
        te = np.interp(m_cal[(base["cls"] == "Young_M7_M9_BD").to_numpy()], g["F213"][o], g["teff"][o])
        out["published_type_vs_luminosity"][f"teff_implied_{a:g}Myr_p16_p50_p84"] = [float(v) for v in np.percentile(te, [16, 50, 84])]
    (TABLE_DIR / "phase12_refit_summary.json").write_text(json.dumps(out, indent=1, default=float))

    print(f"[12] published classes reproduced {int(same.sum())}/142 | verified photometry {int(good.sum())} | map scatter {scatter:.2f} x A_V")
    for k, v in variants.items():
        print(f"  {k:38s} {v['classes_142']}  changed {v['n_changed_class']}")
    print("  calibration Monte Carlo:", zp_mc)
    print("  unchanged in every variant:", out["n_class_unchanged_in_all_variants"], "| three-band only:", out["n_three_band_unchanged_in_all_variants"], "of", out["n_three_band"])
    print("  young fit:", out["young_fit"])
    print("  interpretation 142 / 86:", out["interpretation_142"], out["interpretation_verified"])
    print("  background model class fractions:", {k: round(v, 3) for k, v in out["background_model"]["published_class_fractions"].items()})
    print("  observed (verified) fractions:   ", {k: round(v, 3) for k, v in out["background_model"]["observed_class_fractions_validated"].items()})
    print("  background model interpretation:", {k: round(v, 3) for k, v in out["background_model"]["interpretation_fractions"].items()})
    print("  extinction needed by a star:", out["extinction_needed_by_a_star"])
    print("  spectroscopic BDs:", out["spectroscopic_brown_dwarfs"])
    print("  luminosity:", out["luminosity"])
    print("  masses if member [min,16,50,84,max,n]:", {k: [round(x, 1) for x in v] for k, v in out["mass_if_member_mjup"].items()})
    print("  implied Teff of published M7-M9:", out["published_type_vs_luminosity"])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
