#!/usr/bin/env python3
"""Shared code for the control-field and mosaic tests of the Carina / NGC 3324 study (scripts 06 to 10).

The published selection (scripts 01 and 03) is applied to other skycells and to images with injected sources.  Two rules:

* The photometry and matching functions are those of scripts 01 and 03, imported from disk.  Their ``main`` functions
  hold the remaining steps inline; ``build_catalog``, ``broad_net`` and ``select`` repeat them without changes.
* Every constant that the scripts derive from the core field (reddening slopes, aperture corrections, colour loci) is frozen
  to its published value, because a control field has to be judged by the cuts of the core and not by its own.

Run this file to check that the code returns the published 92,620 sources and 239 young-star candidates.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from config import AB_ZP_NJY, DERIVED_DIR, FILTERS, NARROW_7_FILTERS, NJY_PER_MJYSR_PX, REANALYSIS_DIR, TABLE_DIR, TILES, get_l3_path

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
MASTER_PATH = DERIVED_DIR / "carina_ngc3324_master_8band.parquet"
NIR5 = ["F106", "F129", "F158", "F184", "F213"]
DEC_REF = -58.592
COSD = float(np.cos(np.deg2rad(DEC_REF)))
_PHASES: dict = {}


def phase(stem: str):
    """Import one of the numbered scripts as a module."""
    if stem not in _PHASES:
        spec = importlib.util.spec_from_file_location("carina_phase_" + stem.split("_")[0], HERE / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PHASES[stem] = mod
    return _PHASES[stem]


def plane(ra, dec) -> np.ndarray:
    """Offsets in arcsec used for matching (as in script 01)."""
    return np.column_stack([np.asarray(ra, float) * COSD * 3600.0, np.asarray(dec, float) * 3600.0])


# ----------------------------------------------------------------------------------------------------------
# Published constants
# ----------------------------------------------------------------------------------------------------------
def masks_from_catalog(df: pd.DataFrame) -> dict:
    """Foreground and external young-star flags of script 03."""
    fg = df["gaia_matched"] & (df["gaia_parallax"] > 0.65) & (df["gaia_parallax"] / df["gaia_parallax_err"].clip(lower=0.01) > 3.0)
    wise = df["wise_matched"] & ((df["wise_W1"] - df["wise_W2"]) >= 0.40) & (df["wise_W1"] < 14.5)
    return {"fg": fg, "wise": wise, "simbad": df["simbad_otype"].isin(["Y*O", "Y*?"])}


def l4_q(df: pd.DataFrame, s: dict) -> tuple[np.ndarray, np.ndarray]:
    m = {f: df[f"mag_{f}"].to_numpy(dtype=np.float64) for f in ("F129", "F158", "F184", "F213")}
    return (m["F129"] - m["F158"]) - s["jhk"] * (m["F158"] - m["F213"]), (m["F158"] - m["F184"]) - s["h18k"] * (m["F184"] - m["F213"])


def frozen() -> dict:
    p2 = json.loads((TABLE_DIR / "phase2_carina_extinction_and_nicer.json").read_text())["global_slopes"]
    g = {k: p2[f"E({k})/E(F129-F213)"]["slope"] for k in ("F129-F158", "F158-F184", "F184-F213")}
    s = {"jhk": g["F129-F158"] / (g["F158-F184"] + g["F184-F213"]), "h18k": g["F158-F184"] / g["F184-F213"]}
    p3 = json.loads((TABLE_DIR / "phase3_carina_yso_and_triggered_sf.json").read_text())
    df = pd.read_parquet(MASTER_PATH)
    k = masks_from_catalog(df)
    loc = df["is_clean_star"] & ~k["fg"] & ~k["simbad"] & ~k["wise"] & df["mag_F213"].between(18.0, 21.8) & (df["snr_F129"] >= 15) & (df["snr_F184"] >= 15)
    qj, qh = l4_q(df, s)
    return {"slope": s, "apcor": p3["l3_local_annulus_apcor"], "l4_med": (float(np.nanmedian(qj[loc])), float(np.nanmedian(qh[loc]))), "locus": p3["l3_control_locus"]}


# ----------------------------------------------------------------------------------------------------------
# Catalogue (script 01, steps 1, 2, 4 and 6)
# ----------------------------------------------------------------------------------------------------------
def build_catalog(tiles: list[str], gaia: pd.DataFrame, bright: np.ndarray | None = None) -> pd.DataFrame:
    """F213-anchored catalogue of ``tiles``.  ``bright`` may add positions (ra, dec) of stars whose halo is avoided."""
    p1 = phase("01_build_8band_master_catalog")
    gq = gaia[gaia["phot_g_mean_mag"].between(15.5, 19.5) & (gaia["ruwe"].fillna(1.0) < 1.4)].reset_index(drop=True)
    g_ra, g_dec = gq["ra_2026"].to_numpy(), gq["dec_2026"].to_numpy()
    sc = SkyCoord(g_ra * u.deg, g_dec * u.deg)
    aligned = {f: [p1.gaia_shift_catalog(p1.load_l4_clean(t, f), sc, g_ra, g_dec)[0] for t in tiles] for f in FILTERS}
    anchor = p1.deduplicate_anchor(aligned["F213"], rad_arcsec=0.18)
    df = pd.DataFrame({"source_id": np.arange(1, len(anchor) + 1, dtype=np.int64), "tile": anchor["tile"].astype(str), "ra": anchor["ra_corr"].to_numpy(np.float64),
                       "dec": anchor["dec_corr"].to_numpy(np.float64), "mag_F213": anchor["mag"].to_numpy(np.float32), "snr_F213": anchor["snr"].to_numpy(np.float32),
                       "fwhm_F213": anchor["fwhm"].to_numpy(np.float32), "ellip_F213": anchor["ellipticity"].to_numpy(np.float32),
                       "is_ext_F213": anchor["is_extended"].astype(bool).to_numpy(), "aper_fb_F213": anchor["used_aper_fallback"].astype(bool).to_numpy()})
    xy = plane(df["ra"], df["dec"])
    for f in [f for f in FILTERS if f != "F213"]:
        cand = p1.deduplicate_anchor(aligned[f], rad_arcsec=0.18)
        d, i = cKDTree(plane(cand["ra_corr"], cand["dec_corr"])).query(xy, k=1, distance_upper_bound=0.18)
        hit = np.isfinite(d) & (i < len(cand))
        i = np.where(hit, i, 0)
        for a, b in (("mag", "mag"), ("snr", "snr")):
            df[f"{a}_{f}"] = np.where(hit, cand[b].to_numpy(np.float32)[i], np.nan).astype(np.float32)
    d, i = cKDTree(plane(gaia["ra_2026"], gaia["dec_2026"])).query(xy, k=1, distance_upper_bound=0.25)
    hit = np.isfinite(d) & (i < len(gaia))
    i = np.where(hit, i, 0)
    df["gaia_matched"] = hit
    for c in ("phot_g_mean_mag", "parallax", "parallax_err"):
        df[f"gaia_{c}"] = np.where(hit, gaia[c].to_numpy(np.float32)[i], np.nan).astype(np.float32)
    is_bright = ((df["gaia_phot_g_mean_mag"] < 12.5) | (df["mag_F213"] < 13.5)).to_numpy()
    gb = gaia[gaia["phot_g_mean_mag"] < 12.5]
    stars = [xy[is_bright], plane(gb["ra_2026"], gb["dec_2026"])] + ([plane(*bright)] if bright is not None else [])
    d2, _ = cKDTree(np.vstack(stars)).query(xy, k=2)
    df["dist_bright_star_as"] = np.where(d2[:, 0] < 0.3, d2[:, 1], d2[:, 0]).astype(np.float32)
    df["is_clean_star"] = ((~df["is_ext_F213"]) & (df["ellip_F213"].fillna(0) < 0.35) & (df["fwhm_F213"].fillna(0.33) < 0.55) & (df["snr_F213"] >= 5.0) & (~df["aper_fb_F213"])
                           & ((df["dist_bright_star_as"] >= 4.0) | (df["mag_F213"] < 17.5)))
    for c, v in (("wise_matched", False), ("wise_W1", np.nan), ("wise_W2", np.nan), ("simbad_otype", "")):
        df[c] = v
    return df


# ----------------------------------------------------------------------------------------------------------
# Photometry and selection (script 03)
# ----------------------------------------------------------------------------------------------------------
def l3_photometry(cat: pd.DataFrame, tiles: list[str], filters: list[str] = NIR5) -> pd.DataFrame:
    """Local-annulus photometry of script 03 on the coadds of ``tiles``; adds l3m_, l3e_, l3s_ and calibrated l3c_ columns."""
    p3 = phase("03_yso_census_and_triggered_sf")
    old, p3.TILES = p3.TILES, list(tiles)
    try:
        out = p3.extract_local_l3_photometry(cat, filters, r_ap=3.5, r_bg_in=8.0, r_bg_out=12.0)
    finally:
        p3.TILES = old
    return out


def broad_net(df: pd.DataFrame, fz: dict) -> np.ndarray:
    """The wide preselection on the official L4 photometry, whose members are re-measured on the images."""
    k, s = masks_from_catalog(df), fz["slope"]
    qj, qh = l4_q(df, s)
    exj, exh = -(qj - fz["l4_med"][0]) / s["jhk"], -(qh - fz["l4_med"][1]) / s["h18k"]
    morph = (~df["is_ext_F213"]) & (df["ellip_F213"].fillna(0) < 0.35) & (df["fwhm_F213"].fillna(0.35) < 0.58) & ((df["dist_bright_star_as"] >= 4.0) | (df["mag_F213"] < 17.5))
    red = (df["mag_F158"] - df["mag_F213"]).to_numpy(np.float64)
    return (morph & ~k["fg"] & (df["snr_F213"] >= 10.0) & (df["snr_F184"] >= 8.0) & (df["snr_F158"] >= 8.0)
            & ((exj >= 0.14) | (exh >= 0.14) | (red >= 1.35) | k["simbad"] | k["wise"])).to_numpy()


def colours(sub: pd.DataFrame, fz: dict) -> pd.DataFrame:
    """Calibrated magnitudes, colour excesses and their significance."""
    s, L = fz["slope"], fz["locus"]
    m = {f: sub[f"l3m_{f}"].to_numpy(np.float64) + fz["apcor"][f] for f in NIR5}
    m = {f: v.astype(np.float32).astype(np.float64) for f, v in m.items()}
    e = {f: sub[f"l3e_{f}"].to_numpy(np.float64) for f in NIR5}
    sj, sh = s["jhk"], s["h18k"]
    qj, qh = (m["F129"] - m["F158"]) - sj * (m["F158"] - m["F213"]), (m["F158"] - m["F184"]) - sh * (m["F184"] - m["F213"])
    sigj = np.sqrt(e["F129"] ** 2 + (1 + sj) ** 2 * e["F158"] ** 2 + sj ** 2 * e["F213"] ** 2)
    sigh = np.sqrt(e["F158"] ** 2 + (1 + sh) ** 2 * e["F184"] ** 2 + sh ** 2 * e["F213"] ** 2)
    out = pd.DataFrame({f"l3c_{f}": v for f, v in m.items()}, index=sub.index)
    out["ex_jhk"], out["z_jhk"] = -(qj - L["q_jhk_med"]) / sj, -(qj - L["q_jhk_med"]) / np.hypot(sigj, L["q_jhk_mad"])
    out["ex_h18k"], out["z_h18k"] = -(qh - L["q_h18k_med"]) / sh, -(qh - L["q_h18k_med"]) / np.hypot(sigh, L["q_h18k_mad"])
    return out


def select(sub: pd.DataFrame, fz: dict, sign: int = 1) -> pd.DataFrame:
    """Tier 1 and Tier 2 cuts and the Class I / II split.  ``sign=-1`` mirrors the excess (too little instead of too much F213 light)."""
    c = colours(sub, fz)
    red, blue, h18 = c["l3c_F158"] - c["l3c_F213"], c["l3c_F129"] - c["l3c_F158"], c["l3c_F158"] - c["l3c_F184"]
    base = ((sub["l3s_F158"] >= 10.0) & (sub["l3s_F184"] >= 10.0) & (sub["l3s_F213"] >= 12.0) & (c["l3c_F213"] >= 13.5) & (np.abs(c["l3c_F213"] - sub["mag_F213"]) < 0.45))
    exj, zj, exh, zh = (sign * c[k] for k in ("ex_jhk", "z_jhk", "ex_h18k", "z_h18k"))
    good129 = sub["l3s_F129"] >= 8.0
    if sign > 0:
        t1 = base & good129 & np.isfinite(exj) & np.isfinite(exh) & (exj >= 0.28) & (zj >= 3.8) & (exh >= -0.05) & (red >= 0.35) & (blue >= -0.15)
        t2 = base & ~t1 & np.isfinite(exh) & (exh >= 0.28) & (zh >= 3.8) & (red >= 1.20) & (h18 >= 0.20) & ((sub["l3s_F129"] < 5.0) | ~np.isfinite(exj) | (exj >= 0.15))
    else:
        t1 = base & good129 & np.isfinite(exj) & np.isfinite(exh) & (exj >= 0.28) & (zj >= 3.8) & (exh >= -0.05)
        t2 = pd.Series(False, index=sub.index)
    yso = t1 | t2
    nodet = sub["mag_F062"].isna() & sub["mag_F087"].isna()
    c1 = yso & ((red >= 1.25) | (np.nan_to_num(c["ex_jhk"], nan=0.0) >= 0.60) | (t2 & nodet))
    c["tier"] = np.where(t1, 1, np.where(t2, 2, 0))
    c["yso"], c["class1"], c["class2"] = yso, c1, yso & ~c1
    return c


# ----------------------------------------------------------------------------------------------------------
# Image diagnostics
# ----------------------------------------------------------------------------------------------------------
STAMP = 13
_YY, _XX = np.mgrid[-STAMP:STAMP + 1, -STAMP:STAMP + 1]


def image_diagnostics(cat: pd.DataFrame, tile: str, filt: str) -> pd.DataFrame:
    """Zone of constant input images, light within 2 and 5 px, centroid, and sky noise of every source on one coadd."""
    import asdf

    with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
        r = af["roman"]
        img, ctx, wcs = np.asarray(r["data"], np.float32), np.asarray(r["context"])[0], r["meta"]["wcs"]
    x, y = wcs.world_to_pixel_values(cat["ra"].to_numpy(), cat["dec"].to_numpy())
    ix, iy = np.round(x).astype(int), np.round(y).astype(int)
    ok = (ix > STAMP) & (iy > STAMP) & (ix < img.shape[1] - STAMP - 1) & (iy < img.shape[0] - STAMP - 1)
    out = {k: np.full(len(cat), np.nan, np.float32) for k in ("f2", "f5", "dx", "dy", "sig")}
    zone = np.zeros(len(cat), np.uint32)
    zone[ok] = ctx[iy[ok], ix[ok]]
    idx = np.where(ok)[0]
    for s in range(0, len(idx), 4000):
        k = idx[s:s + 4000]
        st = img[iy[k][:, None, None] + _YY[None], ix[k][:, None, None] + _XX[None]].astype(np.float64)
        rr = np.hypot(_XX[None] - (x[k] - ix[k])[:, None, None], _YY[None] - (y[k] - iy[k])[:, None, None])
        an = np.where((rr >= 8) & (rr <= 12), st, np.nan)
        sky = np.nanmedian(an, axis=(1, 2))
        out["sig"][k] = 1.4826 * np.nanmedian(np.abs(an - sky[:, None, None]), axis=(1, 2))
        d = st - sky[:, None, None]
        for name, rad in (("f2", 2.0), ("f5", 5.0)):
            m = np.clip(rad + 0.5 - rr, 0, 1)
            v = np.nansum(np.nan_to_num(d) * m, axis=(1, 2))
            v[((~np.isfinite(d)) & (m > 0)).sum(axis=(1, 2)) > 2] = np.nan
            out[name][k] = v
        g = np.exp(-0.5 * (rr / 1.5) ** 2) * np.clip(np.nan_to_num(d), 0, None) * (rr < 3.5)
        t = g.sum(axis=(1, 2))
        t[t <= 0] = np.nan
        out["dx"][k] = (g * _XX[None]).sum(axis=(1, 2)) / t - (x[k] - ix[k])
        out["dy"][k] = (g * _YY[None]).sum(axis=(1, 2)) / t - (y[k] - iy[k])
    d = pd.DataFrame({f"{k}_{filt}": v for k, v in out.items()}, index=cat.index)
    d[f"zone_{filt}"] = zone
    return d


def all_diagnostics(cat: pd.DataFrame, tiles: list[str]) -> pd.DataFrame:
    return pd.concat([pd.concat([image_diagnostics(cat[cat["tile"] == t], t, f) for f in NARROW_7_FILTERS], axis=1) for t in tiles]).loc[cat.index]


# ----------------------------------------------------------------------------------------------------------
# Dust trend and quality flags (scripts 07 to 10)
# ----------------------------------------------------------------------------------------------------------
TREND_EDGES = np.array([-0.4, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.35, 1.6, 2.0])
TREND_SLOPE = 0.18                # mag per mag beyond the last bin; reddened giants give 0.15 (F99) to 0.20 (G23), script 07
TREND_SLOPE_H18K = 0.03           # the same for the second index (0.01 to 0.05)
EXTENDED, CORE_MAX = -2.5, 0.08   # limits of the profile check: in sigma, and as a difference of the light within 2 px / 5 px


def trend(sel: pd.DataFrame, index: str, use: np.ndarray, clip: float, n_min: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Centre of the ordinary sources in an excess index against F158 - F213."""
    red, x, y = sel["l3c_F158"] - sel["l3c_F213"], [], []
    for a, b in zip(TREND_EDGES[:-1], TREND_EDGES[1:]):
        k = use & red.between(a, b) & sel["l3c_F213"].between(17, 23.5)
        if k.sum() < n_min:
            continue
        v = sel.loc[k, index]
        for _ in range(4):
            v = v[(v - v.median()).abs() < clip]
        x.append(red[k].median())
        y.append(v.median())
    return np.array(x), np.array(y)


def sharpness(sel: pd.DataFrame, filt: str, ordinary: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Share of the light within 2 px against that of ordinary stars of the same magnitude: difference, and in sigma (negative: extended)."""
    c, mag, z, diff = sel[f"f2_{filt}"] / sel[f"f5_{filt}"], sel[f"l3c_{filt}"], pd.Series(np.nan, index=sel.index), pd.Series(np.nan, index=sel.index)
    for a in np.arange(13.0, 27.0, 0.5):
        q = (mag >= a) & (mag < a + 0.5)
        r = c[q & ordinary].dropna()
        if len(r) > 40:
            p = np.percentile(r, [16, 50, 84])
            diff[q] = c[q] - p[1]
            z[q] = diff[q] / np.where(c[q] < p[1], p[1] - p[0], p[2] - p[1])
    return diff, z


def assess(sel: pd.DataFrame, diag: pd.DataFrame, trends: tuple | None = None) -> pd.DataFrame:
    """Adds to the output of ``select``: distance from the dust trend in both indices, and the profile in four filters.

    ``trends`` gives the dust trends of another field.  The control field is judged with those of the core, because it has too few
    reddened stars for its own.
    """
    s = sel.join(diag)
    s["red"] = s["l3c_F158"] - s["l3c_F213"]
    s["three"] = (s["l3s_F158"] >= 10) & (s["l3s_F184"] >= 10) & (s["l3s_F213"] >= 12)
    s["four"] = s["three"] & (s["l3s_F129"] >= 8) & np.isfinite(s["ex_jhk"])
    x, y = trend(s, "ex_jhk", s["four"], 0.25) if trends is None else map(np.array, trends[0])
    s["trend_jhk"] = np.where(s["red"] <= x[-1], np.interp(s["red"], x, y), y[-1] + TREND_SLOPE * (s["red"] - x[-1]))
    s["above_jhk"] = s["ex_jhk"] - s["trend_jhk"]
    s["sigma_jhk"] = s["above_jhk"] / (s["ex_jhk"] / s["z_jhk"])
    xh, yh = trend(s, "ex_h18k", s["three"], 0.15) if trends is None else map(np.array, trends[1])
    s["above_h18k"] = s["ex_h18k"] - np.where(s["red"] <= xh[-1], np.interp(s["red"], xh, yh), yh[-1] + TREND_SLOPE_H18K * (s["red"] - xh[-1]))
    s["sigma_h18k"] = s["above_h18k"] / (s["ex_h18k"] / s["z_h18k"])
    ordinary = s["four"] & (s["above_jhk"].abs() < 0.2)
    for f in NIR5[1:]:
        s[f"core_{f}"], s[f"sharp_{f}"] = sharpness(s, f, ordinary)
    off = np.hypot(s["dx_F129"] - s.loc[ordinary, "dx_F129"].median(), s["dy_F129"] - s.loc[ordinary, "dy_F129"].median())
    s["f129_is_star"] = (s["sharp_F129"] > EXTENDED) & (off < 0.7)                # else the light comes from the nebula
    s["red3_is_star"] = np.all([(s[f"sharp_{f}"] > EXTENDED) | (s[f"core_{f}"] > -0.07) for f in NIR5[2:]], axis=0)       # less than about 10% foreign light
    s["extended"] = (s["sharp_F158"] < EXTENDED) & (s["sharp_F213"] < -2.0)
    s["bad_core"] = np.any([(s[f"core_{f}"] > CORE_MAX) & (s[f"sharp_{f}"] > 3) & (s[f"l3s_{f}"] > 50) for f in NIR5[1:]], axis=0)   # too much light in the central pixels
    s.attrs["trend_jhk"], s.attrs["trend_h18k"] = (x.tolist(), y.tolist()), (xh.tolist(), yh.tolist())
    return s


def self_test() -> None:
    """The published catalogue and the published 239 candidates."""
    fz = frozen()
    m = pd.read_parquet(MASTER_PATH)
    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_carina_core.parquet")
    hk = m[m["hawki_Ks"] < 11.0]
    cat = build_catalog(TILES, gaia, bright=(hk["ra"], hk["dec"]))
    same = {f: int((np.nan_to_num(cat[f"mag_{f}"], nan=-9) != np.nan_to_num(m[f"mag_{f}"], nan=-9)).sum()) for f in FILTERS} if len(cat) == len(m) else "different length"
    print(f"catalogue: {len(cat)} sources (published {len(m)}); magnitudes that differ: {same}; clean stars {int(cat['is_clean_star'].sum())} (published {int(m['is_clean_star'].sum())})")
    net = broad_net(m, fz)
    sub = l3_photometry(m.loc[net], TILES)
    c = select(sub, fz)
    got, pub = set(sub.loc[c["yso"], "source_id"]), set(m.loc[m["is_yso_cand"], "source_id"])
    c1 = set(sub.loc[c["class1"], "source_id"]) == set(m.loc[m["yso_class"] == "ClassI_Embedded", "source_id"])
    print(f"selection: wide net {int(net.sum())}; {len(got)} candidates, published {len(pub)}, in common {len(got & pub)}; same Class I list: {c1}")


if __name__ == "__main__":
    REANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(self_test())
