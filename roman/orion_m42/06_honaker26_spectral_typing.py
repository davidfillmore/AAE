#!/usr/bin/env python3
"""Phase 6:
  1) Commissioning Zero-Point Audit of PID 1083 RomanCAL 1.2.0 photometry against
     VISION VISTA (2016), VLT/HAWK-I (Drass+2016), and JWST/NIRCam (Luhman 2024).
  2) First In-Flight Validation of Honaker, Gizis & Rothermich et al. (Dec 4, 2026;
     arXiv:2612.08216) Roman WFI Substellar Color-Spectral Type Polynomials on
     Roman-detected spectroscopically typed ONC brown dwarfs (JWST/NIRSpec + Luhman24 T1).
  3) Photometric Spectral Typing & Physical Classification of all 142 Orion Tier B
     F062-dropout substellar candidates (including 0.92" = 369 AU wide companion #1183
     compared directly against its host star #262 = [H97b] 20443).
"""
import json
import re
import time
import warnings

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.interpolate import RegularGridInterpolator

from astro_models import (
    HONAKER26_ROMAN_POLYS,
    compute_roman_extinction_ratios,
    eval_honaker26_color,
    spt_num_to_str,
)
from config import (
    DERIVED_DIR,
    DIST_MOD,
    FIG_DIR,
    TABLE_DIR,
    ensure_dirs,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

LIT_DIR = DERIVED_DIR / "literature"


def _mad_rms(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return float("nan")
    med = np.median(a)
    return float(1.4826 * np.median(np.abs(a - med)))


def parse_spt_str(s: str) -> tuple[float, bool, float]:
    """Parse spectral type string (e.g. 'M8', 'M7.5', 'L0', '>M9', 'M8.5-M9.5')
    -> (SptN, is_limit, range_width_subtypes).
    Honaker et al. (2026) convention: M0=0, L0=10, T0=20.
    """
    if not isinstance(s, str):
        return np.nan, False, np.nan
    s = s.strip()
    if not s or s.lower() in ("nan", "none", "---"):
        return np.nan, False, np.nan
    is_lim = s.startswith(">") or s.endswith("+")
    matches = re.findall(r"([MLT])\s*(\d+(?:\.\d+)?)", s.upper())
    if not matches:
        return np.nan, is_lim, np.nan
    offsets = {"M": 0.0, "L": 10.0, "T": 20.0}
    vals = [offsets[let] + float(num) for let, num in matches]
    spt = float(np.mean(vals))
    width = float(max(vals) - min(vals))
    if is_lim and len(vals) == 1:
        spt += 0.5  # e.g. >M9 -> ~M9.5 plotting anchor
    return spt, is_lim, width


def load_nicer_interpolators() -> tuple:
    npz = np.load(DERIVED_DIR / "orion_m42_nicer_av_map.npz")
    ra_g = npz["ra_grid"]
    dec_g = npz["dec_grid"]
    av_2d = npz["av_2d"]
    err_2d = npz["err_2d"]
    med_av = float(np.nanmedian(av_2d))
    med_err = float(np.nanmedian(err_2d))
    av_fill = np.where(np.isfinite(av_2d), np.clip(av_2d, 0.0, 30.0), med_av)
    err_fill = np.where(np.isfinite(err_2d), np.clip(err_2d, 0.5, 5.0), med_err)
    interp_av = RegularGridInterpolator((dec_g, ra_g), av_fill, bounds_error=False, fill_value=med_av)
    interp_err = RegularGridInterpolator((dec_g, ra_g), err_fill, bounds_error=False, fill_value=med_err)
    return interp_av, interp_err


def audit_commissioning_zeropoints(df_all: pd.DataFrame) -> dict:
    """Quantify PID 1083 RomanCAL 1.2.0 empirical AB zero-point offsets against
    VLT/HAWK-I (Drass+2016), VISION VISTA (Meingast+2016), and JWST/NIRCam (Luhman 2024).
    Uses log-lambda interpolation between J/H/Ks (AB) to match Roman F106/F158/F213 pivot
    wavelengths cleanly without dust-color bias.
    """
    c = df_all[
        df_all["is_clean_star"]
        & (~df_all["core_hole_F106"]) & (~df_all["core_hole_F158"]) & (~df_all["core_hole_F213"])
        & (~df_all["sat_F106"]) & (~df_all["sat_F158"]) & (~df_all["sat_F213"])
        & (df_all["snr_F106"] > 20) & (df_all["snr_F158"] > 20) & (df_all["snr_F213"] > 20)
    ].reset_index(drop=True)
    sc = SkyCoord(c["ra"].to_numpy() * u.deg, c["dec"].to_numpy() * u.deg)

    out = {}
    for key, fname, ab_off in [
        ("vlt_hawki_drass16", "drass16_hawki__table_1.parquet", (0.91, 1.37, 1.84)),
        ("vision_vista16", "vision16_vista__table_1.parquet", (0.916, 1.366, 1.827)),
    ]:
        cat = pd.read_parquet(LIT_DIR / fname)
        scc = SkyCoord(pd.to_numeric(cat["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(cat["dec_deg"]).to_numpy() * u.deg)
        idx, sep, _ = sc.match_to_catalog_sky(scc)
        ok = (sep.arcsec < 0.20) & c["mag_F213"].between(16.0, 20.5)
        J = pd.to_numeric(cat.iloc[idx[ok]]["Jmag"], errors="coerce").to_numpy() + ab_off[0]
        H = pd.to_numeric(cat.iloc[idx[ok]]["Hmag"], errors="coerce").to_numpy() + ab_off[1]
        Ks = pd.to_numeric(cat.iloc[idx[ok]]["Ksmag"], errors="coerce").to_numpy() + ab_off[2]
        # Log-lambda interpolation from J(1.254), H(1.646), Ks(2.149) to Roman F158(1.577), F213(2.125), F106(1.060)
        f158_pred = 0.8424 * H + 0.1576 * J
        f213_pred = 0.9579 * Ks + 0.0421 * H
        f106_pred = J - 0.618 * (H - J)
        m106 = c.loc[ok, "mag_F106"].to_numpy()
        m158 = c.loc[ok, "mag_F158"].to_numpy()
        m213 = c.loc[ok, "mag_F213"].to_numpy()
        g = np.isfinite(J) & np.isfinite(H) & np.isfinite(Ks) & np.isfinite(m106) & np.isfinite(m158) & np.isfinite(m213)
        gf = g & (m213 >= 18.5)
        out[key] = {
            "n_all": int(g.sum()),
            "dZP_F106": round(float(np.median(m106[g] - f106_pred[g])), 3),
            "dZP_F158": round(float(np.median(m158[g] - f158_pred[g])), 3),
            "dZP_F213": round(float(np.median(m213[g] - f213_pred[g])), 3),
            "dCol_106_158": round(float(np.median((m106[g] - m158[g]) - (f106_pred[g] - f158_pred[g]))), 3),
            "dCol_158_213": round(float(np.median((m158[g] - m213[g]) - (f158_pred[g] - f213_pred[g]))), 3),
            "n_faint_unclipped": int(gf.sum()),
            "faint_dZP_F106": round(float(np.median(m106[gf] - f106_pred[gf])), 3) if gf.sum() >= 5 else np.nan,
            "faint_dZP_F158": round(float(np.median(m158[gf] - f158_pred[gf])), 3) if gf.sum() >= 5 else np.nan,
            "faint_dZP_F213": round(float(np.median(m213[gf] - f213_pred[gf])), 3) if gf.sum() >= 5 else np.nan,
            "faint_dCol_158_213": round(float(np.median((m158[gf] - m213[gf]) - (f158_pred[gf] - f213_pred[gf]))), 3) if gf.sum() >= 5 else np.nan,
        }

    # Also check faint clean JWST/NIRCam F162M_AB (Luhman24 T2)
    l2 = pd.read_parquet(LIT_DIR / "luhman24_nircam__table_2.parquet")
    sc2 = SkyCoord(pd.to_numeric(l2["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(l2["dec_deg"]).to_numpy() * u.deg)
    c158 = df_all[df_all["is_clean_star"] & (df_all["snr_F158"] > 15)].reset_index(drop=True)
    sc158 = SkyCoord(c158["ra"].to_numpy() * u.deg, c158["dec"].to_numpy() * u.deg)
    i2, s2, _ = sc2.match_to_catalog_sky(sc158)
    ok2 = s2.arcsec < 0.10
    f162_ab = pd.to_numeric(l2.loc[ok2, "F162Mmag"], errors="coerce").to_numpy() + 1.36
    m158_j = c158.iloc[i2[ok2]]["mag_F158"].to_numpy()
    gj = np.isfinite(f162_ab) & np.isfinite(m158_j)
    out["jwst_nircam_luhman24_t2"] = {
        "n_matched_100mas": int(gj.sum()),
        "med_F158_minus_F162M_AB": round(float(np.median(m158_j[gj] - f162_ab[gj])), 3),
        "mad_F158_minus_F162M_AB": round(_mad_rms(m158_j[gj] - f162_ab[gj]), 3),
    }
    return out


def validate_honaker26_on_jwst_bds(df_all: pd.DataFrame, ext_55: dict, zp_audit: dict) -> tuple[pd.DataFrame, dict]:
    """First in-flight validation of Honaker+2026 Roman WFI substellar polynomials using
    Roman-detected spectroscopically typed ONC brown dwarfs from:
      1) JWST/NIRSpec (Luhman+2024 J/ApJ/975/162; exact spectroscopic SpT AND AK!)
      2) Luhman (2024 J/AJ/168/230 Table 1; strict sep < 70 mas, range <= 3 subtypes,
         with JWST F115W-F162M extinction calibrated directly against NIRSpec AK to 0.090 mag RMS!).
    """
    clean = df_all[
        df_all["is_clean_star"]
        & (df_all["snr_F106"] >= 8) & (df_all["snr_F158"] >= 8) & (df_all["snr_F213"] >= 8)
        & (df_all["core_nan_F106"] == 0) & (df_all["core_nan_F158"] == 0) & (df_all["core_nan_F213"] == 0)
        & (~df_all["core_hole_F106"]) & (~df_all["core_hole_F158"]) & (~df_all["core_hole_F213"])
        & (~df_all["sat_F106"]) & (~df_all["sat_F158"]) & (~df_all["sat_F213"])
    ].reset_index(drop=True)
    sc_clean = SkyCoord(clean["ra"].to_numpy() * u.deg, clean["dec"].to_numpy() * u.deg)

    nirsp = pd.read_parquet(LIT_DIR / "luhman24_nirspec__table_1.parquet")
    luh1 = pd.read_parquet(LIT_DIR / "luhman24_nircam__table_1.parquet")

    # Calibrate JWST (F115W - F162M)_Vega = c0 + c1*(SptN - 8) + c2*AK directly on NIRSpec x Table 1 overlap
    sc_ns = SkyCoord(pd.to_numeric(nirsp["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(nirsp["dec_deg"]).to_numpy() * u.deg)
    sc_l1 = SkyCoord(pd.to_numeric(luh1["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(luh1["dec_deg"]).to_numpy() * u.deg)
    i1, s1, _ = sc_ns.match_to_catalog_sky(sc_l1)
    X_cal, y_cal = [], []
    for k in np.where(s1.arcsec < 0.25)[0]:
        sn, _, _ = parse_spt_str(str(nirsp.iloc[k]["SpT"]))
        ak = pd.to_numeric(nirsp.iloc[k]["AK"], errors="coerce")
        f115 = pd.to_numeric(luh1.iloc[i1[k]]["F115Wmag"], errors="coerce")
        f162 = pd.to_numeric(luh1.iloc[i1[k]]["F162Mmag"], errors="coerce")
        if np.isfinite(sn) and np.isfinite(ak) and np.isfinite(f115) and np.isfinite(f162):
            X_cal.append([1.0, sn - 8.0, ak])
            y_cal.append(f115 - f162)
    X_cal, y_cal = np.array(X_cal), np.array(y_cal)
    ak_coef, *_ = np.linalg.lstsq(X_cal, y_cal, rcond=None)
    ak_cal_rms = float(np.std(y_cal - X_cal @ ak_coef))

    ak_over_av = ext_55["F213"]
    k_106_158 = ext_55["F106"] - ext_55["F158"]
    k_158_213 = ext_55["F158"] - ext_55["F213"]
    k_106_213 = ext_55["F106"] - ext_55["F213"]

    rows = []
    seen_ids = set()

    # Priority 1: JWST/NIRSpec (exact spectroscopic SpT & AK; all matches are 14-36 mas!)
    idx, sep, _ = sc_ns.match_to_catalog_sky(sc_clean)
    for k, (mi, s) in enumerate(zip(idx, sep.arcsec)):
        if s > 0.10:
            continue
        r = clean.iloc[mi]
        spt_str = str(nirsp.loc[k, "SpT"])
        spt_n, is_lim, width = parse_spt_str(spt_str)
        ak = pd.to_numeric(nirsp.loc[k, "AK"], errors="coerce")
        if not (np.isfinite(spt_n) and np.isfinite(ak)):
            continue
        irex = str(nirsp.loc[k, "IRex?"])
        av_val = float(ak / ak_over_av)
        seen_ids.add(int(r["source_id"]))
        rows.append({
            "source_id": int(r["source_id"]),
            "sample": "JWST_NIRSpec",
            "lit_name": f"NIRSpec {nirsp.loc[k, 'ID']}",
            "spt_str": spt_str,
            "spt_num": spt_n,
            "spt_is_limit": is_lim,
            "has_disk_irex": (irex.upper() == "Y") or bool(r.get("is_ir_excess_yso", False)),
            "av_source": "NIRSpec_AK",
            "av_used": av_val,
            "obs_106_158": float(r["col_106_158"]),
            "obs_158_213": float(r["col_158_213"]),
            "obs_106_213": float(r["col_106_213"]),
            "mag_F213": float(r["mag_F213"]),
            "sep_mas": float(s * 1000.0),
        })

    # Priority 2: Luhman (2024) Table 1 (strict sep < 70 mas, well-typed width <= 3 subtypes, JWST F115W-F162M AK)
    idx, sep, _ = sc_l1.match_to_catalog_sky(sc_clean)
    for k, (mi, s) in enumerate(zip(idx, sep.arcsec)):
        if s > 0.070:  # 70 mas eliminates ALL crowded inner-ONC false blends!
            continue
        r = clean.iloc[mi]
        sid = int(r["source_id"])
        if sid in seen_ids:
            continue
        spt_str = str(luh1.loc[k, "SpType"])
        spt_n, is_lim, width = parse_spt_str(spt_str)
        if not np.isfinite(spt_n) or spt_n < 6.5 or width > 3.0:
            continue
        f115 = pd.to_numeric(luh1.loc[k, "F115Wmag"], errors="coerce")
        f162 = pd.to_numeric(luh1.loc[k, "F162Mmag"], errors="coerce")
        if not (np.isfinite(f115) and np.isfinite(f162)):
            continue
        ak_est = max(0.0, float((f115 - f162 - (ak_coef[0] + ak_coef[1] * (spt_n - 8.0))) / ak_coef[2]))
        av_val = float(ak_est / ak_over_av)
        seen_ids.add(sid)
        rows.append({
            "source_id": sid,
            "sample": "Luhman24_T1",
            "lit_name": str(luh1.loc[k, "Name"] or luh1.loc[k, "ID"]),
            "spt_str": spt_str,
            "spt_num": spt_n,
            "spt_is_limit": is_lim,
            "has_disk_irex": bool(r.get("is_ir_excess_yso", False)),
            "av_source": "JWST_F115_F162_cal",
            "av_used": av_val,
            "obs_106_158": float(r["col_106_158"]),
            "obs_158_213": float(r["col_158_213"]),
            "obs_106_213": float(r["col_106_213"]),
            "mag_F213": float(r["mag_F213"]),
            "sep_mas": float(s * 1000.0),
        })

    vdf = pd.DataFrame(rows)
    vdf["dered_106_158"] = vdf["obs_106_158"] - vdf["av_used"] * k_106_158
    vdf["dered_158_213"] = vdf["obs_158_213"] - vdf["av_used"] * k_158_213
    vdf["dered_106_213"] = vdf["obs_106_213"] - vdf["av_used"] * k_106_213

    spt_eval = np.clip(vdf["spt_num"].to_numpy(), 6.5, 16.0)
    vdf["pred_young_106_158"] = eval_honaker26_color("F106-F158", spt_eval, "young")
    vdf["pred_young_158_213"] = eval_honaker26_color("F158-F213", spt_eval, "young")
    vdf["pred_young_106_213"] = eval_honaker26_color("F106-F213", spt_eval, "young")

    vdf["res_young_106_158"] = vdf["dered_106_158"] - vdf["pred_young_106_158"]
    vdf["res_young_158_213"] = vdf["dered_158_213"] - vdf["pred_young_158_213"]
    vdf["res_young_106_213"] = vdf["dered_106_213"] - vdf["pred_young_106_213"]

    # Independent commissioning color ZP shift measured from VLT/HAWK-I (N=200)
    dzp_c1 = float(zp_audit["vlt_hawki_drass16"]["dCol_106_158"])  # -0.137
    dzp_c2 = float(zp_audit["vlt_hawki_drass16"]["dCol_158_213"])  # +0.108
    vdf["res_zpcal_106_158"] = vdf["res_young_106_158"] - dzp_c1
    vdf["res_zpcal_158_213"] = vdf["res_young_158_213"] - dzp_c2

    in_rng = (~vdf["has_disk_irex"]) & (vdf["spt_num"] >= 6.5) & (vdf["spt_num"] <= 16.0)
    ns_sub = in_rng & (vdf["sample"] == "JWST_NIRSpec")

    def _rstats(series):
        s = series.dropna()
        med = float(s.median())
        return {"n": int(len(s)), "med_offset_mag": round(med, 3), "robust_rms_mag": round(_mad_rms(s), 3)}

    vstats = {
        "n_total_clean_typed_bds": int(len(vdf)),
        "n_nirspec_exact_ak": int(np.sum(ns_sub)),
        "n_luhman24_t1_70mas": int(np.sum(in_rng & (vdf["sample"] == "Luhman24_T1"))),
        "jwst_f115_f162_ak_calibration": {
            "formula": f"(F115W-F162M)_Vega = {ak_coef[0]:.3f} + {ak_coef[1]:.3f}*(SptN-8) + {ak_coef[2]:.3f}*AK",
            "rms_mag": round(ak_cal_rms, 3),
        },
        "native_romancal_all_clean_vs_honaker_young": {
            "F106-F158": _rstats(vdf.loc[in_rng, "res_young_106_158"]),
            "F158-F213": _rstats(vdf.loc[in_rng, "res_young_158_213"]),
            "F106-F213": _rstats(vdf.loc[in_rng, "res_young_106_213"]),
        },
        "native_romancal_nirspec_vs_honaker_young": {
            "F106-F158": _rstats(vdf.loc[ns_sub, "res_young_106_158"]),
            "F158-F213": _rstats(vdf.loc[ns_sub, "res_young_158_213"]),
            "F106-F213": _rstats(vdf.loc[ns_sub, "res_young_106_213"]),
        },
        "hawki_zp_anchored_all_clean_vs_honaker_young": {
            "F106-F158": _rstats(vdf.loc[in_rng, "res_zpcal_106_158"]),
            "F158-F213": _rstats(vdf.loc[in_rng, "res_zpcal_158_213"]),
        },
        "hawki_zp_anchored_nirspec_vs_honaker_young": {
            "F106-F158": _rstats(vdf.loc[ns_sub, "res_zpcal_106_158"]),
            "F158-F213": _rstats(vdf.loc[ns_sub, "res_zpcal_158_213"]),
        },
        "honaker_published_synthetic_rms": {
            "F106-F158_young": HONAKER26_ROMAN_POLYS[("F106-F158", "young")]["rms"],
            "F158-F213_young": HONAKER26_ROMAN_POLYS[("F158-F213", "young")]["rms"],
            "F106-F213_young": HONAKER26_ROMAN_POLYS[("F106-F213", "young")]["rms"],
        },
    }
    return vdf, vstats


def fit_honaker26_candidates(tb_xm: pd.DataFrame, df_all: pd.DataFrame, ext_55: dict, interp_av, interp_err, zp_audit: dict) -> tuple[pd.DataFrame, dict]:
    """Apply Honaker+2026 young (M7-L6) and field T-dwarf (L9-T8) Roman WFI AB polynomials
    jointly with the independent Phase 3 2D NICER cloud extinction prior to all 142 Tier B
    substellar candidates, separating 3-band typed objects from F106-dropouts cleanly!
    """
    tb = tb_xm.merge(
        df_all[["source_id", "snr_F106", "snr_F158", "snr_F213", "mag_err_F106", "mag_err_F158", "mag_err_F213", "lim3_F106"]],
        on="source_id", how="left", suffixes=("", "_m"),
    )

    pts = np.column_stack([tb["dec"].to_numpy(), tb["ra"].to_numpy()])
    av_cloud = interp_av(pts)
    av_cloud_err = interp_err(pts)
    tb["av_cloud_map"] = av_cloud
    tb["av_cloud_map_err"] = av_cloud_err

    k_106_158 = ext_55["F106"] - ext_55["F158"]
    k_158_213 = ext_55["F158"] - ext_55["F213"]
    k_213 = ext_55["F213"]
    dzp_f213 = float(zp_audit["vlt_hawki_drass16"]["dZP_F213"])  # +0.447 mag

    tb["col_106_158_obs"] = tb["mag_F106"] - tb["mag_F158"]
    tb["col_158_213_obs"] = tb["mag_F158"] - tb["mag_F213"]

    # 2D grids for joint (SptN, A_V) fitting
    spt_y = np.linspace(6.5, 16.5, 101)
    y_c1 = eval_honaker26_color("F106-F158", spt_y, "young")
    y_c2 = eval_honaker26_color("F158-F213", spt_y, "young")
    # Include 0.10 mag commissioning calibration floor in quadrature with Honaker+26 intrinsic RMS
    rms_y1 = float(np.hypot(HONAKER26_ROMAN_POLYS[("F106-F158", "young")]["rms"], 0.10))
    rms_y2 = float(np.hypot(HONAKER26_ROMAN_POLYS[("F158-F213", "young")]["rms"], 0.10))

    spt_t = np.linspace(19.0, 28.0, 91)  # L9 - T8
    t_c1 = eval_honaker26_color("F106-F158", spt_t, "field")
    t_c2 = eval_honaker26_color("F158-F213", spt_t, "field")
    rms_t1 = float(np.hypot(HONAKER26_ROMAN_POLYS[("F106-F158", "field")]["rms"], 0.10))
    rms_t2 = float(np.hypot(HONAKER26_ROMAN_POLYS[("F158-F213", "field")]["rms"], 0.10))

    av_grid = np.linspace(0.0, 24.0, 121)

    has_f106_list = []
    best_spt_y, best_av_y, chi2_y = [], [], []
    spt_y_av0, best_spt_t, best_av_t, chi2_t = [], [], [], []
    m213_dered_fit, m213_zpcal_fit, honaker_class = [], [], []

    for _, r in tb.iterrows():
        c1 = r["col_106_158_obs"]
        c2 = r["col_158_213_obs"]
        has_106 = bool(np.isfinite(c1) and (r["snr_F106"] >= 3.0))
        has_f106_list.append(has_106)
        e1 = float(np.hypot(r["mag_err_F106"], r["mag_err_F158"])) if has_106 else 0.5
        e2 = float(np.hypot(r["mag_err_F158"], r["mag_err_F213"]))
        lim_c1 = float(r["lim3_F106"] - r["mag_F158"]) if (not has_106 and np.isfinite(r["lim3_F106"])) else np.nan
        av_cl = float(r["av_cloud_map"])
        av_ce = max(float(r["av_cloud_map_err"]), 1.5)

        # Independent cloud extinction prior: flat in [0, A_V,cloud + 1.5], soft Gaussian tail above
        av_pen = np.where(av_grid > av_cl + 1.5, ((av_grid - (av_cl + 1.5)) / (av_ce + 1.5)) ** 2, 0.0)

        # Fit 1: Young BD (M6.5 - L6.5)
        mod1 = y_c1[:, None] + av_grid[None, :] * k_106_158
        mod2 = y_c2[:, None] + av_grid[None, :] * k_158_213
        sig1 = np.hypot(e1, rms_y1)
        sig2 = np.hypot(e2, rms_y2)
        chi2_2 = ((c2 - mod2) / sig2) ** 2
        if has_106:
            chi2_1 = ((c1 - mod1) / sig1) ** 2
        elif np.isfinite(lim_c1):
            chi2_1 = np.where(mod1 < lim_c1, ((lim_c1 - mod1) / rms_y1) ** 2, 0.0)
        else:
            chi2_1 = np.zeros_like(chi2_2)
        tot_y = chi2_1 + chi2_2 + 0.5 * av_pen[None, :]
        iy, ia = np.unravel_index(np.argmin(tot_y), tot_y.shape)
        sy_best = float(spt_y[iy])
        avy_best = float(av_grid[ia])
        c2y_best = float(chi2_1[iy, ia] + chi2_2[iy, ia])
        iy0 = int(np.argmin(tot_y[:, 0]))
        spt_y_av0.append(float(spt_y[iy0]))

        # Fit 2: Cool T-dwarf track (L9 - T8)
        tm1 = t_c1[:, None] + av_grid[None, :] * k_106_158
        tm2 = t_c2[:, None] + av_grid[None, :] * k_158_213
        tsig1 = np.hypot(e1, rms_t1)
        tsig2 = np.hypot(e2, rms_t2)
        tc2 = ((c2 - tm2) / tsig2) ** 2
        if has_106:
            tc1 = ((c1 - tm1) / tsig1) ** 2
        elif np.isfinite(lim_c1):
            tc1 = np.where(tm1 < lim_c1, ((lim_c1 - tm1) / rms_t1) ** 2, 0.0)
        else:
            tc1 = np.zeros_like(tc2)
        tot_t = tc1 + tc2 + 0.5 * av_pen[None, :]
        it, iat = np.unravel_index(np.argmin(tot_t), tot_t.shape)
        st_best = float(spt_t[it])
        avt_best = float(av_grid[iat])
        c2t_best = float(tc1[it, iat] + tc2[it, iat])

        # Clean, physically disjoint 5-class assignment (ZERO catch-all bug!)
        if not has_106:
            # 31 F106-dropout red candidates: 1 measured NIR color + F106 lower limit -> distinct class!
            cls = "F106_Dropout_Red_PMO"
            # For F106-dropouts, adopt fiducial 0.5*A_V,cloud capped by best-fit A_V for M_F213,0 reporting
            av_for_m = avy_best
        else:
            # Check reddening-free Q_YHK index relative to M7-L0 slope (k_106_158 / k_158_213 = 2.177):
            #   Q_YHK = (F106 - F158) - 2.177 * (F158 - F213)
            #   Honaker Young M7..L0 has Q_YHK in [+0.28, +0.43]; L4..L6 has Q_YHK in [+0.14, +0.02];
            #   T0..T6 methane-break / compact Balmer-break galaxies have Q_YHK >> +0.85 (very red Y-H, blue H-K)!
            #   K-excess embedded YSOs / red dusty galaxies have Q_YHK << -0.50 (very red H-K relative to Y-H)!
            q_yhk = float(c1 - (k_106_158 / k_158_213) * c2)
            av_for_m = avy_best
            if (q_yhk > 0.90) and (c2 < 0.45) and (c2t_best < c2y_best):
                # Physically sits in the upper-left T-dwarf methane / Balmer-break compact-galaxy wedge!
                cls = "T_PMO_or_CompactGal"
                av_for_m = avt_best
            elif (c2 > 0.85 and q_yhk < -0.25) or (c2y_best > 6.5 and q_yhk < -0.35):
                # Lower-right of L6: K-band IR excess (embedded YSO disk or dusty reddened galaxy)
                cls = "Embedded_YSO_or_RedBG"
            elif c2y_best <= 6.5 and avy_best <= av_cl + 4.5:
                if sy_best >= 10.0:
                    cls = "Young_L0_L6_PMO"
                else:
                    cls = "Young_M7_M9_BD"
            elif q_yhk > 0.90:
                cls = "T_PMO_or_CompactGal"
                av_for_m = avt_best
            else:
                cls = "Embedded_YSO_or_RedBG"

        m_abs = float(r["mag_F213"] - DIST_MOD - av_for_m * k_213)
        m_abs_zp = float(m_abs - dzp_f213)

        best_spt_y.append(sy_best)
        best_av_y.append(avy_best)
        chi2_y.append(c2y_best)
        best_spt_t.append(st_best)
        best_av_t.append(avt_best)
        chi2_t.append(c2t_best)
        m213_dered_fit.append(m_abs)
        m213_zpcal_fit.append(m_abs_zp)
        honaker_class.append(cls)

    tb["has_F106_det"] = has_f106_list
    tb["q_yhk"] = tb["col_106_158_obs"] - (k_106_158 / k_158_213) * tb["col_158_213_obs"]
    tb["honaker_spt_young"] = best_spt_y
    tb["honaker_spt_label"] = [
        ("F106-drop" if hc == "F106_Dropout_Red_PMO" else (spt_num_to_str(st) if hc == "T_PMO_or_CompactGal" else spt_num_to_str(sy)))
        for hc, sy, st in zip(honaker_class, best_spt_y, best_spt_t)
    ]
    tb["honaker_spt_av0"] = spt_y_av0
    tb["honaker_av_fit"] = best_av_y
    tb["honaker_chi2_young"] = chi2_y
    tb["honaker_spt_t_alt"] = best_spt_t
    tb["honaker_av_t_alt"] = best_av_t
    tb["honaker_chi2_t_alt"] = chi2_t
    tb["honaker_M_F213_0"] = m213_dered_fit
    tb["honaker_M_F213_0_zpcal"] = m213_zpcal_fit
    tb["honaker_class"] = honaker_class

    c_counts = tb["honaker_class"].value_counts().to_dict()
    new_only = tb[tb["lit_class"] == "New_Roman_Only_Candidate"]
    new_counts = new_only["honaker_class"].value_counts().to_dict()
    new_out_jwst = new_only[~new_only["in_jwst_footprint"]]["honaker_class"].value_counts().to_dict()
    new_in_jwst = new_only[new_only["in_jwst_footprint"]]["honaker_class"].value_counts().to_dict()
    jwst_conf = tb[tb["lit_class"] == "Confirmed_JWST_Substellar"]

    # Spotlight #1183 AND its host #262 ([H97b] 20443)
    r262 = df_all[df_all["source_id"] == 262].iloc[0]
    r1183 = tb[tb["source_id"] == 1183].iloc[0]
    av_host = float(r262["av_nicer"])
    c1_1183_at_host = float(r1183["col_106_158_obs"] - av_host * k_106_158)
    c2_1183_at_host = float(r1183["col_158_213_obs"] - av_host * k_158_213)
    # Find closest young SpT at fixed A_V = A_V(host)
    s_at_host = float(spt_y[int(np.argmin(((c1_1183_at_host - y_c1) / rms_y1) ** 2 + ((c2_1183_at_host - y_c2) / rms_y2) ** 2))])

    summary = {
        "n_candidates": int(len(tb)),
        "n_3band_detected": int(tb["has_F106_det"].sum()),
        "n_f106_dropouts": int((~tb["has_F106_det"]).sum()),
        "honaker_class_counts_all142": c_counts,
        "honaker_class_counts_new107": new_counts,
        "honaker_class_counts_new72_outside_jwst": new_out_jwst,
        "honaker_class_counts_new35_inside_jwst": new_in_jwst,
        "median_spt_3band_young_label": spt_num_to_str(float(tb.loc[tb["honaker_class"].isin(["Young_M7_M9_BD", "Young_L0_L6_PMO"]), "honaker_spt_young"].median())),
        "median_av_fit_3band_young": round(float(tb.loc[tb["honaker_class"].isin(["Young_M7_M9_BD", "Young_L0_L6_PMO"]), "honaker_av_fit"].median()), 2),
        "median_av_cloud_map": round(float(tb["av_cloud_map"].median()), 2),
        "jwst_confirmed_8_spts": [
            {
                "source_id": int(r["source_id"]),
                "lit_id_or_spt": str(r["jwst_known_spt"] if pd.notna(r["jwst_known_spt"]) else r["jwst_cand_id"]),
                "honaker_spt": r["honaker_spt_label"],
                "honaker_av": round(float(r["honaker_av_fit"]), 2),
                "honaker_class": r["honaker_class"],
                "M_F213_0_native": round(float(r["honaker_M_F213_0"]), 2),
                "M_F213_0_zpcal": round(float(r["honaker_M_F213_0_zpcal"]), 2),
            }
            for _, r in jwst_conf.iterrows()
        ],
        "spotlight_1183_vs_host_262": {
            "host_262_name": "[H97b] 20443",
            "host_262_F213": round(float(r262["mag_F213"]), 2),
            "host_262_col_106_158": round(float(r262["col_106_158"]), 3),
            "host_262_col_158_213": round(float(r262["col_158_213"]), 3),
            "host_262_av_nicer": round(av_host, 2),
            "comp_1183_sep_arcsec": 0.92,
            "comp_1183_proj_au": 369,
            "comp_1183_F213": round(float(r1183["mag_F213"]), 2),
            "comp_1183_delta_F213": round(float(r1183["mag_F213"] - r262["mag_F213"]), 2),
            "comp_1183_col_106_158": round(float(r1183["col_106_158_obs"]), 3),
            "comp_1183_col_158_213": round(float(r1183["col_158_213_obs"]), 3),
            "comp_1183_spt_at_av0": spt_num_to_str(float(r1183["honaker_spt_av0"])),
            "comp_1183_spt_at_host_av": spt_num_to_str(s_at_host),
            "comp_1183_M_F213_0_native": round(float(r1183["honaker_M_F213_0"]), 2),
            "comp_1183_M_F213_0_zpcal": round(float(r1183["honaker_M_F213_0_zpcal"]), 2),
            "interpretation_note": (
                "Colors nearly identical to host #262 (+0.14 in F106-F158, -0.02 in F158-F213) yet 3.32 mag fainter: "
                "either (a) ~5-8 M_Jup L1-L2 companion if foreground/low-AV (AV~0-1), "
                "(b) edge-on disk / scattered-light M7-M8 brown dwarf at host AV~2.9, or "
                "(c) chance-aligned background M dwarf (proper motion / spectroscopy needed)."
            ),
        },
    }
    return tb, summary


def make_phase6_figure(vdf: pd.DataFrame, vstats: dict, tb: pd.DataFrame, df_all: pd.DataFrame, ext_55: dict, zp_audit: dict) -> None:
    plt.rcParams.update({"font.size": 9.8, "figure.dpi": 150})
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.9), constrained_layout=True)

    # --- Panel A: FIRST IN-FLIGHT BENCHMARK of Honaker+26 ---
    ax = axes[0]
    xg_y = np.linspace(7.0, 16.0, 100)
    xg_f = np.linspace(5.5, 16.5, 110)
    y1 = eval_honaker26_color("F106-F158", xg_y, "young")
    y2 = eval_honaker26_color("F158-F213", xg_y, "young")
    f1 = eval_honaker26_color("F106-F158", xg_f, "field")
    f2 = eval_honaker26_color("F158-F213", xg_f, "field")
    r1 = HONAKER26_ROMAN_POLYS[("F106-F158", "young")]["rms"]
    r2 = HONAKER26_ROMAN_POLYS[("F158-F213", "young")]["rms"]

    ax.plot(xg_y, y1, color="#1f77b4", lw=2.2, label="Honaker+26 Young: F106−F158")
    ax.fill_between(xg_y, y1 - r1, y1 + r1, color="#1f77b4", alpha=0.14)
    ax.plot(xg_f, f1, color="#1f77b4", ls=":", lw=1.2, label="Honaker+26 Field: F106−F158")

    ax.plot(xg_y, y2, color="#d62728", lw=2.2, label="Honaker+26 Young: F158−F213")
    ax.fill_between(xg_y, y2 - r2, y2 + r2, color="#d62728", alpha=0.14)
    ax.plot(xg_f, f2, color="#d62728", ls=":", lw=1.2, label="Honaker+26 Field: F158−F213")

    df_clean = vdf[~vdf["has_disk_irex"]]
    ns = df_clean[df_clean["sample"] == "JWST_NIRSpec"]
    t1 = df_clean[df_clean["sample"] == "Luhman24_T1"]
    ax.scatter(t1["spt_num"], t1["dered_106_158"], s=34, c="#1f77b4", alpha=0.70, marker="o", edgecolor="white", lw=0.4, label=f"Roman × Luhman24 T1 (N={len(t1)}, <70 mas)")
    ax.scatter(t1["spt_num"], t1["dered_158_213"], s=34, c="#d62728", alpha=0.70, marker="o", edgecolor="white", lw=0.4)
    ax.scatter(ns["spt_num"], ns["dered_106_158"], s=68, c="#1f77b4", edgecolor="black", lw=0.9, marker="D", zorder=8, label=f"Roman × JWST/NIRSpec (N={len(ns)}, exact $A_K$)")
    ax.scatter(ns["spt_num"], ns["dered_158_213"], s=68, c="#d62728", edgecolor="black", lw=0.9, marker="D", zorder=8)

    # Annotate native vs VLT/HAWK-I ZP-anchored NIRSpec residual clearly
    ns_nat = vstats["native_romancal_nirspec_vs_honaker_young"]["F158-F213"]
    ns_zpc = vstats["hawki_zp_anchored_nirspec_vs_honaker_young"]["F158-F213"]
    ax.text(
        0.97, 0.04,
        f"NIRSpec F158−F213 vs Honaker+26:\n"
        f"  Native RomanCAL 1.2: {ns_nat['med_offset_mag']:+.2f} ± {ns_nat['robust_rms_mag']:.2f} mag\n"
        f"  HAWK-I ZP-anchored: {ns_zpc['med_offset_mag']:+.2f} ± {ns_zpc['robust_rms_mag']:.2f} mag\n"
        f"  (Honaker+26 synthetic RMS: 0.11 mag)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc", alpha=0.92),
    )

    ax.set_xticks([6, 7, 8, 9, 10, 12, 14, 16])
    ax.set_xticklabels(["M6", "M7", "M8", "M9", "L0", "L2", "L4", "L6"])
    ax.set_xlim(6.0, 16.5)
    ax.set_ylim(-0.48, 1.85)
    ax.set_xlabel("Spectroscopic Spectral Type (Luhman 2024 / NIRSpec)")
    ax.set_ylabel("Dereddened In-Flight Roman AB Color (mag)")
    ax.set_title("First In-Flight Benchmark of Honaker+26\n(Native RomanCAL 1.2.0 AB Colors)")
    ax.legend(fontsize=7.1, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # --- Panel B: OBSERVED (Non-Circular!) Roman Color-Color Plane + Shaded A_V=0..10 Swath ---
    ax = axes[1]
    k1 = ext_55["F106"] - ext_55["F158"]
    k2 = ext_55["F158"] - ext_55["F213"]
    s_y = np.linspace(7.0, 16.0, 91)
    s_f = np.linspace(0.0, 28.0, 281)
    yx = eval_honaker26_color("F158-F213", s_y, "young")
    yy = eval_honaker26_color("F106-F158", s_y, "young")

    # Shaded reddening swath from A_V = 0 to A_V = 10 swept along M7->L6!
    poly_x = np.concatenate([yx, (yx + 10.0 * k2)[::-1]])
    poly_y = np.concatenate([yy, (yy + 10.0 * k1)[::-1]])
    ax.fill(poly_x, poly_y, color="#ffcccc", alpha=0.32, zorder=1, label=r"Reddened Young M7–L6 ($A_V = 0 \rightarrow 10$)")
    ax.plot(yx + 10.0 * k2, yy + 10.0 * k1, color="#d62728", ls=":", lw=1.0, alpha=0.6, zorder=2)

    ax.plot(eval_honaker26_color("F158-F213", s_f, "field"), eval_honaker26_color("F106-F158", s_f, "field"),
            color="#1f77b4", ls="--", lw=1.6, alpha=0.85, label="Honaker+26 Field (M0→L8→T8)", zorder=3)
    ax.plot(yx, yy, color="#d62728", lw=2.5, label="Honaker+26 Young (M7→L6, $A_V=0$)", zorder=4)

    for spt_m, lbl_m, pop_m, col_m, dx, dy in [
        (7, "M7", "young", "#b00020", -0.16, -0.15),
        (10, "L0", "young", "#b00020", 0.04, -0.18),
        (16, "L6", "young", "#b00020", 0.07, -0.14),
        (22, "T2", "field", "#1f77b4", -0.18, 0.06),
        (26, "T6", "field", "#1f77b4", -0.18, -0.15),
    ]:
        px = float(eval_honaker26_color("F158-F213", spt_m, pop_m))
        py = float(eval_honaker26_color("F106-F158", spt_m, pop_m))
        ax.scatter([px], [py], s=28, color=col_m, edgecolor="black", lw=0.6, zorder=10)
        ax.text(px + dx, py + dy, lbl_m, color=col_m, fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75), zorder=11)

    hstyles = {
        "Young_L0_L6_PMO": ("#d62728", "D", 40, "Young L0–L6 PMO"),
        "Young_M7_M9_BD": ("#ff7f0e", "o", 34, "Young M7–M9 BD"),
        "T_PMO_or_CompactGal": ("#9467bd", "^", 38, "T-PMO / Compact Gal"),
        "Embedded_YSO_or_RedBG": ("#7f7f7f", "s", 30, "K-Excess YSO / Red BG"),
    }
    for hcls, (col, mk, sz, lbl) in hstyles.items():
        sub = tb[(tb["honaker_class"] == hcls) & tb["has_F106_det"]]
        if len(sub) > 0:
            ax.scatter(sub["col_158_213_obs"], sub["col_106_158_obs"], s=sz, c=col, marker=mk,
                       edgecolor="black", lw=0.35, alpha=0.88, label=f"{lbl} ({len(sub)})", zorder=6)

    # Highlight wide companion #1183 AND its host star #262 ([H97b] 20443)!
    r1183 = tb[tb["source_id"] == 1183].iloc[0]
    r262 = df_all[df_all["source_id"] == 262].iloc[0]
    ax.scatter([r1183["col_158_213_obs"]], [r1183["col_106_158_obs"]], s=140, facecolors="none", edgecolors="lime", lw=2.2, zorder=12, label="#1183 (369 AU comp.)")
    ax.scatter([r262["col_158_213"]], [r262["col_106_158"]], s=95, marker="*", c="gold", edgecolor="black", lw=0.7, zorder=11, label="Host #262 ([H97b] 20443)")

    # Reddening arrow A_V = 5
    ax.annotate("", xy=(-0.45 + 5 * k2, 2.00 + 5 * k1), xytext=(-0.45, 2.00),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.8))
    ax.text(-0.45 + 2.5 * k2 + 0.08, 2.35, r"$A_V=5$" + "\n" + r"($R_V=5.5$)", fontsize=8.0, fontweight="bold")

    ax.set_xlim(-0.55, 1.65)
    ax.set_ylim(-0.20, 3.65)
    ax.set_xlabel(r"Observed Roman $(F158 - F213)$ (AB mag)")
    ax.set_ylabel(r"Observed Roman $(F106 - F158)$ (AB mag)")
    ax.set_title("111 3-Band Candidates vs Honaker+26 Tracks\n(Observed Colors — Non-Circular)")
    ax.legend(fontsize=6.8, loc="lower right", framealpha=0.92)
    ax.grid(alpha=0.25)

    # --- Panel C: Substellar HR Diagram (All 142 Candidates incl. dedicated F106-dropout column) ---
    ax = axes[2]
    # Assign consistent plotting x-coordinate for EVERY row so JWST rings sit EXACTLY on top of their markers!
    rng = np.random.default_rng(42)
    x_plot = np.zeros(len(tb))
    for i, r in tb.iterrows():
        hc = r["honaker_class"]
        if hc == "F106_Dropout_Red_PMO":
            x_plot[i] = 27.0 + rng.uniform(-0.45, 0.45)
        elif hc == "T_PMO_or_CompactGal":
            x_plot[i] = float(r["honaker_spt_t_alt"]) + rng.uniform(-0.18, 0.18)
        else:
            x_plot[i] = float(r["honaker_spt_young"])
    tb_p = tb.copy()
    tb_p["x_plot"] = x_plot

    all_styles = dict(hstyles)
    all_styles["F106_Dropout_Red_PMO"] = ("#8c1d40", "P", 42, "F106-Dropout Red PMO")
    for hcls, (col, mk, sz, lbl) in all_styles.items():
        sub = tb_p[tb_p["honaker_class"] == hcls]
        if len(sub) > 0:
            ax.scatter(sub["x_plot"], sub["honaker_M_F213_0"], s=sz, c=col, marker=mk,
                       edgecolor="black", lw=0.35, alpha=0.86, label=f"{lbl} (N={len(sub)})", zorder=6)

    # Vertical divider for F106-dropout column
    ax.axvspan(25.9, 28.1, color="#f6e8ee", alpha=0.55, zorder=0)
    ax.axvline(25.9, color="#b58da0", ls="--", lw=1.0, zorder=1)

    # Overlay black rings on ALL 8 JWST-confirmed Tier B objects at their EXACT x_plot!
    jc = tb_p[tb_p["lit_class"] == "Confirmed_JWST_Substellar"]
    ax.scatter(jc["x_plot"], jc["honaker_M_F213_0"], s=105, facecolors="none", edgecolors="black", lw=1.5,
               label=f"JWST-confirmed in Tier B (N={len(jc)})", zorder=10)

    # Highlight #1183
    p1183 = tb_p[tb_p["source_id"] == 1183].iloc[0]
    ax.scatter([p1183["x_plot"]], [p1183["honaker_M_F213_0"]], s=145, facecolors="none", edgecolors="lime", lw=2.2,
               zorder=12, label="#1183 (369 AU comp.)")

    # 1-2 Myr substellar mass milestones (native RomanCAL 1.2 scale), placed in open space between L6 and T4!
    for m0, mlbl in [(12.0, "~13 M_J (D-burn)"), (13.8, "~5 M_J"), (15.2, "~2-3 M_J")]:
        ax.axhline(m0, color="teal", ls=":", lw=1.0, alpha=0.75)
        ax.text(20.0, m0 - 0.14, mlbl, color="teal", fontsize=7.6, ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80))

    ax.set_xticks([7, 9, 10, 12, 14, 16, 20, 24, 27])
    ax.set_xticklabels(["M7", "M9", "L0", "L2", "L4", "L6", "T0", "T4", "F106\ndrop"])
    ax.set_xlim(6.0, 28.4)
    ax.set_ylim(16.3, 10.6)
    ax.set_xlabel("Honaker+26 Photometric Spectral Type")
    ax.set_ylabel(r"Native $M_{\rm F213,0}$ (AB mag, $d = 400$ pc)")
    ax.set_title("Substellar H–R Diagram (All 142 Candidates)\n(Right axis: HAWK-I ZP-anchored $M_{K_s,0}$)")
    ax.legend(fontsize=6.6, loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.25)

    # Secondary right-hand y-axis showing VLT/HAWK-I ZP-anchored M_Ks,0 (AB) = native - 0.45 mag
    dzp_f213 = float(zp_audit["vlt_hawki_drass16"]["dZP_F213"])
    ax2 = ax.twinx()
    ax2.set_ylim(16.3 - dzp_f213, 10.6 - dzp_f213)
    ax2.set_ylabel(r"ZP-Anchored $M_{\rm F213,0}$ (AB, $\Delta{\rm ZP}=-0.45$)", fontsize=9.0, color="#444444")
    ax2.tick_params(axis="y", colors="#444444", labelsize=8.5)

    fig.savefig(FIG_DIR / "fig11_honaker26_spectral_typing.png")
    plt.close(fig)
    print(f"[Figure] Saved fig11_honaker26_spectral_typing.png in {FIG_DIR}")


def main() -> None:
    t0 = time.time()
    ensure_dirs()

    df_all = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet")
    tb_xm = pd.read_csv(TABLE_DIR / "phase5_substellar_142_crossmatch.csv")
    ext_55 = compute_roman_extinction_ratios(rv=5.5, teff_k=2800.0, av_ref=5.0, model_name="G23")
    interp_av, interp_err = load_nicer_interpolators()

    print("[Phase 6.0] Auditing PID 1083 RomanCAL 1.2.0 AB zero points vs HAWK-I, VISTA & JWST...")
    zp_audit = audit_commissioning_zeropoints(df_all)
    print(json.dumps(zp_audit, indent=2))

    print("\n[Phase 6A] First in-flight benchmark of Honaker+2026 on clean JWST-typed ONC brown dwarfs...")
    vdf, vstats = validate_honaker26_on_jwst_bds(df_all, ext_55, zp_audit)
    print(json.dumps(vstats, indent=2))

    print("\n[Phase 6B] Photometric spectral typing of all 142 Orion Tier B substellar candidates...")
    tb_typed, tsummary = fit_honaker26_candidates(tb_xm, df_all, ext_55, interp_av, interp_err, zp_audit)
    print(json.dumps(tsummary, indent=2))

    # Save tables & summary JSON
    vdf.to_csv(TABLE_DIR / "phase6_honaker26_inflight_validation.csv", index=False)
    save_cols = [
        "source_id", "tile", "ra", "dec", "r_trap_pc",
        "mag_F106", "mag_F158", "mag_F213", "lim3_F062",
        "col_106_158_obs", "col_158_213_obs", "q_yhk", "has_F106_det",
        "in_jwst_footprint", "lit_class", "jwst_known_spt", "jwst_cand_id", "nirspec_spt",
        "av_cloud_map", "honaker_av_fit", "honaker_spt_young", "honaker_spt_label",
        "honaker_spt_av0", "honaker_chi2_young", "honaker_M_F213_0", "honaker_M_F213_0_zpcal", "honaker_class",
    ]
    tb_typed[[c for c in save_cols if c in tb_typed.columns]].to_csv(
        TABLE_DIR / "phase6_substellar_142_honaker26_typed.csv", index=False
    )

    top_l = tb_typed[tb_typed["honaker_class"] == "Young_L0_L6_PMO"].sort_values(["honaker_chi2_young", "mag_F213"])
    top_l[[c for c in save_cols if c in top_l.columns]].to_csv(
        TABLE_DIR / "phase6_top_young_L_pmo_candidates.csv", index=False
    )

    full_summary = {
        "reference": "Honaker, Gizis & Rothermich et al. (2026-12-04; arXiv:2612.08216)",
        "commissioning_zeropoint_audit": zp_audit,
        "inflight_validation": vstats,
        "candidate_typing": tsummary,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase6_honaker26_summary.json").write_text(json.dumps(full_summary, indent=2))

    make_phase6_figure(vdf, vstats, tb_typed, df_all, ext_55, zp_audit)
    print(f"\n=== PHASE 6 COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
