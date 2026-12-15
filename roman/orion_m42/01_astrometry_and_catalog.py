#!/usr/bin/env python3
"""Phase 1: Gaia-DR3-anchored astrometric registration, nebular-subtracted source detection,
5-band forced L3 photometry, L4 pipeline benchmark, and QA diagnostic plots for Orion M42 (PID 1083).
"""
import gc
import json
import time
import warnings
from pathlib import Path

import asdf
import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord, search_around_sky
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
from photutils.detection import DAOStarFinder
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, median_filter, zoom
from scipy.spatial import cKDTree

from config import (
    AB_ZP_NJY,
    DERIVED_DIR,
    DISTANCE_PC,
    FIG_DIR,
    FILTERS,
    LANDMARKS,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    TILE_LABELS,
    TILES,
    ensure_dirs,
    get_l3_path,
    get_l4_cat_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Exact verified L3 MJy/sr -> nJy per pixel factor (0.0550"/px -> 7.1080e-14 sr)
NJY_PER_MJYSR_PX = 71.080

# Aperture geometry in pixels (0.055"/px)
R_CORE_PX = 3.0        # 0.165" core photometry aperture (optimal SNR in crowded/nebular core)
R_OUTER_PX = 5.0       # 0.275" outer aperture for concentration index (star vs extended)
R_ANN_IN_PX = 8.0      # 0.440" inner sky annulus
R_ANN_OUT_PX = 13.0    # 0.715" outer sky annulus

# Trapezium theta1 Ori C coordinates
TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]


def fast_nebular_background(data: np.ndarray, bin_size: int = 4, med_size: int = 5) -> np.ndarray:
    """Fast vectorized 2D nebular background estimator (~1.1\" scale) robust to bright stars and NaNs."""
    h, w = data.shape
    hb, wb = h // bin_size, w // bin_size
    blocks = data[: hb * bin_size, : wb * bin_size].reshape(hb, bin_size, wb, bin_size).transpose(0, 2, 1, 3).reshape(hb, wb, bin_size * bin_size)
    # Vectorized C-level sort (NaNs sort to the end) -> ~100x faster than np.nanpercentile!
    n_fin = np.sum(np.isfinite(blocks), axis=2)
    s = np.sort(blocks, axis=2)
    idx25 = np.clip((n_fin * 0.25).astype(np.int32), 0, bin_size * bin_size - 1)
    coarse = np.take_along_axis(s, idx25[:, :, None], axis=2)[:, :, 0].astype(np.float32)
    coarse[n_fin < 4] = np.nan
    nan_mask = ~np.isfinite(coarse)
    if np.any(nan_mask) and not np.all(nan_mask):
        fill_val = float(np.nanmedian(coarse))
        coarse_filled = np.where(nan_mask, fill_val, coarse)
    else:
        coarse_filled = np.nan_to_num(coarse, nan=0.0)
    smooth_coarse = median_filter(coarse_filled, size=med_size)
    smooth_coarse = gaussian_filter(smooth_coarse, sigma=1.2)
    return zoom(smooth_coarse, (h / hb, w / wb), order=1).astype(np.float32)


def estimate_local_rms(resid: np.ndarray, bin_size: int = 20) -> np.ndarray:
    """Fast vectorized 2D local sky noise map (1-sigma MAD) on nebular-subtracted residual image."""
    h, w = resid.shape
    hb, wb = h // bin_size, w // bin_size
    n_pix = bin_size * bin_size
    blocks = resid[: hb * bin_size, : wb * bin_size].reshape(hb, bin_size, wb, bin_size).transpose(0, 2, 1, 3).reshape(hb, wb, n_pix)
    n_fin = np.sum(np.isfinite(blocks), axis=2)
    s = np.sort(blocks, axis=2)
    i16 = np.clip((n_fin * 0.16).astype(np.int32), 0, n_pix - 1)
    i50 = np.clip((n_fin * 0.50).astype(np.int32), 0, n_pix - 1)
    # Lower-tail 16th-to-50th percentile spread is completely immune to positive stars!
    p16 = np.take_along_axis(s, i16[:, :, None], axis=2)[:, :, 0]
    p50 = np.take_along_axis(s, i50[:, :, None], axis=2)[:, :, 0]
    sig = (p50 - p16).astype(np.float32)
    valid = (n_fin >= 40) & np.isfinite(sig) & (sig > 0)
    floor = float(np.nanpercentile(sig[valid], 10)) if np.any(valid) else 0.05
    sig_clean = np.where(valid, np.maximum(sig, floor * 0.5), floor).astype(np.float32)
    sig_smooth = gaussian_filter(sig_clean, sigma=1.0)
    return zoom(sig_smooth, (h / hb, w / wb), order=1).astype(np.float32)


def build_saturation_and_spike_mask(data: np.ndarray, bkg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Identify saturated stellar cores (NaN islands surrounded by very bright wings) and bright halo zones."""
    finite = np.isfinite(data)
    sub = np.where(finite, data - bkg, 0.0)
    # Very bright peaks (> 800 MJy/sr above nebular background -> saturated or diffraction-spike-generating stars)
    very_bright = sub > 800.0
    # Interior NaN cores adjacent to bright pixels (> 150 MJy/sr)
    bright_ring = binary_dilation(sub > 150.0, iterations=4)
    sat_core = (~finite) & bright_ring
    sat_mask = binary_dilation(sat_core | (sub > 3000.0), iterations=5)
    # Halo/spike caution zone around the brightest stars (> 1500 MJy/sr or sat_core)
    halo_seed = sat_core | (sub > 1500.0)
    halo_mask = binary_dilation(halo_seed, iterations=18)  # ~1.0" caution halo
    return sat_mask, halo_mask


def detect_clean_stars(
    data: np.ndarray,
    bkg: np.ndarray,
    rms_map: np.ndarray,
    sat_mask: np.ndarray,
    fwhm_px: float = 2.6,
    snr_thresh: float = 5.5,
) -> pd.DataFrame:
    """Fast high-pass local-peak point-source finder across a 5000x5000 tile."""
    resid = np.where(np.isfinite(data), data - bkg, 0.0).astype(np.float32)
    snr_img = resid / np.maximum(rms_map, 1e-4)
    # Match-filter gently with sigma=0.9 px for sub-pixel peak finding
    sm = gaussian_filter(snr_img, sigma=0.9)
    local_max = (sm == maximum_filter(sm, size=7)) & (sm >= snr_thresh)
    # Exclude borders and saturated cores
    local_max[:16, :] = False
    local_max[-16:, :] = False
    local_max[:, :16] = False
    local_max[:, -16:] = False
    local_max &= ~sat_mask
    # Ensure 5x5 neighborhood around peak is fully finite
    finite_5x5 = ~binary_dilation(~np.isfinite(data), iterations=2)
    local_max &= finite_5x5

    ys, xs = np.where(local_max)
    if len(xs) == 0:
        return pd.DataFrame(columns=["x", "y", "peak_snr", "sharp", "round_val"])

    # Vectorized 5x5 flux-weighted centroid & sharpness/roundness
    h, w = resid.shape
    dy_idx = np.arange(-2, 3)
    dx_idx = np.arange(-2, 3)
    # Extract 5x5 patches
    patches = np.empty((len(xs), 5, 5), dtype=np.float32)
    for k, (x0, y0) in enumerate(zip(xs, ys)):
        patches[k] = resid[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3]

    w_pos = np.maximum(patches, 0.0)
    w_sum = w_pos.sum(axis=(1, 2))
    good = w_sum > 0
    xs, ys, patches, w_pos, w_sum = xs[good], ys[good], patches[good], w_pos[good], w_sum[good]

    cx = xs + (w_pos.sum(axis=1) * dx_idx[None, :]).sum(axis=1) / w_sum
    cy = ys + (w_pos.sum(axis=2) * dy_idx[None, :]).sum(axis=1) / w_sum
    peak_snr = sm[ys, xs]

    # Sharpness = central pixel / mean of outer 16 pixels in 5x5
    center_val = patches[:, 2, 2]
    ring_sum = w_sum - w_pos[:, 1:4, 1:4].sum(axis=(1, 2))
    sharp = center_val / np.maximum(ring_sum / 16.0, 1e-3)

    # Roundness from second moments in 5x5
    dx_m = dx_idx[None, None, :] - (cx - xs)[:, None, None]
    dy_m = dy_idx[None, :, None] - (cy - ys)[:, None, None]
    mxx = (w_pos * dx_m ** 2).sum(axis=(1, 2)) / w_sum
    myy = (w_pos * dy_m ** 2).sum(axis=(1, 2)) / w_sum
    round_val = (mxx - myy) / np.maximum(mxx + myy, 1e-4)

    # Keep physically compact detections (reject flat nebular bumps and 1-px cosmic rays)
    keep = (sharp > 1.8) & (sharp < 120.0) & (np.abs(round_val) < 0.65) & (np.abs(cx - xs) < 1.5) & (np.abs(cy - ys) < 1.5)
    return pd.DataFrame({
        "x": cx[keep].astype(np.float64),
        "y": cy[keep].astype(np.float64),
        "peak_snr": peak_snr[keep].astype(np.float32),
        "sharp": sharp[keep].astype(np.float32),
        "round_val": round_val[keep].astype(np.float32),
        "in_halo": np.zeros(int(np.sum(keep)), dtype=bool),
    })


def fit_2d_local_warp(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
    max_search_px: float = 14.0,
) -> dict:
    """Robust 2D shift + affine + local K-nearest-neighbor residual warp (tracks per-SCA commissioning steps!)."""
    empty = {
        "ok": False, "dx0": 0.0, "dy0": 0.0, "coef_x": [0, 0, 0], "coef_y": [0, 0, 0],
        "sig_px": np.nan, "sig_mas": np.nan, "raw_med_offset_mas": np.nan, "n_fit": 0,
        "ctrl_xy": None, "ctrl_dx": None, "ctrl_dy": None,
    }
    if len(x_ref) < 8 or len(x_tgt) < 8:
        return empty

    tree = cKDTree(np.column_stack([x_tgt, y_tgt]))
    pairs = tree.query_ball_point(np.column_stack([x_ref, y_ref]), r=max_search_px)
    dxs, dys, irs, its = [], [], [], []
    for ir, nb in enumerate(pairs):
        for it in nb:
            dxs.append(x_tgt[it] - x_ref[ir])
            dys.append(y_tgt[it] - y_ref[ir])
            irs.append(ir)
            its.append(it)
    if len(dxs) < 8:
        return empty

    dxs = np.array(dxs)
    dys = np.array(dys)
    irs = np.array(irs)

    edges = np.arange(-max_search_px, max_search_px + 0.6, 0.6)
    H, xe, ye = np.histogram2d(dxs, dys, bins=[edges, edges])
    ix, iy = np.unravel_index(np.argmax(H), H.shape)
    p_dx = 0.5 * (xe[ix] + xe[ix + 1])
    p_dy = 0.5 * (ye[iy] + ye[iy + 1])

    # Allow 3.2 px around primary peak so adjacent SCAs shifted by 1-2 px are captured too
    near = (np.abs(dxs - p_dx) < 3.2) & (np.abs(dys - p_dy) < 3.2)
    if np.sum(near) < 6:
        return empty

    # Keep single closest-to-peak candidate per ref star
    sub_ir = irs[near]
    sub_dx = dxs[near]
    sub_dy = dys[near]
    dist_pk = np.hypot(sub_dx - p_dx, sub_dy - p_dy)
    order = np.argsort(dist_pk)
    seen = set()
    keep_1to1 = []
    for idx_o in order:
        r_i = int(sub_ir[idx_o])
        if r_i not in seen:
            seen.add(r_i)
            keep_1to1.append(idx_o)
    keep_1to1 = np.array(keep_1to1)
    xr = x_ref[sub_ir[keep_1to1]]
    yr = y_ref[sub_ir[keep_1to1]]
    dx_v = sub_dx[keep_1to1]
    dy_v = sub_dy[keep_1to1]
    u_c = (xr - 2500.0) / 2500.0
    v_c = (yr - 2500.0) / 2500.0

    # Stage 1: Global affine baseline
    cx = np.array([np.median(dx_v), 0.0, 0.0])
    cy = np.array([np.median(dy_v), 0.0, 0.0])
    mask = np.ones(len(dx_v), dtype=bool)
    for it_step in range(4):
        pred_x = cx[0] + cx[1] * u_c + cx[2] * v_c
        pred_y = cy[0] + cy[1] * u_c + cy[2] * v_c
        rad_err = np.hypot(dx_v - pred_x, dy_v - pred_y)
        tol = 2.8 if it_step == 0 else max(0.75, 2.8 * 1.4826 * np.median(rad_err[mask]))
        mask = rad_err < tol
        if np.sum(mask) < 6:
            break
        A = np.column_stack([np.ones(np.sum(mask)), u_c[mask], v_c[mask]])
        if np.sum(mask) >= 25 and np.linalg.cond(A) < 50:
            cx, _, _, _ = np.linalg.lstsq(A, dx_v[mask], rcond=None)
            cy, _, _, _ = np.linalg.lstsq(A, dy_v[mask], rcond=None)
        else:
            cx = np.array([np.median(dx_v[mask]), 0.0, 0.0])
            cy = np.array([np.median(dy_v[mask]), 0.0, 0.0])

    # Stage 2: Local K-nearest residual correction (captures per-SCA discrete steps smoothly!)
    ctrl_xy = np.column_stack([xr[mask], yr[mask]])
    ctrl_dx = dx_v[mask]
    ctrl_dy = dy_v[mask]
    n_fit = int(np.sum(mask))

    if n_fit >= 30:
        # Leave-one-out local median residual to measure true out-of-sample accuracy!
        k_nb = min(15, max(7, n_fit // 10))
        ktree = cKDTree(ctrl_xy)
        dists, idxs = ktree.query(ctrl_xy, k=k_nb + 1)
        nb_idx = idxs[:, 1:]  # exclude self
        loo_dx = np.median(ctrl_dx[nb_idx], axis=1)
        loo_dy = np.median(ctrl_dy[nb_idx], axis=1)
        rx = ctrl_dx - loo_dx
        ry = ctrl_dy - loo_dy
        # Reject local outliers (> 1.5 px from local neighborhood) before finalizing control points
        clean_loc = np.hypot(rx, ry) < 1.5
        if np.sum(clean_loc) >= 20:
            ctrl_xy = ctrl_xy[clean_loc]
            ctrl_dx = ctrl_dx[clean_loc]
            ctrl_dy = ctrl_dy[clean_loc]
            n_fit = int(np.sum(clean_loc))
            ktree = cKDTree(ctrl_xy)
            k_nb = min(15, max(7, n_fit // 10))
            _, idxs = ktree.query(ctrl_xy, k=k_nb + 1)
            nb_idx = idxs[:, 1:]
            rx = ctrl_dx - np.median(ctrl_dx[nb_idx], axis=1)
            ry = ctrl_dy - np.median(ctrl_dy[nb_idx], axis=1)
        sig_px = float(1.4826 * np.median(np.hypot(rx, ry)))
    else:
        pred_x = cx[0] + cx[1] * u_c[mask] + cx[2] * v_c[mask]
        pred_y = cy[0] + cy[1] * u_c[mask] + cy[2] * v_c[mask]
        sig_px = float(1.4826 * np.median(np.hypot(ctrl_dx - pred_x, ctrl_dy - pred_y)))
        ctrl_xy = None

    return {
        "ok": True,
        "dx0": float(cx[0]),
        "dy0": float(cy[0]),
        "coef_x": [float(c) for c in cx],
        "coef_y": [float(c) for c in cy],
        "sig_px": sig_px,
        "sig_mas": sig_px * PIXEL_SCALE_ARCSEC * 1000.0,
        "raw_med_offset_mas": float(np.median(np.hypot(ctrl_dx, ctrl_dy))) * PIXEL_SCALE_ARCSEC * 1000.0,
        "n_fit": n_fit,
        "ctrl_xy": ctrl_xy,
        "ctrl_dx": ctrl_dx if ctrl_xy is not None else None,
        "ctrl_dy": ctrl_dy if ctrl_xy is not None else None,
    }


def apply_shift(x: np.ndarray, y: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    if model.get("ctrl_xy") is not None and len(model["ctrl_xy"]) >= 20:
        ktree = cKDTree(model["ctrl_xy"])
        k_nb = min(15, max(7, len(model["ctrl_xy"]) // 10))
        _, idxs = ktree.query(np.column_stack([x, y]), k=k_nb)
        dx = np.median(model["ctrl_dx"][idxs], axis=1)
        dy = np.median(model["ctrl_dy"][idxs], axis=1)
        return x + dx, y + dy
    u_c = (x - 2500.0) / 2500.0
    v_c = (y - 2500.0) / 2500.0
    cx, cy = model["coef_x"], model["coef_y"]
    return x + (cx[0] + cx[1] * u_c + cx[2] * v_c), y + (cy[0] + cy[1] * u_c + cy[2] * v_c)


def forced_photometry_band(
    data: np.ndarray,
    err: np.ndarray,
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    sat_mask: np.ndarray,
    halo_mask: np.ndarray,
) -> dict:
    """Perform fast local-annulus forced aperture photometry (r=3 px core & r=5 px outer) at (x_pos, y_pos)."""
    n = len(x_pos)
    flux3 = np.full(n, np.nan, dtype=np.float64)
    err3 = np.full(n, np.nan, dtype=np.float64)
    flux5 = np.full(n, np.nan, dtype=np.float64)
    bkg_med = np.full(n, np.nan, dtype=np.float64)
    bkg_std = np.full(n, np.nan, dtype=np.float64)
    sat_flag = np.zeros(n, dtype=bool)
    halo_flag = np.zeros(n, dtype=bool)
    cov_flag = np.zeros(n, dtype=bool)

    h, w = data.shape
    in_b = (
        np.isfinite(x_pos) & np.isfinite(y_pos)
        & (x_pos >= R_ANN_OUT_PX + 2) & (x_pos <= w - R_ANN_OUT_PX - 3)
        & (y_pos >= R_ANN_OUT_PX + 2) & (y_pos <= h - R_ANN_OUT_PX - 3)
    )
    idx_in = np.where(in_b)[0]
    if len(idx_in) == 0:
        return {
            "flux3_raw": flux3, "err3_raw": err3, "flux5_raw": flux5,
            "bkg_mjysr": bkg_med, "bkg_rms_mjysr": bkg_std,
            "sat": sat_flag, "halo": halo_flag, "covered": cov_flag,
        }

    # Precompute circular masks inside a 29x29 local stamp (half=14)
    half = int(np.ceil(R_ANN_OUT_PX)) + 1  # 14
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    rr = np.hypot(xx, yy)
    ann_sel = (rr >= R_ANN_IN_PX) & (rr <= R_ANN_OUT_PX)
    core_check = rr <= 3.5

    pos = np.column_stack([x_pos[idx_in], y_pos[idx_in]])
    ap3 = CircularAperture(pos, r=R_CORE_PX)
    ap5 = CircularAperture(pos, r=R_OUTER_PX)

    # Photutils exact-subpixel aperture sums on finite-filled data
    finite_data = np.isfinite(data)
    data_zero = np.where(finite_data, data, 0.0)
    err_clean = np.where(np.isfinite(err) & (err > 0), err, 0.0)

    phot3 = aperture_photometry(data_zero, ap3, error=err_clean)
    phot5 = aperture_photometry(data_zero, ap5)
    raw_sum3 = phot3["aperture_sum"].data
    raw_err3 = phot3["aperture_sum_err"].data
    raw_sum5 = phot5["aperture_sum"].data

    area3 = ap3.area
    area5 = ap5.area

    for k, i_orig in enumerate(idx_in):
        ix = int(round(x_pos[i_orig]))
        iy = int(round(y_pos[i_orig]))
        stamp = data[iy - half : iy + half + 1, ix - half : ix + half + 1]
        core_vals = stamp[core_check]
        # Must have >= 90% finite pixels in core to be covered and non-saturated
        n_fin_core = np.sum(np.isfinite(core_vals))
        if n_fin_core < 0.90 * core_vals.size:
            sat_flag[i_orig] = bool(sat_mask[iy, ix])
            halo_flag[i_orig] = bool(halo_mask[iy, ix])
            continue
        cov_flag[i_orig] = True
        sat_flag[i_orig] = bool(sat_mask[iy, ix])
        halo_flag[i_orig] = bool(halo_mask[iy, ix])

        ann_vals = stamp[ann_sel]
        ann_vals = ann_vals[np.isfinite(ann_vals)]
        if ann_vals.size < 20:
            continue
        # Iterative 2.5-sigma clipping in tight local annulus (rejects neighbors & filament peaks!)
        med = float(np.median(ann_vals))
        mad = 1.4826 * float(np.median(np.abs(ann_vals - med)))
        if mad > 0:
            clipped = ann_vals[np.abs(ann_vals - med) < 2.5 * mad]
            if clipped.size >= 12:
                med = float(np.median(clipped))
                mad = 1.4826 * float(np.median(np.abs(clipped - med)))
        bkg_med[i_orig] = med
        bkg_std[i_orig] = mad
        f3 = raw_sum3[k] - med * area3
        f5 = raw_sum5[k] - med * area5
        # Total uncertainty combines pipeline pixel err + local sky RMS in aperture + sky-annulus mean err
        sky_var = (mad ** 2) * area3 * (1.0 + area3 / max(ann_vals.size, 1))
        e3 = np.sqrt(raw_err3[k] ** 2 + sky_var)
        flux3[i_orig] = f3
        err3[i_orig] = e3
        flux5[i_orig] = f5

    return {
        "flux3_raw": flux3,
        "err3_raw": err3,
        "flux5_raw": flux5,
        "bkg_mjysr": bkg_med,
        "bkg_rms_mjysr": bkg_std,
        "sat": sat_flag,
        "halo": halo_flag,
        "covered": cov_flag,
    }


def calibrate_aperture_correction(
    df_tile: pd.DataFrame,
    tile: str,
    filt: str,
    gaia_frame_wcs,
    shift_model: dict,
) -> tuple[float, dict]:
    """Derive empirical aperture correction (total_nJy / raw_flux3_MJysr) against clean L4 psf_flux stars."""
    l4_path = get_l4_cat_path(tile, filt)
    tbl = pq.read_table(
        l4_path,
        columns=["x_psf", "y_psf", "psf_flux", "psf_flux_err", "aper02_flux", "is_extended", "nn_distance", "psf_flags"],
    )
    xl4 = tbl["x_psf"].to_numpy(zero_copy_only=False)
    yl4 = tbl["y_psf"].to_numpy(zero_copy_only=False)
    pf = tbl["psf_flux"].to_numpy(zero_copy_only=False)
    pfe = tbl["psf_flux_err"].to_numpy(zero_copy_only=False)
    ext = tbl["is_extended"].to_numpy(zero_copy_only=False)
    nnd = tbl["nn_distance"].to_numpy(zero_copy_only=False)
    pflags = tbl["psf_flags"].to_numpy(zero_copy_only=False)

    ok_l4 = (
        (~ext) & (pflags == 0)
        & np.isfinite(xl4) & np.isfinite(yl4)
        & (pf > 1500.0) & (pf < 2e6) & (pfe > 0) & ((pf / pfe) >= 20)
        & (np.nan_to_num(nnd, nan=0.0) > 1.0)
    )
    # Match our forced-photometry positions (in this band's pixel frame!) to L4 (x_psf, y_psf)
    xb = df_tile[f"x_{filt}"].to_numpy()
    yb = df_tile[f"y_{filt}"].to_numpy()
    f3 = df_tile[f"flux3_raw_{filt}"].to_numpy()
    e3 = df_tile[f"err3_raw_{filt}"].to_numpy()
    sat = df_tile[f"sat_{filt}"].to_numpy()
    ok_ours = np.isfinite(xb) & np.isfinite(yb) & np.isfinite(f3) & (f3 > 10.0) & (e3 > 0) & ((f3 / e3) >= 20) & (~sat)

    # Fallback theoretical EE(r=3 px = 0.165") interpolated from STScI metadata EE(0.1", 0.2")
    default_ee = {"F062": 0.760, "F106": 0.720, "F146": 0.650, "F158": 0.590, "F213": 0.475}[filt]
    default_scale = NJY_PER_MJYSR_PX / default_ee

    if np.sum(ok_l4) < 10 or np.sum(ok_ours) < 10:
        return default_scale, {"n_calib": 0, "ee_emp": default_ee, "scatter_mag": np.nan, "scale": default_scale}

    tree = cKDTree(np.column_stack([xl4[ok_l4], yl4[ok_l4]]))
    dist, idx = tree.query(np.column_stack([xb[ok_ours], yb[ok_ours]]), distance_upper_bound=1.5)
    m = np.isfinite(dist) & (dist < 1.5)
    if np.sum(m) < 8:
        return default_scale, {"n_calib": int(np.sum(m)), "ee_emp": default_ee, "scatter_mag": np.nan, "scale": default_scale}

    pf_m = pf[ok_l4][idx[m]]
    f3_m = f3[ok_ours][m]
    ratios = pf_m / f3_m
    good_r = np.isfinite(ratios) & (ratios > 0.5 * default_scale) & (ratios < 2.0 * default_scale)
    if np.sum(good_r) < 8:
        return default_scale, {"n_calib": int(np.sum(good_r)), "ee_emp": default_ee, "scatter_mag": np.nan, "scale": default_scale}

    scale = float(np.median(ratios[good_r]))
    dm = -2.5 * np.log10((f3_m[good_r] * scale) / pf_m[good_r])
    scatter_mag = float(1.4826 * np.median(np.abs(dm - np.median(dm))))
    ee_emp = NJY_PER_MJYSR_PX / scale
    return scale, {
        "n_calib": int(np.sum(good_r)),
        "ee_emp": float(ee_emp),
        "scatter_mag": scatter_mag,
        "scale": scale,
    }


def load_tile_bands(tile: str) -> dict:
    """Read data, err and WCS of the five L3 coadds of one skycell."""
    raw = {}
    for filt in FILTERS:
        with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
            rom = af["roman"]
            raw[filt] = {
                "data": np.asarray(rom["data"], dtype=np.float32),
                "err": np.asarray(rom["err"], dtype=np.float32),
                "wcs": rom["meta"]["wcs"],
            }
    return raw


def process_tile(tile: str, gaia_df: pd.DataFrame, raw_bands: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Process one 5000x5000 skycell across all 5 bands.

    ``raw_bands`` (``{filter: {"data", "err", "wcs"}}``) replaces the on-disk coadds, so that the identical
    code path can be run on images with injected sources (review reanalysis, scripts 09+).
    """
    t0 = time.time()
    print(f"\n[Tile {tile} — {TILE_LABELS.get(tile, tile)}] Loading 5 L3 coadds...")

    # Load all 5 bands for this tile (data + err + wcs only; ~500 MB total)
    bands = {}
    for filt in FILTERS:
        if raw_bands is not None:
            data, err, wcs = raw_bands[filt]["data"], raw_bands[filt]["err"], raw_bands[filt]["wcs"]
        else:
            p = get_l3_path(tile, filt)
            with asdf.open(p, lazy_load=True, memmap=True) as af:
                rom = af["roman"]
                data = np.asarray(rom["data"], dtype=np.float32)
                err = np.asarray(rom["err"], dtype=np.float32)
                wcs = rom["meta"]["wcs"]
        bkg = fast_nebular_background(data)
        resid = np.where(np.isfinite(data), data - bkg, np.nan).astype(np.float32)
        rms = estimate_local_rms(resid)
        sat_mask, halo_mask = build_saturation_and_spike_mask(data, bkg)
        det = detect_clean_stars(data, bkg, rms, sat_mask, snr_thresh=5.5)
        if len(det) > 0:
            ix_d = np.clip(np.round(det["x"].to_numpy()).astype(int), 0, data.shape[1] - 1)
            iy_d = np.clip(np.round(det["y"].to_numpy()).astype(int), 0, data.shape[0] - 1)
            det["in_halo"] = halo_mask[iy_d, ix_d]
        bands[filt] = {
            "data": data, "err": err, "wcs": wcs,
            "bkg": bkg, "rms": rms,
            "sat_mask": sat_mask, "halo_mask": halo_mask,
            "det": det,
        }
        print(f"  {filt}: {len(det):5d} clean high-pass peaks | bkg_med={float(np.nanmedian(bkg)):6.2f} MJy/sr | rms_med={float(np.nanmedian(rms)):.3f}")

    # Step A: Lock F062 (or F106 where F062 is partial) directly to Gaia DR3 (epoch 2026.77)
    wcs_ref = bands["F062"]["wcs"]
    g_good = gaia_df[gaia_df["good_astrom"]]
    gx, gy = wcs_ref.world_to_pixel_values(g_good["ra_2026"].to_numpy(), g_good["dec_2026"].to_numpy())
    in_tile = np.isfinite(gx) & np.isfinite(gy) & (gx > 30) & (gx < 4970) & (gy > 30) & (gy < 4970)
    gx, gy = gx[in_tile], gy[in_tile]

    def _clean_reg_stars(det_df: pd.DataFrame, max_n: int = 1200) -> pd.DataFrame:
        sub = det_df[(~det_df["in_halo"]) & (det_df["peak_snr"] >= 8.0) & (det_df["sharp"] >= 2.2) & (det_df["round_val"].abs() < 0.45)]
        if len(sub) < 50:
            sub = det_df[(~det_df["in_halo"]) & (det_df["peak_snr"] >= 6.5)]
        if len(sub) > max_n:
            sub = sub.nlargest(max_n, "peak_snr")
        return sub

    # Fit F062 -> Gaia DR3 (shift from Gaia-predicted pixel to actual F062 star pixel)
    det062 = bands["F062"]["det"]
    hi062 = _clean_reg_stars(det062)
    m_gaia_062 = fit_2d_local_warp(gx, gy, hi062["x"].to_numpy(), hi062["y"].to_numpy(), max_search_px=8.0)

    # Also fit F106 -> Gaia DR3 directly (critical for x39y56 where F062 is 64.2% covered!)
    det106 = bands["F106"]["det"]
    hi106 = _clean_reg_stars(det106)
    m_gaia_106 = fit_2d_local_warp(gx, gy, hi106["x"].to_numpy(), hi106["y"].to_numpy(), max_search_px=12.0)

    def _strip_model(m: dict) -> dict:
        return {k: v for k, v in m.items() if k not in ("ctrl_xy", "ctrl_dx", "ctrl_dy")}

    # Use F062 as Gaia-locked frame unless F062 has <15 Gaia matches, else F106!
    if m_gaia_062["ok"] and m_gaia_062["n_fit"] >= 15:
        anchor_band = "F062"
        anchor_gaia_model = m_gaia_062
    else:
        anchor_band = "F106"
        anchor_gaia_model = m_gaia_106

    shift_gaia_to = {}
    shift_gaia_to[anchor_band] = anchor_gaia_model

    det_anc = bands[anchor_band]["det"]
    dx_a, dy_a = apply_shift(det_anc["x"].to_numpy(), det_anc["y"].to_numpy(), anchor_gaia_model)
    x_anc_gaia = 2 * det_anc["x"].to_numpy() - dx_a
    y_anc_gaia = 2 * det_anc["y"].to_numpy() - dy_a

    reg_order = [b for b in ["F062", "F106", "F158", "F146", "F213"] if b != anchor_band]
    ref_x_pool = {f: None for f in FILTERS}
    ref_y_pool = {f: None for f in FILTERS}
    ref_clean_mask = {f: None for f in FILTERS}
    ref_x_pool[anchor_band] = x_anc_gaia
    ref_y_pool[anchor_band] = y_anc_gaia
    ref_clean_mask[anchor_band] = (~det_anc["in_halo"].to_numpy()) & (det_anc["peak_snr"].to_numpy() >= 8.0)

    astrom_report = {
        "tile": tile,
        "anchor_band": anchor_band,
        "gaia_to_anchor": _strip_model(anchor_gaia_model),
        "bands": {anchor_band: _strip_model(anchor_gaia_model)},
    }

    for filt in reg_order:
        det_b = bands[filt]["det"]
        hi_b = _clean_reg_stars(det_b, max_n=1200)
        if filt == "F062":
            prev = "F106"
        elif filt == "F106":
            prev = "F062"
        elif filt == "F158":
            prev = "F106"
        elif filt == "F146":
            prev = "F158"
        else:
            prev = "F158"
        cm = ref_clean_mask[prev]
        xr = ref_x_pool[prev][cm]
        yr = ref_y_pool[prev][cm]
        if prev != anchor_band and ref_x_pool[anchor_band] is not None:
            cma = ref_clean_mask[anchor_band]
            xr = np.concatenate([xr, ref_x_pool[anchor_band][cma]])
            yr = np.concatenate([yr, ref_y_pool[anchor_band][cma]])
        model = fit_2d_local_warp(xr, yr, hi_b["x"].to_numpy(), hi_b["y"].to_numpy(), max_search_px=12.0)
        shift_gaia_to[filt] = model
        astrom_report["bands"][filt] = _strip_model(model)
        sx, sy = apply_shift(det_b["x"].to_numpy(), det_b["y"].to_numpy(), model)
        ref_x_pool[filt] = 2 * det_b["x"].to_numpy() - sx
        ref_y_pool[filt] = 2 * det_b["y"].to_numpy() - sy
        ref_clean_mask[filt] = (~det_b["in_halo"].to_numpy()) & (det_b["peak_snr"].to_numpy() >= 8.0)
        print(
            f"  [Reg {filt} vs {prev}->Gaia] dx0={model['dx0']:+6.2f} px, dy0={model['dy0']:+6.2f} px | "
            f"raw_off={model.get('raw_med_offset_mas', np.nan):5.1f} mas -> local_resid={model.get('sig_mas', np.nan):4.1f} mas (N={model['n_fit']})"
        )

    # Step B: Build master NIR+Optical union point-source list in Gaia-locked pixel coordinates!
    # Anchor primarily on F213 + F158 (plus F146 + F106 + F062 detections) so we capture:
    #  - deeply embedded / cool brown dwarfs seen in F213+F158 (or F158+F146)
    #  - blue unreddened ONC/foreground stars seen in F062+F106
    # Require either detection in >=2 bands within 2.0 px (0.11") OR single-band SNR>=12 in F213/F158 (vetted later)
    master_x = []
    master_y = []
    master_nbands = []
    master_det_flags = []  # bitmask F062=1, F106=2, F146=4, F158=8, F213=16
    master_sharp = []
    master_round = []
    master_psnr = []

    # Start from F213, merge F158, F146, F106, F062 into unique sources within 2.2 px (0.12")
    merge_order = [("F213", 16), ("F158", 8), ("F146", 4), ("F106", 2), ("F062", 1)]
    pts_xy = np.empty((0, 2), dtype=np.float64)
    det_bits = np.empty(0, dtype=np.int32)
    best_snr = np.empty(0, dtype=np.float32)
    best_sharp = np.empty(0, dtype=np.float32)
    best_round = np.empty(0, dtype=np.float32)

    for filt, bit in merge_order:
        xg = ref_x_pool[filt]
        yg = ref_y_pool[filt]
        det_b = bands[filt]["det"]
        psnr = det_b["peak_snr"].to_numpy()
        sh = det_b["sharp"].to_numpy()
        rd = det_b["round_val"].to_numpy()
        if len(xg) == 0:
            continue
        if len(pts_xy) == 0:
            pts_xy = np.column_stack([xg, yg])
            det_bits = np.full(len(xg), bit, dtype=np.int32)
            best_snr = psnr.copy()
            best_sharp = sh.copy()
            best_round = rd.copy()
        else:
            tree = cKDTree(pts_xy)
            dist, idx = tree.query(np.column_stack([xg, yg]), distance_upper_bound=2.2)
            matched = np.isfinite(dist) & (dist < 2.2)
            # Update bitmask of matched existing sources
            for m_i in np.unique(idx[matched]):
                det_bits[m_i] |= bit
            # Append unmatched new sources
            unm = ~matched
            if np.any(unm):
                pts_xy = np.vstack([pts_xy, np.column_stack([xg[unm], yg[unm]])])
                det_bits = np.concatenate([det_bits, np.full(np.sum(unm), bit, dtype=np.int32)])
                best_snr = np.concatenate([best_snr, psnr[unm]])
                best_sharp = np.concatenate([best_sharp, sh[unm]])
                best_round = np.concatenate([best_round, rd[unm]])

    # Count how many bands detected each source independently
    n_det_bands = (
        ((det_bits & 1) > 0).astype(int)
        + ((det_bits & 2) > 0).astype(int)
        + ((det_bits & 4) > 0).astype(int)
        + ((det_bits & 8) > 0).astype(int)
        + ((det_bits & 16) > 0).astype(int)
    )
    # Keep sources detected in >= 2 bands OR strong (>= 12 sigma) single-band F213/F158 detections
    keep_master = (n_det_bands >= 2) | ((((det_bits & 24) > 0)) & (best_snr >= 12.0))
    pts_xy = pts_xy[keep_master]
    det_bits = det_bits[keep_master]
    n_det_bands = n_det_bands[keep_master]
    best_snr = best_snr[keep_master]
    best_sharp = best_sharp[keep_master]
    best_round = best_round[keep_master]

    # Convert Gaia-locked pixel positions to true ICRS (ra, dec) via wcs_ref!
    ra_true, dec_true = wcs_ref.pixel_to_world_values(pts_xy[:, 0], pts_xy[:, 1])
    df = pd.DataFrame({
        "tile": tile,
        "x_gaia": pts_xy[:, 0],
        "y_gaia": pts_xy[:, 1],
        "ra": ra_true,
        "dec": dec_true,
        "det_bits": det_bits,
        "n_det_bands": n_det_bands,
        "det_peak_snr": best_snr,
        "det_sharp": best_sharp,
        "det_round": best_round,
    })

    # Step C: Simultaneous 5-band forced local-annulus photometry at exact registered sub-pixel positions!
    calib_info = {}
    for filt in FILTERS:
        xb, yb = apply_shift(pts_xy[:, 0], pts_xy[:, 1], shift_gaia_to[filt])
        # Snap detected stars cleanly onto their sub-pixel peak centroid within 2.0 px (0.11") to eliminate any SCA-edge aperture loss;
        # undetected / dropout sources stay strictly at the exact local-warp prediction for unbiased 3-sigma upper limits!
        det_b = bands[filt]["det"]
        if len(det_b) > 0:
            dtree = cKDTree(np.column_stack([det_b["x"].to_numpy(), det_b["y"].to_numpy()]))
            ddist, didx = dtree.query(np.column_stack([xb, yb]), distance_upper_bound=2.0)
            snap = np.isfinite(ddist) & (ddist < 2.0)
            xb = np.where(snap, det_b["x"].to_numpy()[np.minimum(didx, len(det_b) - 1)], xb)
            yb = np.where(snap, det_b["y"].to_numpy()[np.minimum(didx, len(det_b) - 1)], yb)
        df[f"x_{filt}"] = xb
        df[f"y_{filt}"] = yb
        res = forced_photometry_band(
            bands[filt]["data"],
            bands[filt]["err"],
            xb, yb,
            bands[filt]["sat_mask"],
            bands[filt]["halo_mask"],
        )
        df[f"flux3_raw_{filt}"] = res["flux3_raw"]
        df[f"err3_raw_{filt}"] = res["err3_raw"]
        df[f"flux5_raw_{filt}"] = res["flux5_raw"]
        df[f"bkg_{filt}"] = res["bkg_mjysr"]
        df[f"sat_{filt}"] = res["sat"]
        df[f"halo_{filt}"] = res["halo"]
        df[f"cov_{filt}"] = res["covered"]

        # Empirical aperture correction onto exact RomanCAL 1.2.0 AB system (nJy)
        scale, cinfo = calibrate_aperture_correction(df, tile, filt, wcs_ref, shift_gaia_to[filt])
        calib_info[filt] = cinfo
        f_njy = res["flux3_raw"] * scale
        e_njy = res["err3_raw"] * scale
        snr = np.where((e_njy > 0) & np.isfinite(f_njy), f_njy / e_njy, np.nan)
        mag = np.where((f_njy > 0) & (snr >= 3.0), AB_ZP_NJY - 2.5 * np.log10(np.where(f_njy > 0, f_njy, 1.0)), np.nan)
        emag = np.where((f_njy > 0) & (snr >= 3.0), 1.085736 / snr, np.nan)
        # Calibrated 3-sigma upper limit (for optical dropouts!)
        lim3 = np.where((e_njy > 0) & np.isfinite(e_njy) & res["covered"], AB_ZP_NJY - 2.5 * np.log10(3.0 * np.where(e_njy > 0, e_njy, 1.0)), np.nan)
        # Concentration index C35 = flux(r=3px)/flux(r=5px) for star/extended classification
        c35 = np.where((res["flux3_raw"] > 0) & (res["flux5_raw"] > 0) & (snr >= 5.0), res["flux3_raw"] / res["flux5_raw"], np.nan)

        df[f"flux_{filt}"] = f_njy
        df[f"flux_err_{filt}"] = e_njy
        df[f"snr_{filt}"] = snr
        df[f"mag_{filt}"] = mag
        df[f"mag_err_{filt}"] = emag
        df[f"lim3_{filt}"] = lim3
        df[f"c35_{filt}"] = c35

    astrom_report["calib"] = calib_info
    n_all5 = int(np.sum((df["snr_F062"] >= 5) & (df["snr_F106"] >= 5) & (df["snr_F146"] >= 5) & (df["snr_F158"] >= 5) & (df["snr_F213"] >= 5)))
    n_nir4 = int(np.sum((df["snr_F106"] >= 5) & (df["snr_F146"] >= 5) & (df["snr_F158"] >= 5) & (df["snr_F213"] >= 5)))
    n_drop = int(np.sum((df["snr_F158"] >= 5) & (df["snr_F213"] >= 5) & (df["cov_F062"]) & (~(df["snr_F062"] >= 3))))
    print(
        f"  [Done {tile} in {time.time() - t0:.1f}s] Master sources={len(df):5d} | "
        f"5-band(SNR>=5)={n_all5:4d} | 4-NIR={n_nir4:4d} | F062-dropouts(F158+F213)={n_drop:4d}"
    )

    # Free memory explicitly before next tile
    del bands
    gc.collect()
    return df, astrom_report


def apply_global_aperture_scales(df_all: pd.DataFrame, global_ee: dict) -> pd.DataFrame:
    """Put raw r=3 px aperture sums on the AB nJy scale with one aperture correction per filter."""
    for filt in FILTERS:
        g_scale = float(global_ee[filt]["scale_njy_per_mjysr"])
        f_njy = df_all[f"flux3_raw_{filt}"].to_numpy() * g_scale
        e_njy = df_all[f"err3_raw_{filt}"].to_numpy() * g_scale
        cov = df_all[f"cov_{filt}"].to_numpy()
        snr = np.where((e_njy > 0) & np.isfinite(f_njy), f_njy / e_njy, np.nan)
        mag = np.where((f_njy > 0) & (snr >= 3.0), AB_ZP_NJY - 2.5 * np.log10(np.where(f_njy > 0, f_njy, 1.0)), np.nan)
        emag = np.where((f_njy > 0) & (snr >= 3.0), 1.085736 / snr, np.nan)
        lim3 = np.where((e_njy > 0) & np.isfinite(e_njy) & cov, AB_ZP_NJY - 2.5 * np.log10(3.0 * np.where(e_njy > 0, e_njy, 1.0)), np.nan)
        df_all[f"flux_{filt}"] = f_njy
        df_all[f"flux_err_{filt}"] = e_njy
        df_all[f"snr_{filt}"] = snr
        df_all[f"mag_{filt}"] = mag
        df_all[f"mag_err_{filt}"] = emag
        df_all[f"lim3_{filt}"] = lim3
    return df_all


def deduplicate_and_enrich(df_all: pd.DataFrame, gaia_df: pd.DataFrame, c35_locus: dict | None = None) -> pd.DataFrame:
    """Deduplicate skycell overlap strips (~10\" overlap), cross-match Gaia DR3, and add Orion geometry columns.

    ``c35_locus`` (``{filter: value}``) fixes the stellar concentration loci instead of re-deriving them, so a
    control field or an injection run is classified with the science-field calibration.
    """
    # Sort so higher number of covered+detected bands and farther from tile border wins in overlap strips
    edge_dist = np.minimum.reduce([
        df_all["x_gaia"].to_numpy(),
        5000.0 - df_all["x_gaia"].to_numpy(),
        df_all["y_gaia"].to_numpy(),
        5000.0 - df_all["y_gaia"].to_numpy(),
    ])
    df_all = df_all.copy()
    df_all["edge_dist_px"] = edge_dist
    n_snr5 = sum((df_all[f"snr_{f}"].fillna(0) >= 5.0).astype(int) for f in FILTERS)
    df_all["n_snr5"] = n_snr5
    df_all["priority"] = df_all["n_snr5"] * 10000.0 + np.minimum(edge_dist, 1000.0)
    df_all = df_all.sort_values("priority", ascending=False).reset_index(drop=True)

    # Deduplicate sources within 0.20" across adjacent tiles
    sc = SkyCoord(df_all["ra"].to_numpy() * u.deg, df_all["dec"].to_numpy() * u.deg)
    i1, i2, sep, _ = search_around_sky(sc, sc, 0.20 * u.arcsec)
    keep = np.ones(len(df_all), dtype=bool)
    for a, b in zip(i1, i2):
        if a < b and keep[a] and keep[b]:
            keep[b] = False  # a has higher priority (sorted descending)
    n_dup = int(np.sum(~keep))
    df = df_all[keep].reset_index(drop=True)
    print(f"\n[Deduplicate] Removed {n_dup} skycell-overlap duplicates -> {len(df)} unique Orion M42 sources.")

    # Nearest-neighbor distance within our master catalog
    sc_u = SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg)
    idx_nn, sep_nn, _ = sc_u.match_to_catalog_sky(sc_u, nthneighbor=2)
    df["nn_arcsec"] = sep_nn.arcsec
    df["nn_au"] = df["nn_arcsec"] * DISTANCE_PC

    # Projected radial distance from Trapezium (theta1 Ori C)
    sc_trap = SkyCoord(TRAP_RA * u.deg, TRAP_DEC * u.deg)
    sep_trap = sc_u.separation(sc_trap)
    df["r_trap_arcsec"] = sep_trap.arcsec
    df["r_trap_pc"] = sep_trap.radian * DISTANCE_PC
    df["pa_trap_deg"] = sc_trap.position_angle(sc_u).deg

    # Star vs extended morphology flag from empirical C35 concentration in F158 & F213
    # Measure stellar locus median C35 from bright clean stars
    for filt in ("F158", "F213", "F106"):
        clean = (df[f"snr_{filt}"] >= 25) & (df[f"mag_{filt}"] >= 16.5) & (df[f"mag_{filt}"] <= 20.5) & (~df[f"sat_{filt}"])
        med_c = float(df.loc[clean, f"c35_{filt}"].median()) if np.any(clean) else 0.78
        mad_c = float(1.4826 * np.median(np.abs(df.loc[clean, f"c35_{filt}"].dropna() - med_c))) if np.any(clean) else 0.05
        if c35_locus is not None:
            med_c = float(c35_locus[filt])
        df[f"c35_locus_{filt}"] = med_c
        print(f"  [Morphology {filt}] Stellar C35 (r3/r5) locus = {med_c:.3f} +/- {mad_c:.3f}")

    # Compact point-like criterion: within stellar concentration band in F158 or F213
    c158_ok = (df["c35_F158"] >= (df["c35_locus_F158"] - 0.14)) & (df["c35_F158"] <= 1.15)
    c213_ok = (df["c35_F213"] >= (df["c35_locus_F213"] - 0.14)) & (df["c35_F213"] <= 1.15)
    # Faint stars (SNR 5-15) have noisier C35; allow slightly wider bound if det_sharp > 1.8
    df["is_point_like"] = (
        (c158_ok | c213_ok)
        | ((df["det_sharp"] >= 1.8) & (df["det_round"].abs() < 0.55) & ((df["c35_F158"].fillna(0.75) >= 0.55) | (df["c35_F213"].fillna(0.75) >= 0.50)))
    )
    df["is_compact_extended"] = (
        (~df["is_point_like"])
        & ((df["c35_F158"].fillna(99) < (df["c35_locus_F158"] - 0.14)) | (df["c35_F213"].fillna(99) < (df["c35_locus_F213"] - 0.14)))
    )

    # Cross-match to Gaia DR3 (epoch 2026.77, within 0.25")
    cg = SkyCoord(gaia_df["ra_2026"].to_numpy() * u.deg, gaia_df["dec_2026"].to_numpy() * u.deg)
    idx_g, sep_g, _ = sc_u.match_to_catalog_sky(cg)
    m_g = sep_g < 0.25 * u.arcsec
    df["gaia_matched"] = m_g
    df["gaia_sep_mas"] = np.where(m_g, sep_g.arcsec * 1000.0, np.nan)
    for col in ["source_id", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "phot_g_mean_mag", "bp_rp", "ruwe"]:
        vals = gaia_df[col].to_numpy()[idx_g]
        df[f"gaia_{col}"] = np.where(m_g, vals, np.nan)

    # Kinematic ONC membership flag for Gaia-matched stars!
    # Canonical ONC: parallax ~ 2.50 mas (d ~ 400 pc), pmra ~ +1.4 +/- 1.5 mas/yr, pmdec ~ +0.2 +/- 1.5 mas/yr
    plx = df["gaia_parallax"]
    plx_e = df["gaia_parallax_error"]
    pm_dist = np.hypot(df["gaia_pmra"] - 1.4, df["gaia_pmdec"] - 0.2)
    df["gaia_onc_member"] = (
        df["gaia_matched"]
        & (plx > 1.8) & (plx < 3.4)
        & (pm_dist < 3.5)
        & (df["gaia_ruwe"].fillna(99) < 2.0)
    )
    df["gaia_foreground"] = df["gaia_matched"] & (plx > 3.8) & ((plx / np.maximum(plx_e, 0.01)) > 5.0)
    df["gaia_background"] = df["gaia_matched"] & (plx < 1.5) & ((plx / np.maximum(plx_e, 0.01)) > 3.0)

    # Add convenient colors
    df["col_062_106"] = df["mag_F062"] - df["mag_F106"]
    df["col_062_158"] = df["mag_F062"] - df["mag_F158"]
    df["col_106_158"] = df["mag_F106"] - df["mag_F158"]
    df["col_158_213"] = df["mag_F158"] - df["mag_F213"]
    df["col_106_213"] = df["mag_F106"] - df["mag_F213"]
    df["col_146_158"] = df["mag_F146"] - df["mag_F158"]
    df["col_106_146"] = df["mag_F106"] - df["mag_F146"]
    df["col_146_213"] = df["mag_F146"] - df["mag_F213"]
    df["source_id"] = np.arange(1, len(df) + 1, dtype=np.int64)

    n_gm = int(df["gaia_matched"].sum())
    med_gsep = float(df.loc[df["gaia_matched"], "gaia_sep_mas"].median()) if n_gm else np.nan
    print(
        f"[Gaia DR3 Match] Matched {n_gm}/{len(gaia_df)} Gaia stars (<0.25\") | "
        f"median sep = {med_gsep:.1f} mas | "
        f"ONC members={int(df['gaia_onc_member'].sum())}, FG={int(df['gaia_foreground'].sum())}, BG={int(df['gaia_background'].sum())}"
    )
    return df


def make_phase1_figures(df: pd.DataFrame, reports: list[dict]) -> None:
    """Generate Phase 1 QA & diagnostic figures."""
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # Figure 1: Spatial footprint, source density, Gaia ONC members, and landmarks
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    ax = axes[0]
    pt = df[df["is_point_like"] & (df["snr_F213"] >= 5)]
    hb = ax.hexbin(pt["ra"], pt["dec"], gridsize=65, cmap="inferno", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log10(Point Sources per Hexbin, F213 SNR≥5)")
    # Overlay Gaia ONC kinematic members
    onc = df[df["gaia_onc_member"]]
    ax.scatter(onc["ra"], onc["dec"], s=8, facecolors="none", edgecolors="cyan", lw=0.6, alpha=0.65, label=f"Gaia DR3 ONC members (N={len(onc)})")
    # Overlay landmarks
    for name, (lra, ldec) in LANDMARKS.items():
        ax.scatter([lra], [ldec], s=48, marker="*", color="lime", edgecolor="black", lw=0.5, zorder=10)
        ax.annotate(name, (lra, ldec), xytext=(4, 4), textcoords="offset points", color="white",
                    fontsize=7.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))
    ax.invert_xaxis()
    ax.set_xlabel("Right Ascension (deg, ICRS)")
    ax.set_ylabel("Declination (deg, ICRS)")
    ax.set_title("Orion M42 3×2 Core: Vetted F213 Point-Source Density & Landmarks")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.8)

    # Right panel: Astrometric offsets BEFORE vs AFTER piecewise registration
    ax2 = axes[1]
    tiles_u = [r["tile"] for r in reports]
    y_pos = np.arange(len(tiles_u))
    colors = {"F062": "#1f77b4", "F106": "#2ca02c", "F146": "#9467bd", "F158": "#ff7f0e", "F213": "#d62728"}
    offsets_x = np.linspace(-0.30, 0.30, len(FILTERS))
    for k, filt in enumerate(FILTERS):
        raw_vals = [r["bands"][filt].get("raw_med_offset_mas", np.nan) for r in reports]
        res_vals = [r["bands"][filt].get("sig_mas", np.nan) for r in reports]
        ax2.scatter(raw_vals, y_pos + offsets_x[k], marker="x", s=55, color=colors[filt], alpha=0.75)
        ax2.scatter(res_vals, y_pos + offsets_x[k], marker="o", s=55, color=colors[filt], edgecolor="black", lw=0.5, label=filt)
        for rv, sv, yp in zip(raw_vals, res_vals, y_pos + offsets_x[k]):
            if np.isfinite(rv) and np.isfinite(sv):
                ax2.plot([sv, rv], [yp, yp], color=colors[filt], alpha=0.45, lw=1.2)
    ax2.axvline(30.0, color="gray", ls="--", lw=1.0, label="30 mas target")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{t}\n({TILE_LABELS[t]})" for t in tiles_u], fontsize=8)
    ax2.set_xlabel("Astrometric Offset / Residual vs. Gaia DR3 Frame (mas)")
    ax2.set_title("Commissioning WCS Alignment: Raw (×) → Registered (●)", fontsize=10.5)
    ax2.set_xlim(0, max(380, ax2.get_xlim()[1]))
    ax2.legend(loc="lower right", fontsize=8, ncol=2)
    ax2.grid(axis="x", alpha=0.3)

    fig.savefig(FIG_DIR / "fig01_footprint_and_astrometry_qa.png")
    plt.close(fig)

    # Figure 2: Photometric Depth (5-band magnitude distributions + 3-sigma limits in Trapezium vs West Outskirts)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)

    ax = axes[0]
    bins = np.linspace(12.5, 27.0, 58)
    for filt in FILTERS:
        m = df.loc[df["is_point_like"] & (df[f"snr_{filt}"] >= 5) & (~df[f"sat_{filt}"]), f"mag_{filt}"].dropna()
        ax.hist(m, bins=bins, histtype="step", lw=1.8, color=colors[filt], label=f"{filt} (N={len(m):,}, med={m.median():.2f})")
    ax.set_xlabel("AB Magnitude (Total, RomanCAL 1.2.0 scale)")
    ax.set_ylabel("Vetted Point Sources per 0.25 mag Bin")
    ax.set_title("5-Band Point-Source Luminosity Distribution Across M42 Core")
    ax.set_yscale("log")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Right: 3-sigma depth vs radial distance from Trapezium (shows nebular glare effect clearly!)
    ax2 = axes[1]
    r_bins = np.linspace(0.0, 0.95, 16)
    r_cen = 0.5 * (r_bins[:-1] + r_bins[1:])
    for filt in FILTERS:
        med_lim = []
        for r0, r1 in zip(r_bins[:-1], r_bins[1:]):
            sub = df.loc[(df["r_trap_pc"] >= r0) & (df["r_trap_pc"] < r1) & df[f"cov_{filt}"], f"lim3_{filt}"].dropna()
            med_lim.append(sub.median() if len(sub) >= 10 else np.nan)
        ax2.plot(r_cen, med_lim, marker="o", lw=1.8, color=colors[filt], label=filt)
    ax2.set_xlabel("Projected Distance from θ¹ Ori C (pc, at d = 400 pc)")
    ax2.set_ylabel("Median 3σ Point-Source Depth (AB mag)")
    ax2.set_title("Photometric Depth vs. Radius from Trapezium (Nebular Glare Profile)")
    ax2.set_ylim(18.5, 27.5)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(alpha=0.3)

    fig.savefig(FIG_DIR / "fig02_photometric_depth_and_qa.png")
    plt.close(fig)
    print(f"[Figures] Saved fig01 and fig02 in {FIG_DIR}")


def main() -> None:
    t_start = time.time()
    ensure_dirs()
    gaia_df = pd.read_parquet(DERIVED_DIR / "gaia_dr3_orion_core.parquet")

    tile_dfs = []
    reports = []
    for tile in TILES:
        df_t, rep_t = process_tile(tile, gaia_df)
        tile_dfs.append(df_t)
        reports.append(rep_t)

    df_all = pd.concat(tile_dfs, ignore_index=True)

    # Apply UNIFORM global per-filter aperture correction across all 6 tiles (eliminates tile-to-tile ZP jitter!)
    global_ee = {}
    print("\n[Global Calibration] Computing uniform per-filter EE(r=3.0 px = 0.165\") across all 6 tiles:")
    for filt in FILTERS:
        # Weighted median of valid per-tile empirical scales (n_calib >= 15 and 0.35 <= ee_emp <= 0.92)
        valid_scales = [
            r["calib"][filt]["scale"]
            for r in reports
            if r["calib"][filt]["n_calib"] >= 15 and 0.35 <= r["calib"][filt]["ee_emp"] <= 0.92
        ]
        if valid_scales:
            g_scale = float(np.median(valid_scales))
        else:
            default_ee = {"F062": 0.80, "F106": 0.74, "F146": 0.71, "F158": 0.65, "F213": 0.52}[filt]
            g_scale = NJY_PER_MJYSR_PX / default_ee
        g_ee = NJY_PER_MJYSR_PX / g_scale
        global_ee[filt] = {"scale_njy_per_mjysr": g_scale, "ee_r3px": g_ee, "n_tiles_used": len(valid_scales)}
        print(f"  {filt}: global EE(r=0.165\") = {g_ee:.3f} (scale = {g_scale:.2f} nJy/(MJy/sr·px), from {len(valid_scales)} tiles)")

    df_all = apply_global_aperture_scales(df_all, global_ee)
    df_master = deduplicate_and_enrich(df_all, gaia_df)

    # Save full master catalog to Derived/ (external drive, never committed to Git)
    out_parquet = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df_master.to_parquet(out_parquet, index=False)
    print(f"\n[Saved] Master 5-band catalog: {out_parquet} ({len(df_master):,} sources, {len(df_master.columns)} cols)")

    # Save lightweight QA summary JSON & CSV to repo outputs/tables/
    summary = {
        "n_total_unique": int(len(df_master)),
        "n_point_like": int(df_master["is_point_like"].sum()),
        "n_compact_extended": int(df_master["is_compact_extended"].sum()),
        "n_5band_snr5": int(np.sum((df_master["snr_F062"] >= 5) & (df_master["snr_F106"] >= 5) & (df_master["snr_F146"] >= 5) & (df_master["snr_F158"] >= 5) & (df_master["snr_F213"] >= 5))),
        "n_4nir_snr5": int(np.sum((df_master["snr_F106"] >= 5) & (df_master["snr_F146"] >= 5) & (df_master["snr_F158"] >= 5) & (df_master["snr_F213"] >= 5))),
        "n_f062_dropout_f158_f213": int(np.sum(df_master["is_point_like"] & (df_master["snr_F158"] >= 5) & (df_master["snr_F213"] >= 5) & df_master["cov_F062"] & (~(df_master["snr_F062"] >= 3)))),
        "n_gaia_matched": int(df_master["gaia_matched"].sum()),
        "gaia_median_sep_mas": float(df_master.loc[df_master["gaia_matched"], "gaia_sep_mas"].median()),
        "n_gaia_onc_members": int(df_master["gaia_onc_member"].sum()),
        "per_band_point_snr5": {
            f: int(np.sum(df_master["is_point_like"] & (df_master[f"snr_{f}"] >= 5) & (~df_master[f"sat_{f}"])))
            for f in FILTERS
        },
        "per_band_median_3sig_lim": {
            f: float(df_master.loc[df_master[f"cov_{f}"], f"lim3_{f}"].median())
            for f in FILTERS
        },
        "per_band_quiet_3sig_lim_x41y56": {
            f: float(df_master.loc[(df_master["tile"] == "083m06x41y56") & df_master[f"cov_{f}"], f"lim3_{f}"].median())
            for f in FILTERS
        },
        "global_aperture_calibration": global_ee,
        "tile_reports": reports,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    with open(TABLE_DIR / "phase1_qa_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    make_phase1_figures(df_master, reports)
    print(f"\n=== PHASE 1 COMPLETE in {time.time() - t_start:.1f}s ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tile_reports"}, indent=2))


if __name__ == "__main__":
    main()
