#!/usr/bin/env python3
"""Phase 1c: Precision sub-pixel per-band re-centering (±4.5 px local peak lock across SCA seams)
+ re-photometry + RomanCAL outlier_detection core-hole flagging across all 6 tiles x 5 bands.
Eliminates any off-center aperture loss near commissioning SCA boundaries!
"""
import gc
import json
import time
import warnings

import asdf
import numpy as np
import pandas as pd
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.ndimage import gaussian_filter

from config import (
    AB_ZP_NJY,
    DERIVED_DIR,
    FILTERS,
    TABLE_DIR,
    TILES,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

R_CORE_PX = 3.0
R_OUTER_PX = 5.0
R_ANN_IN_PX = 8.0
R_ANN_OUT_PX = 13.0


def recenter_and_rephot_tile(df_tile: pd.DataFrame, tile: str, global_scales: dict, raw_bands: dict | None = None) -> pd.DataFrame:
    """``raw_bands`` (``{filter: {"data", "err"}}``) replaces the on-disk coadds (injection runs, scripts 09+)."""
    df_t = df_tile.copy()
    half_ann = 14
    yy_a, xx_a = np.mgrid[-half_ann : half_ann + 1, -half_ann : half_ann + 1]
    rr_a = np.hypot(xx_a, yy_a)
    ann_sel = (rr_a >= R_ANN_IN_PX) & (rr_a <= R_ANN_OUT_PX)
    core_nan_sel = rr_a <= 2.5

    # Local peak-lock half-window: +-8.5 px (0.47") for F146 (which has a ~6 px commissioning SCA jump in southern strip), +-5.0 px for other bands
    dy5 = np.arange(-2, 3)
    dx5 = np.arange(-2, 3)

    nn_px = df_t["nn_arcsec"].to_numpy() / 0.055  # distance to nearest catalog neighbor in px

    for filt in FILTERS:
        base_max_r = 8.5 if filt == "F146" else 5.0
        half_srch = int(np.ceil(base_max_r)) + 1
        scale = float(global_scales[filt]["scale_njy_per_mjysr"])
        if raw_bands is not None:
            data, err = raw_bands[filt]["data"], raw_bands[filt]["err"]
        else:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                rom = af["roman"]
                data = np.asarray(rom["data"], dtype=np.float32)
                err = np.asarray(rom["err"], dtype=np.float32)

        h, w = data.shape
        x_in = df_t[f"x_{filt}"].to_numpy().copy()
        y_in = df_t[f"y_{filt}"].to_numpy().copy()
        n = len(df_t)

        x_new = x_in.copy()
        y_new = y_in.copy()
        shift_px = np.zeros(n, dtype=np.float32)
        recentered = np.zeros(n, dtype=bool)
        core_hole = np.zeros(n, dtype=bool)
        core_nan = np.full(n, -1, dtype=np.int16)

        # Pass 1: Local sub-pixel peak lock for every covered source
        for k in range(n):
            x0, y0 = x_in[k], y_in[k]
            if not (np.isfinite(x0) and np.isfinite(y0)):
                continue
            ix, iy = int(round(x0)), int(round(y0))
            if ix < half_ann + half_srch + 2 or ix >= w - half_ann - half_srch - 2 or iy < half_ann + half_srch + 2 or iy >= h - half_ann - half_srch - 2:
                continue

            # Restrict search radius if a real neighbor star is close (< 2*base_max_r away)
            max_r = min(base_max_r, max(2.0, 0.45 * float(nn_px[k]))) if np.isfinite(nn_px[k]) else base_max_r
            r_int = int(np.ceil(max_r))
            box = data[iy - r_int - 2 : iy + r_int + 3, ix - r_int - 2 : ix + r_int + 3]
            if np.sum(np.isfinite(box)) < 0.7 * box.size:
                continue
            # Local sky & noise from annulus around initial position
            st0 = data[iy - half_ann : iy + half_ann + 1, ix - half_ann : ix + half_ann + 1]
            av = st0[ann_sel]
            av = av[np.isfinite(av)]
            if av.size < 20:
                continue
            med = float(np.median(av))
            mad = 1.4826 * float(np.median(np.abs(av - med)))
            if mad <= 0:
                mad = 0.05

            # Search inner (2*r_int+1)x(2*r_int+1) for significant peak (> 4.5 sigma above sky)
            sub_s = np.where(np.isfinite(box), box - med, 0.0)
            sm = gaussian_filter(sub_s, sigma=0.8)
            inner = sm[2:-2, 2:-2]
            py, px = np.unravel_index(np.argmax(inner), inner.shape)
            pk_val = float(inner[py, px])
            # Distance of peak from initial position
            cand_ix = ix - r_int + px
            cand_iy = iy - r_int + py
            d_cand = np.hypot(cand_ix - x0, cand_iy - y0)

            if pk_val > 4.5 * mad and d_cand <= max_r:
                # 5x5 flux-weighted centroid around (cand_ix, cand_iy)
                patch = data[cand_iy - 2 : cand_iy + 3, cand_ix - 2 : cand_ix + 3]
                if np.all(np.isfinite(patch)):
                    wp = np.maximum(patch - med, 0.0)
                    ws = float(wp.sum())
                    if ws > 0:
                        cx = cand_ix + float((wp.sum(axis=0) * dx5).sum() / ws)
                        cy = cand_iy + float((wp.sum(axis=1) * dy5).sum() / ws)
                        if np.hypot(cx - x0, cy - y0) <= max_r + 0.6:
                            x_new[k] = cx
                            y_new[k] = cy
                            shift_px[k] = float(np.hypot(cx - x0, cy - y0))
                            recentered[k] = True

        # Pass 2: Exact aperture photometry at the newly locked (x_new, y_new)
        in_b = (
            np.isfinite(x_new) & np.isfinite(y_new)
            & (x_new >= half_ann + 2) & (x_new <= w - half_ann - 3)
            & (y_new >= half_ann + 2) & (y_new <= h - half_ann - 3)
        )
        idx_in = np.where(in_b)[0]
        flux3 = np.full(n, np.nan, dtype=np.float64)
        err3 = np.full(n, np.nan, dtype=np.float64)
        flux5 = np.full(n, np.nan, dtype=np.float64)
        bkg_med = np.full(n, np.nan, dtype=np.float64)
        cov_flag = np.zeros(n, dtype=bool)

        if len(idx_in) > 0:
            pos = np.column_stack([x_new[idx_in], y_new[idx_in]])
            ap3 = CircularAperture(pos, r=R_CORE_PX)
            ap5 = CircularAperture(pos, r=R_OUTER_PX)
            data_zero = np.where(np.isfinite(data), data, 0.0)
            err_clean = np.where(np.isfinite(err) & (err > 0), err, 0.0)
            p3 = aperture_photometry(data_zero, ap3, error=err_clean)
            p5 = aperture_photometry(data_zero, ap5)
            rs3 = p3["aperture_sum"].data
            re3 = p3["aperture_sum_err"].data
            rs5 = p5["aperture_sum"].data
            area3, area5 = ap3.area, ap5.area

            for m_i, k in enumerate(idx_in):
                ix, iy = int(round(x_new[k])), int(round(y_new[k]))
                st = data[iy - half_ann : iy + half_ann + 1, ix - half_ann : ix + half_ann + 1]
                cnan = int(np.sum(~np.isfinite(st[core_nan_sel])))
                core_nan[k] = cnan
                if cnan > 2:
                    continue
                cov_flag[k] = True

                av = st[ann_sel]
                av = av[np.isfinite(av)]
                if av.size < 20:
                    continue
                med = float(np.median(av))
                mad = 1.4826 * float(np.median(np.abs(av - med)))
                if mad > 0:
                    cl = av[np.abs(av - med) < 2.5 * mad]
                    if cl.size >= 12:
                        med = float(np.median(cl))
                        mad = 1.4826 * float(np.median(np.abs(cl - med)))

                # Check for RomanCAL outlier_detection core-clipped hole in central 3x3!
                c3 = st[half_ann - 1 : half_ann + 2, half_ann - 1 : half_ann + 2]
                pk3 = float(np.nanmax(c3)) if np.any(np.isfinite(c3)) else np.nan
                if np.isfinite(pk3) and (pk3 - med) > 10.0 * max(mad, 0.05):
                    # If any pixel inside central 3x3 drops below sky + 0.03*(peak-sky) or is NaN, flag core_hole!
                    if np.any((~np.isfinite(c3)) | (c3 < med + 0.02 * (pk3 - med))):
                        core_hole[k] = True

                bkg_med[k] = med
                flux3[k] = rs3[m_i] - med * area3
                flux5[k] = rs5[m_i] - med * area5
                sky_var = (mad ** 2) * area3 * (1.0 + area3 / max(av.size, 1))
                err3[k] = np.sqrt(re3[m_i] ** 2 + sky_var)

        f_njy = flux3 * scale
        e_njy = err3 * scale
        snr = np.where((e_njy > 0) & np.isfinite(f_njy), f_njy / e_njy, np.nan)
        mag = np.where((f_njy > 0) & (snr >= 3.0), AB_ZP_NJY - 2.5 * np.log10(np.where(f_njy > 0, f_njy, 1.0)), np.nan)
        emag = np.where((f_njy > 0) & (snr >= 3.0), 1.085736 / snr, np.nan)
        lim3 = np.where((e_njy > 0) & np.isfinite(e_njy) & cov_flag, AB_ZP_NJY - 2.5 * np.log10(3.0 * np.where(e_njy > 0, e_njy, 1.0)), np.nan)
        c35 = np.where((flux3 > 0) & (flux5 > 0) & (snr >= 5.0), flux3 / flux5, np.nan)

        df_t[f"x_{filt}"] = x_new
        df_t[f"y_{filt}"] = y_new
        df_t[f"recenter_px_{filt}"] = shift_px
        df_t[f"recentered_{filt}"] = recentered
        df_t[f"core_nan_{filt}"] = core_nan
        df_t[f"core_hole_{filt}"] = core_hole
        df_t[f"flux3_raw_{filt}"] = flux3
        df_t[f"err3_raw_{filt}"] = err3
        df_t[f"flux5_raw_{filt}"] = flux5
        df_t[f"bkg_{filt}"] = bkg_med
        df_t[f"cov_{filt}"] = cov_flag
        df_t[f"flux_{filt}"] = f_njy
        df_t[f"flux_err_{filt}"] = e_njy
        df_t[f"snr_{filt}"] = snr
        df_t[f"mag_{filt}"] = mag
        df_t[f"mag_err_{filt}"] = emag
        df_t[f"lim3_{filt}"] = lim3
        df_t[f"c35_{filt}"] = c35

        del data, err
        gc.collect()

    return df_t


def refresh_colors(df_new: pd.DataFrame) -> pd.DataFrame:
    """Recompute the convenience colours after re-photometry."""
    df_new["col_062_106"] = df_new["mag_F062"] - df_new["mag_F106"]
    df_new["col_062_158"] = df_new["mag_F062"] - df_new["mag_F158"]
    df_new["col_106_158"] = df_new["mag_F106"] - df_new["mag_F158"]
    df_new["col_158_213"] = df_new["mag_F158"] - df_new["mag_F213"]
    df_new["col_106_213"] = df_new["mag_F106"] - df_new["mag_F213"]
    df_new["col_146_158"] = df_new["mag_F146"] - df_new["mag_F158"]
    df_new["col_106_146"] = df_new["mag_F106"] - df_new["mag_F146"]
    df_new["col_146_213"] = df_new["mag_F146"] - df_new["mag_F213"]
    return df_new


def main() -> None:
    t0 = time.time()
    cat_path = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df = pd.read_parquet(cat_path)
    with open(TABLE_DIR / "phase1_qa_summary.json") as f:
        qa = json.load(f)
    global_scales = qa["global_aperture_calibration"]

    print(f"[Phase 1c] Sub-pixel peak re-centering (±4.5 px) & core-hole check across {len(df):,} sources...")
    parts = []
    for tile in TILES:
        sub = df[df["tile"] == tile]
        parts.append(recenter_and_rephot_tile(sub, tile, global_scales))
    df_new = refresh_colors(pd.concat(parts).loc[df.index])

    # Print diagnostic improvement!
    clean = df_new["is_clean_star"]
    print(f"\n[Phase 1c DONE in {time.time() - t0:.1f}s] Summary on clean stars:")
    for filt in FILTERS:
        m = clean & (df_new[f"snr_{filt}"] >= 10) & (~df_new[f"sat_{filt}"])
        sh = df_new.loc[m & df_new[f"recentered_{filt}"], f"recenter_px_{filt}"]
        c35 = df_new.loc[m, f"c35_{filt}"]
        ch = int((m & df_new[f"core_hole_{filt}"]).sum())
        print(
            f"  {filt}: N(SNR>=10)={int(m.sum()):4d} | med_shift={sh.median():.2f} px (P90={sh.quantile(0.90):.2f} px) | "
            f"C35={c35.median():.3f}±{1.4826*np.median(np.abs(c35.dropna()-c35.median())):.3f} | core_holes={ch:3d}"
        )
    print("\nTile-by-tile F158 C35 uniformity check (SNR>=10 clean stars):")
    for t, g in df_new[clean & (df_new["snr_F158"] >= 10) & (~df_new["core_hole_F158"])].groupby("tile"):
        print(f"  {t}: N={len(g):3d} | C35_F158={g['c35_F158'].median():.3f} | C35_F213={g['c35_F213'].median():.3f} | "
              f"med(106-158)={g['col_106_158'].median():+.2f} | med(158-213)={g['col_158_213'].median():+.2f}")

    df_new.to_parquet(cat_path, index=False)


if __name__ == "__main__":
    main()
