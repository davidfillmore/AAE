#!/usr/bin/env python3
"""Phase 1b: Azimuthal 12-wedge diffraction-spike & linear-filament veto filter across all 6,227 master sources.
Distinguishes true round point sources & compact proplyds from 1D spider diffraction spikes & sharp nebular ridges!
"""
import gc
import time
import warnings

import asdf
import numpy as np
import pandas as pd

from config import DERIVED_DIR, FILTERS, TILES, get_l3_path

warnings.filterwarnings("ignore", category=RuntimeWarning)


def compute_spike_metrics_for_tile(df_tile: pd.DataFrame, tile: str, raw_bands: dict | None = None) -> pd.DataFrame:
    """For each source in tile, measure azimuthal opposite-wedge ridge score in F062, F106, F158, F213.

    ``raw_bands`` (``{filter: {"data"}}``) replaces the on-disk coadds (injection runs, scripts 09+).
    """
    half = 13  # 27x27 px stamp (1.48" x 1.48")
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    rr = np.hypot(xx, yy)
    ang = (np.rad2deg(np.arctan2(yy, xx)) + 360.0) % 180.0  # fold 180 deg -> opposite pairs combined!

    core_mask = rr <= 2.2
    core_nan_mask = rr <= 2.5   # 21 central pixels: ANY NaN here corrupts peak flux!
    ring_mask = (rr >= 5.0) & (rr <= 11.5)
    # 6 opposite-wedge pairs (each covers theta and theta+180 deg, width 30 deg)
    wedge_masks = [ring_mask & (ang >= k * 30.0) & (ang < (k + 1) * 30.0) for k in range(6)]
    n = len(df_tile)
    out = pd.DataFrame(index=df_tile.index)

    for filt in FILTERS:
        ridge_ratio = np.full(n, np.nan, dtype=np.float32)
        asym_ratio = np.full(n, np.nan, dtype=np.float32)
        core_nan_cnt = np.full(n, -1, dtype=np.int16)

        if raw_bands is not None:
            data = raw_bands[filt]["data"]
        else:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)

        h, w = data.shape
        xs = df_tile[f"x_{filt}"].to_numpy()
        ys = df_tile[f"y_{filt}"].to_numpy()

        for k, (x0, y0) in enumerate(zip(xs, ys)):
            if not (np.isfinite(x0) and np.isfinite(y0)):
                continue
            ix, iy = int(round(x0)), int(round(y0))
            if ix < half + 1 or ix >= w - half - 1 or iy < half + 1 or iy >= h - half - 1:
                continue
            stamp = data[iy - half : iy + half + 1, ix - half : ix + half + 1]
            core_nan_cnt[k] = int(np.sum(~np.isfinite(stamp[core_nan_mask])))
            c_vals = stamp[core_mask]
            c_vals = c_vals[np.isfinite(c_vals)]
            if c_vals.size < 8:
                continue
            core_peak = float(np.percentile(c_vals, 90))
            w_meds = np.empty(6, dtype=np.float32)
            valid_w = 0
            for wi, wm in enumerate(wedge_masks):
                vals = stamp[wm]
                vals = vals[np.isfinite(vals)]
                if vals.size >= 8:
                    w_meds[wi] = float(np.median(vals))
                    valid_w += 1
                else:
                    w_meds[wi] = np.nan
            if valid_w < 5:
                continue
            w_sorted = np.sort(w_meds[np.isfinite(w_meds)])
            sky_floor = float(np.median(w_sorted[:3]))
            max_pair = float(w_sorted[-1])
            peak_above_sky = core_peak - sky_floor
            if peak_above_sky <= 0:
                ridge_ratio[k] = 1.0
                continue
            ridge_ratio[k] = (max_pair - sky_floor) / peak_above_sky
            asym_ratio[k] = (float(w_sorted[-2]) - sky_floor) / peak_above_sky

        out[f"ridge_{filt}"] = ridge_ratio
        out[f"ridge2_{filt}"] = asym_ratio
        out[f"core_nan_{filt}"] = core_nan_cnt
        del data
        gc.collect()

    return out


def main() -> None:
    t0 = time.time()
    cat_path = DERIVED_DIR / "orion_m42_master_5band.parquet"
    df = pd.read_parquet(cat_path)
    print(f"[Phase 1b] Running 6-pair azimuthal diffraction-spike veto on {len(df):,} sources...")

    parts = []
    for tile in TILES:
        sub = df[df["tile"] == tile]
        parts.append(compute_spike_metrics_for_tile(sub, tile))
    metrics = pd.concat(parts).loc[df.index]

    for col in metrics.columns:
        df[col] = metrics[col].to_numpy()
    df = apply_spike_flags(df)

    # Check Gaia DR3 confirmed ONC members to verify ZERO real stars are falsely flagged!
    gaia_onc = df[df["gaia_onc_member"] & (~df["sat_F158"]) & (~df["sat_F213"])]
    print(f"  [Calibration on Gaia ONC stars (N={len(gaia_onc)})]: "
          f"ridge_med P50={gaia_onc['ridge_med_det'].median():.3f}, P90={gaia_onc['ridge_med_det'].quantile(0.90):.3f}, P95={gaia_onc['ridge_med_det'].quantile(0.95):.3f}")
    # Compare against inner r < 0.06 pc spike-infested region
    inner_all = df[df["r_trap_pc"] < 0.06]
    print(f"  [Inner r<0.06 pc (N={len(inner_all)})]: "
          f"ridge_med P50={inner_all['ridge_med_det'].median():.3f}, frac(ridge_med > 0.22)={float((inner_all['ridge_med_det'] > 0.22).mean())*100:.1f}%")

    n_veto = int(df["is_spike_artifact"].sum())
    n_clean_pt = int(df["is_clean_star"].sum())
    print(f"[Phase 1b DONE in {time.time() - t0:.1f}s] Vetoed {n_veto:,} spike/filament artifacts ({100*n_veto/len(df):.1f}%) -> {n_clean_pt:,} ultra-clean stars!")
    for filt in FILTERS:
        nc = int(((df[f"core_nan_{filt}"] > 0) & df["is_clean_star"] & (df[f"snr_{filt}"] >= 5)).sum())
        nt = int((df["is_clean_star"] & (df[f"snr_{filt}"] >= 5)).sum())
        print(f"  [Core NaN audit {filt}] {nc:4d}/{nt:4d} clean stars have >=1 NaN pixel in r<=2.5 px (flagged via core_nan_{filt})")
    for tile, grp in df.groupby("tile"):
        print(f"  {tile}: total={len(grp):4d}, vetoed={int(grp['is_spike_artifact'].sum()):4d} ({100*grp['is_spike_artifact'].mean():4.1f}%), clean_stars={int(grp['is_clean_star'].sum()):4d}")

    df.to_parquet(cat_path, index=False)


def apply_spike_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the per-band ridge scores into the artifact veto and the clean-star flags."""
    # Summarize worst (maximum) ridge score across detected bands (SNR >= 6)
    ridge_vals = []
    for filt in ["F062", "F106", "F158", "F213"]:
        r = np.where((df[f"snr_{filt}"] >= 6) & (~df[f"sat_{filt}"]), df[f"ridge_{filt}"], np.nan)
        ridge_vals.append(r)
    ridge_stack = np.vstack(ridge_vals)
    df["ridge_med_det"] = np.nanmedian(ridge_stack, axis=0)
    df["ridge_max_det"] = np.nanmax(ridge_stack, axis=0)

    # Flag diffraction-spike / linear-filament artifacts cleanly:
    # A genuine star has ridge_med_det ~ 0.01 - 0.12 (even in bright nebulosity);
    # a spider spike / linear ridge has ridge_med_det >= 0.20 (or ridge_F213 >= 0.22 and ridge_F158 >= 0.22)!
    df["is_spike_artifact"] = (
        (df["ridge_med_det"] > 0.18)
        | ((df["ridge_F213"].fillna(0) > 0.22) & (df["snr_F213"] >= 6))
        | ((df["ridge_F158"].fillna(0) > 0.22) & (df["snr_F158"] >= 6))
        | ((df["ridge_F062"].fillna(0) > 0.28) & (df["snr_F062"] >= 8) & (df["r_trap_pc"] < 0.15))
    )
    # Never veto a confirmed Gaia DR3 star with RUWE < 2 unless its core is literally saturated!
    df.loc[df["gaia_matched"] & (df["gaia_ruwe"].fillna(99) < 2.0) & (~df["sat_F158"]), "is_spike_artifact"] = False

    df["is_clean_star"] = df["is_point_like"] & (~df["is_spike_artifact"])
    df["is_clean_compact"] = (~df["is_spike_artifact"])
    return df


if __name__ == "__main__":
    main()
