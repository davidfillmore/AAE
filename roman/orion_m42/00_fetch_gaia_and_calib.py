#!/usr/bin/env python3
"""Step 0: Query Gaia DR3 over Orion M42 core footprint (via curl) & verify L3/L4 flux calibration + context structure."""
import json
import subprocess
import urllib.parse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import asdf
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry

from config import (
    DERIVED_DIR, TABLE_DIR, FOOTPRINT_BBOX, FILTERS, TILES,
    ORION_EPOCH_YR, GAIA_DR3_EPOCH_YR, AB_ZP_NJY,
    ensure_dirs, get_l3_path, get_l4_cat_path,
)


def fetch_gaia_dr3(out_csv: Path, bboxes: list[dict] | None = None) -> pd.DataFrame:
    """Query Gaia DR3 over the core footprint, or over ``bboxes`` (list of ra_min/ra_max/dec_min/dec_max dicts)."""
    if bboxes is None:
        bboxes = [FOOTPRINT_BBOX]
    where = " OR ".join(
        f"(ra BETWEEN {b['ra_min']} AND {b['ra_max']} AND dec BETWEEN {b['dec_min']} AND {b['dec_max']})" for b in bboxes
    )
    if out_csv.exists() and out_csv.stat().st_size > 1000:
        print(f"[Gaia DR3] Using cached {out_csv}")
    else:
        adql = (
            "SELECT source_id, ra, dec, ra_error, dec_error, "
            "parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
            "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, "
            "ruwe, astrometric_excess_noise, ipd_frac_multi_peak, phot_bp_rp_excess_factor "
            "FROM gaiadr3.gaia_source "
            f"WHERE {where}"
        )
        tap_url = "https://gea.esac.esa.int/tap-server/tap/sync"
        part = out_csv.with_suffix(".csv.part")
        cmd = [
            "curl", "-fSL", "--retry", "5", "--max-time", "120",
            "-d", "REQUEST=doQuery",
            "-d", "LANG=ADQL",
            "-d", "FORMAT=csv",
            "--data-urlencode", f"QUERY={adql}",
            "-o", str(part),
            tap_url,
        ]
        print("[Gaia DR3] Querying ESA Gaia TAP via curl...")
        subprocess.run(cmd, check=True)
        part.rename(out_csv)
        print(f"[Gaia DR3] Saved {out_csv} ({out_csv.stat().st_size / 1024:.1f} KiB)")

    df = pd.read_csv(out_csv)
    # Propagate positions from J2016.0 to Roman Orion epoch (2026.7685)
    dt = ORION_EPOCH_YR - GAIA_DR3_EPOCH_YR
    pmra = df["pmra"].fillna(0.0).to_numpy()      # mas/yr * cos(dec)
    pmdec = df["pmdec"].fillna(0.0).to_numpy()    # mas/yr
    cosd = np.cos(np.deg2rad(df["dec"].to_numpy()))
    df["ra_2026"] = df["ra"].to_numpy() + (pmra * dt) / (3600.0 * 1000.0 * cosd)
    df["dec_2026"] = df["dec"].to_numpy() + (pmdec * dt) / (3600.0 * 1000.0)
    # Flag clean astrometric stars for registration
    df["good_astrom"] = (
        df["ra_2026"].notna()
        & df["dec_2026"].notna()
        & (df["ruwe"].fillna(99.0) < 1.6)
        & (df["phot_g_mean_mag"].fillna(99.0) < 20.5)
    )
    out_parquet = out_csv.with_suffix(".parquet")
    df.to_parquet(out_parquet, index=False)
    print(f"[Gaia DR3] Total rows={len(df)}, good_astrom={int(df['good_astrom'].sum())}, "
          f"G mag median={df['phot_g_mean_mag'].median():.2f}, "
          f"pmra median={df.loc[df['good_astrom'], 'pmra'].median():.2f} mas/yr, "
          f"pmdec median={df.loc[df['good_astrom'], 'pmdec'].median():.2f} mas/yr")
    return df


def inspect_calibration_and_context() -> dict:
    """Verify exact L3 pixel flux conversion (MJy/sr -> nJy), EE fractions, and context bitmasks."""
    calib = {}
    tile = "083m06x41y56"  # Quiet SW tile for clean isolated-star flux check
    print(f"\n[Calib] Verifying L3 -> nJy conversion & EE fractions on quiet tile {tile}:")
    for filt in FILTERS:
        l3_path = get_l3_path(tile, filt)
        l4_path = get_l4_cat_path(tile, filt)
        tbl = pq.read_table(l4_path)
        meta_l4 = {k.decode(): v.decode() for k, v in tbl.schema.metadata.items()}
        ee_str = meta_l4.get("source_catalog.ee_fractions", "")
        rad_pix = meta_l4.get("source_catalog.aperture_radii.circle_pix", "")
        ann_pix = meta_l4.get("source_catalog.aperture_radii.annulus_pix", "")

        with asdf.open(l3_path, lazy_load=True, memmap=True) as af:
            rom = af["roman"]
            meta_top = rom["meta"]
            phot = meta_top.get("photometry", {})
            wcsinfo = meta_top.get("wcsinfo", {})
            pix_scale_deg = float(wcsinfo.get("pixel_scale", 0.055 / 3600.0))
            pix_sr = float(phot.get("pixel_area", (np.deg2rad(pix_scale_deg)) ** 2))
            bunit = str(getattr(rom["data"], "unit", meta_top.get("bunit", "MJy/sr")))
            if filt == "F062":
                print(f"  [Schema debug] photometry keys: {list(phot.keys())} | vals: {dict(phot)}")
            # Expected nJy per (MJy/sr) pixel: 1e6 Jy * 1e9 nJy/Jy * pix_sr = 1e15 * pix_sr
            njy_per_unit = 1e15 * pix_sr if np.isfinite(pix_sr) else np.nan
            data = np.asarray(rom["data"], dtype=np.float64)
            ctx = np.asarray(rom["context"])
            ctx_shape = list(ctx.shape)
            uniq_ctx0 = np.unique(ctx[0, ::4, ::4]) if ctx.ndim == 3 else np.unique(ctx[::4, ::4])
            n_ctx_regions = int(np.sum(uniq_ctx0 > 0))

            # Pick up to 60 clean isolated point sources (nn_distance > 1.5 arcsec!)
            xc = tbl["x_centroid"].to_numpy(zero_copy_only=False)
            yc = tbl["y_centroid"].to_numpy(zero_copy_only=False)
            a2 = tbl["aper02_flux"].to_numpy(zero_copy_only=False)
            a4 = tbl["aper04_flux"].to_numpy(zero_copy_only=False)
            pf = tbl["psf_flux"].to_numpy(zero_copy_only=False)
            ext = tbl["is_extended"].to_numpy(zero_copy_only=False)
            nnd = tbl["nn_distance"].to_numpy(zero_copy_only=False)
            ok = (
                (~ext)
                & np.isfinite(xc) & np.isfinite(yc)
                & (xc > 80) & (xc < 4920) & (yc > 80) & (yc < 4920)
                & np.isfinite(a2) & (a2 > 3000) & (a2 < 2e6)
                & np.isfinite(a4) & (a4 > 3000)
                & (np.nan_to_num(nnd, nan=0.0) > 1.5)
            )
            idx = np.where(ok)[0][:60]
            if len(idx) >= 5:
                pos = np.column_stack([xc[idx], yc[idx]])
                r_ap2 = 0.2 / 0.055  # 3.636 px
                r_ap4 = 0.4 / 0.055  # 7.273 px
                r_in = 2.4 / 0.055   # 43.6 px
                r_out = 2.8 / 0.055  # 50.9 px
                ap2 = CircularAperture(pos, r=r_ap2)
                ap4 = CircularAperture(pos, r=r_ap4)
                ann = CircularAnnulus(pos, r_in=r_in, r_out=r_out)
                masks = ann.to_mask(method="center")
                bkg_med = np.array([
                    np.nanmedian(m.get_values(data)) if m.get_values(data).size > 0 else 0.0
                    for m in masks
                ])
                raw2 = aperture_photometry(data, ap2)["aperture_sum"].data - bkg_med * ap2.area
                raw4 = aperture_photometry(data, ap4)["aperture_sum"].data - bkg_med * ap4.area
                ratio2 = a2[idx] / raw2
                ratio4 = a4[idx] / raw4
                ratio_psf2 = pf[idx] / raw2
                ratio_psf4 = pf[idx] / raw4
                med_r2 = float(np.nanmedian(ratio2))
                med_r4 = float(np.nanmedian(ratio4))
                med_rp2 = float(np.nanmedian(ratio_psf2))
                med_rp4 = float(np.nanmedian(ratio_psf4))
            else:
                med_r2 = med_r4 = med_rp2 = med_rp4 = np.nan

        # Also check unique context patterns across ALL 6 tiles for this filter
        calib[filt] = {
            "bunit": bunit,
            "pixel_area_sr": pix_sr,
            "njy_per_mjysr_px": njy_per_unit,
            "ee_fractions_raw": ee_str,
            "circle_pix_raw": rad_pix,
            "annulus_pix_raw": ann_pix,
            "l4_aper02_over_l3raw": med_r2,
            "l4_aper04_over_l3raw": med_r4,
            "l4_psf_over_l3raw_ap2": med_rp2,
            "l4_psf_over_l3raw_ap4": med_rp4,
            "implied_ee_ap2": (njy_per_unit / med_rp2) if (np.isfinite(med_rp2) and med_rp2 > 0) else np.nan,
            "implied_ee_ap4": (njy_per_unit / med_rp4) if (np.isfinite(med_rp4) and med_rp4 > 0) else np.nan,
            "context_shape": ctx_shape,
            "sample_ctx0_nonzero_regions": n_ctx_regions,
        }
        print(
            f"  {filt}: bunit={bunit}, pix_sr={pix_sr:.4e} (1 unit={njy_per_unit:.2f} nJy) | "
            f"L4_ap2/raw={med_r2:.2f}, L4_ap4/raw={med_r4:.2f} | "
            f"L4_psf/raw_ap2={med_rp2:.2f} (EE2~{calib[filt]['implied_ee_ap2']:.3f}), "
            f"L4_psf/raw_ap4={med_rp4:.2f} (EE4~{calib[filt]['implied_ee_ap4']:.3f}) | "
            f"ctx_shape={ctx_shape}, n_reg={n_ctx_regions}"
        )
        print(f"        meta EE={ee_str} | r_pix={rad_pix} | ann_pix={ann_pix}")

    out_json = TABLE_DIR / "l3_l4_calibration_check.json"
    with open(out_json, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"[Calib] Saved {out_json}")
    return calib


from astropy.coordinates import SkyCoord, search_around_sky
import astropy.units as u


def audit_gaia_vs_roman(gaia_df: pd.DataFrame) -> None:
    """Measure Roman L4 - Gaia DR3 (epoch 2026.77) offsets for all 6 tiles x 5 bands."""
    g = gaia_df[gaia_df["good_astrom"]].copy()
    cg_all = SkyCoord(g["ra_2026"].to_numpy() * u.deg, g["dec_2026"].to_numpy() * u.deg)
    print("\n[Astrometry] Roman L4 vs Gaia DR3 (epoch 2026.77) across all 30 tiles:")
    print(f"{'Tile':<14} {'Filt':<5} {'N_gaia':>6} {'N_pk1':>5} {'dRA1\"':>8} {'dDec1\"':>8} {'sig1_mas':>9} | {'N_pk2':>5} {'dRA2\"':>8} {'dDec2\"':>8}")
    rows = []
    for tile in TILES:
        for filt in FILTERS:
            tbl = pq.read_table(
                get_l4_cat_path(tile, filt),
                columns=["ra_psf", "dec_psf", "psf_flux", "psf_flux_err", "aper02_flux", "aper04_flux"],
            )
            ra = tbl["ra_psf"].to_numpy(zero_copy_only=False)
            dec = tbl["dec_psf"].to_numpy(zero_copy_only=False)
            pf = tbl["psf_flux"].to_numpy(zero_copy_only=False)
            pfe = tbl["psf_flux_err"].to_numpy(zero_copy_only=False)
            ok = np.isfinite(ra) & np.isfinite(dec) & (pf > 0) & (pfe > 0) & ((pf / pfe) >= 10)
            if np.sum(ok) < 10:
                continue
            ra_min, ra_max = np.min(ra[ok]), np.max(ra[ok])
            dec_min, dec_max = np.min(dec[ok]), np.max(dec[ok])
            in_tile = (
                (g["ra_2026"] >= ra_min) & (g["ra_2026"] <= ra_max)
                & (g["dec_2026"] >= dec_min) & (g["dec_2026"] <= dec_max)
            ).to_numpy()
            cg = cg_all[in_tile]
            cr = SkyCoord(ra[ok] * u.deg, dec[ok] * u.deg)
            ig, ir, _, _ = search_around_sky(cg, cr, 3.5 * u.arcsec)
            dra = (cr.ra[ir].deg - cg.ra[ig].deg) * np.cos(np.deg2rad(-5.4)) * 3600.0
            ddec = (cr.dec[ir].deg - cg.dec[ig].deg) * 3600.0
            edges = np.arange(-3.5, 3.62, 0.12)
            H, xe, ye = np.histogram2d(dra, ddec, bins=[edges, edges])
            # Peak 1
            ix1, iy1 = np.unravel_index(np.argmax(H), H.shape)
            p1_ra, p1_dec = 0.5 * (xe[ix1] + xe[ix1 + 1]), 0.5 * (ye[iy1] + ye[iy1 + 1])
            near1 = (np.abs(dra - p1_ra) < 0.18) & (np.abs(ddec - p1_dec) < 0.18)
            n1 = int(np.sum(near1))
            m1_ra = float(np.median(dra[near1])) if n1 else np.nan
            m1_dec = float(np.median(ddec[near1])) if n1 else np.nan
            sig1 = float(1.4826 * np.median(np.hypot(dra[near1] - m1_ra, ddec[near1] - m1_dec)) * 1000.0) if n1 >= 3 else np.nan
            # Mask peak 1 (>0.25" away) and check if a secondary SCA offset peak exists!
            rem = ~((np.abs(dra - m1_ra) < 0.30) & (np.abs(ddec - m1_dec) < 0.30))
            if np.sum(rem) >= 5:
                H2, _, _ = np.histogram2d(dra[rem], ddec[rem], bins=[edges, edges])
                ix2, iy2 = np.unravel_index(np.argmax(H2), H2.shape)
                p2_ra, p2_dec = 0.5 * (xe[ix2] + xe[ix2 + 1]), 0.5 * (ye[iy2] + ye[iy2 + 1])
                near2 = rem & (np.abs(dra - p2_ra) < 0.18) & (np.abs(ddec - p2_dec) < 0.18)
                n2 = int(np.sum(near2))
                m2_ra = float(np.median(dra[near2])) if n2 else np.nan
                m2_dec = float(np.median(ddec[near2])) if n2 else np.nan
            else:
                n2, m2_ra, m2_dec = 0, np.nan, np.nan
            print(f"{tile:<14} {filt:<5} {len(cg):6d} {n1:5d} {m1_ra:+8.3f} {m1_dec:+8.3f} {sig1:9.1f} | {n2:5d} {m2_ra:+8.3f} {m2_dec:+8.3f}")
            rows.append({
                "tile": tile, "filter": filt, "n_gaia": len(cg),
                "n_pk1": n1, "dra1_arcsec": m1_ra, "ddec1_arcsec": m1_dec, "sig1_mas": sig1,
                "n_pk2": n2, "dra2_arcsec": m2_ra, "ddec2_arcsec": m2_dec,
            })
    pd.DataFrame(rows).to_csv(TABLE_DIR / "gaia_vs_roman_offsets.csv", index=False)


if __name__ == "__main__":
    ensure_dirs()
    gaia_df = fetch_gaia_dr3(DERIVED_DIR / "gaia_dr3_orion_core.csv")
    inspect_calibration_and_context()
    audit_gaia_vs_roman(gaia_df)
