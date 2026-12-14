#!/usr/bin/env python3
"""Phase 0 (Carina / NGC 3324 / Gum 31, PID 1059):
  1) Fetch Gaia DR3 (propagated to epoch 2026.8096), 2MASS, VISTA VVV/VHS, Reiter+2022 JWST
     Cosmic Cliffs outflows/YSOs, Povich+2011 Spitzer Carina YSOs, Preibisch+2014 HAWK-I Carina,
     and SIMBAD objects via Harvard CfA VizieR & SIMBAD mirrors (using curl for macOS TLS!).
  2) Audit PID 1059 RomanCAL 1.2.0 (photom_0098) astrometry vs Gaia DR3 across ALL 8 bands,
     inter-band WCS offsets, PSF FWHM & EE(r=0.165"), bright-core NaN/weight holes, AND
     compare commissioning AB zero points directly against Gaia DR3 & 2MASS!
"""
import io
import json
import subprocess
import time
import warnings
from pathlib import Path

import asdf
import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from config import (
    CARINA_EPOCH_YR,
    DERIVED_DIR,
    FILTERS,
    FOOTPRINT_BBOX,
    GAIA_DR3_EPOCH_YR,
    NJY_PER_MJYSR_PX,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    TILES,
    ensure_dirs,
    get_l3_path,
    get_l4_cat_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

LIT_DIR = DERIVED_DIR / "literature"
RA_CEN = 159.226
DEC_CEN = -58.592
RAD_ARCMIN = 7.5  # Covers 100% of our 9.08' x 9.08' square (corner dist = 6.42') with padding!

VIZIER_MIRROR = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
SIMBAD_MIRROR = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"


def curl_fetch(url: str, data: dict | None = None, timeout: int = 90) -> str:
    cmd = ["curl", "-fsSL", "--retry", "4", "--max-time", str(timeout)]
    if data:
        for k, v in data.items():
            cmd += ["--data-urlencode", f"{k}={v}"]
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"curl failed ({res.returncode}) on {url}: {res.stderr[:250]}")
    return res.stdout


def parse_vizier_tsv_tables(tsv_text: str) -> list[pd.DataFrame]:
    """Parse one or more VizieR asu-tsv tables cleanly, skipping comment/unit/rule rows."""
    tables = []
    cur_lines = []
    for line in tsv_text.splitlines():
        if line.startswith("#") or not line.strip():
            if cur_lines:
                tables.append(cur_lines)
                cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        tables.append(cur_lines)

    dfs = []
    for blk in tables:
        if len(blk) < 4:
            continue
        # blk[0]=header, blk[1]=units, blk[2]=dashes, blk[3:]=rows
        if not blk[2].startswith("---"):
            continue
        header = [c.strip() for c in blk[0].split("\t")]
        body = "\n".join(blk[3:])
        df = pd.read_csv(io.StringIO(body), sep="\t", names=header, dtype=str, on_bad_lines="skip")
        for rc, dc in [("_RAJ2000", "_DEJ2000"), ("RA_ICRS", "DE_ICRS"), ("RAJ2000", "DEJ2000")]:
            if rc in df.columns and dc in df.columns:
                rnum = pd.to_numeric(df[rc], errors="coerce")
                dnum = pd.to_numeric(df[dc], errors="coerce")
                if rnum.notna().sum() > 0:
                    df["ra_deg"] = rnum
                    df["dec_deg"] = dnum
                    break
        if len(df) > 0:
            dfs.append(df)
    return dfs


def fetch_all_catalogs() -> dict:
    LIT_DIR.mkdir(parents=True, exist_ok=True)
    inv = {}
    vizier_specs = [
        ("gaia_dr3", "I/355/gaiadr3", "Gaia DR3 (propagated to 2026.81)"),
        ("twomass", "II/246/out", "2MASS All-Sky Point Source Catalog (J, H, Ks)"),
        ("vvv_dr2", "II/348/vvv2", "VISTA Variables in the Via Lactea (VVV DR2 ZYJHKs)"),
        ("povich11_spitzer", "J/ApJS/194/14", "Povich et al. (2011) Carina Pan-Carina Spitzer YSOs"),
        ("preibisch14_hawki", "J/A+A/572/A116", "Preibisch et al. (2014) VLT/HAWK-I Deep Carina Survey"),
        ("ohlendorf13_ngc3324", "J/A+A/552/A14", "Ohlendorf et al. (2013) NGC 3324 / Gum 31 YSOs & Herschel"),
        ("reiter22_jwst_cliffs", "J/MNRAS/517/5382", "Reiter et al. (2022) JWST NGC 3324 Cosmic Cliffs Outflows & YSOs"),
        ("broos11_chandra", "J/ApJS/194/2", "Broos et al. (2011) Chandra Carina Complex X-ray Catalog"),
    ]
    for slug, cat_id, desc in vizier_specs:
        tsv_path = LIT_DIR / f"{slug}.tsv"
        if not tsv_path.exists():
            print(f"  Fetching VizieR {cat_id} ({slug})...")
            try:
                txt = curl_fetch(
                    VIZIER_MIRROR,
                    data={
                        "-source": cat_id,
                        "-c": f"{RA_CEN:.4f} {DEC_CEN:+.4f}",
                        "-c.rm": f"{RAD_ARCMIN:.1f}",
                        "-out.max": "30000",
                        "-out.all": "1",
                    },
                    timeout=90,
                )
                tsv_path.write_text(txt)
            except Exception as exc:
                print(f"    [WARN] {slug} fetch failed: {exc}")
                inv[slug] = {"status": "failed", "error": str(exc)}
                continue
        else:
            txt = tsv_path.read_text()
        dfs = parse_vizier_tsv_tables(txt)
        counts = []
        for idx_t, df in enumerate(dfs, 1):
            p_out = LIT_DIR / f"{slug}__table_{idx_t}.parquet"
            df.to_parquet(p_out, index=False)
            counts.append(len(df))
        inv[slug] = {"catalog": cat_id, "desc": desc, "tables": len(dfs), "rows_per_table": counts}
        print(f"    -> {slug}: {len(dfs)} table(s), rows={counts}")

    # Build clean propagated Gaia DR3 table at DERIVED_DIR / gaia_dr3_carina_core.parquet
    gp = LIT_DIR / "gaia_dr3__table_1.parquet"
    if gp.exists():
        g = pd.read_parquet(gp)
        gout = pd.DataFrame()
        gout["source_id"] = g["Source"].astype(str) if "Source" in g.columns else g.index.astype(str)
        gout["ra_2016"] = pd.to_numeric(g.get("RA_ICRS", g.get("ra_deg")), errors="coerce")
        gout["dec_2016"] = pd.to_numeric(g.get("DE_ICRS", g.get("dec_deg")), errors="coerce")
        gout["pmra"] = pd.to_numeric(g.get("pmRA"), errors="coerce").fillna(0.0)
        gout["pmdec"] = pd.to_numeric(g.get("pmDE"), errors="coerce").fillna(0.0)
        gout["parallax"] = pd.to_numeric(g.get("Plx"), errors="coerce")
        gout["parallax_err"] = pd.to_numeric(g.get("e_Plx"), errors="coerce")
        gout["phot_g_mean_mag"] = pd.to_numeric(g.get("Gmag"), errors="coerce")
        gout["phot_bp_mean_mag"] = pd.to_numeric(g.get("BPmag"), errors="coerce")
        gout["phot_rp_mean_mag"] = pd.to_numeric(g.get("RPmag"), errors="coerce")
        gout["ruwe"] = pd.to_numeric(g.get("RUWE"), errors="coerce")
        dt = CARINA_EPOCH_YR - GAIA_DR3_EPOCH_YR
        cosd = np.cos(np.deg2rad(gout["dec_2016"]))
        gout["ra_2026"] = gout["ra_2016"] + (gout["pmra"] * dt / 3.6e6) / np.clip(cosd, 0.1, 1.0)
        gout["dec_2026"] = gout["dec_2016"] + (gout["pmdec"] * dt / 3.6e6)
        gout = gout[gout["ra_2026"].notna() & gout["dec_2026"].notna()].reset_index(drop=True)
        gout.to_parquet(DERIVED_DIR / "gaia_dr3_carina_core.parquet", index=False)
        inv["gaia_propagated_rows"] = int(len(gout))
        print(f"  Saved propagated Gaia DR3 (epoch {CARINA_EPOCH_YR:.4f}): {len(gout):,} stars")

    # Fetch SIMBAD basic objects via Harvard CfA TAP mirror
    sp = LIT_DIR / "simbad_carina_core.parquet"
    if not sp.exists():
        print("  Fetching SIMBAD objects in NGC 3324 / Gum 31 core...")
        adql = (
            f"SELECT main_id, ra, dec, otype, sp_type FROM basic "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {RA_CEN}, {DEC_CEN}, {RAD_ARCMIN/60.0:.4f})) = 1"
        )
        try:
            csv_txt = curl_fetch(
                SIMBAD_MIRROR,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=60,
            )
            sdf = pd.read_csv(io.StringIO(csv_txt))
            sdf.to_parquet(sp, index=False)
            inv["simbad_rows"] = int(len(sdf))
            print(f"    -> SIMBAD: {len(sdf):,} objects")
        except Exception as exc:
            print(f"    [WARN] SIMBAD failed: {exc}")
            inv["simbad_rows"] = 0
    else:
        inv["simbad_rows"] = int(len(pd.read_parquet(sp)))

    return inv


def audit_carina_astrometry_and_zp() -> dict:
    """Audit PID 1059 L4 astrometry vs Gaia DR3 across all 8 bands + pixel-level L3/L4 ZP audit vs Gaia & 2MASS!"""
    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_carina_core.parquet")
    # High-quality isolated Gaia astrometric references (RUWE < 1.4, 15.5 < G < 19.5)
    gq = gaia[gaia["phot_g_mean_mag"].between(15.5, 19.5) & (gaia["ruwe"].fillna(1.0) < 1.4)].reset_index(drop=True)
    scg = SkyCoord(gq["ra_2026"].to_numpy() * u.deg, gq["dec_2026"].to_numpy() * u.deg)

    tm = pd.read_parquet(LIT_DIR / "twomass__table_1.parquet")
    for c in ("Jmag", "Hmag", "Kmag"):
        tm[c] = pd.to_numeric(tm[c], errors="coerce")
    tm = tm[tm["ra_deg"].notna() & tm["Kmag"].between(12.5, 15.8)].reset_index(drop=True)
    sct = SkyCoord(tm["ra_deg"].to_numpy() * u.deg, tm["dec_deg"].to_numpy() * u.deg)

    print(f"\n[Phase 0B] Auditing PID 1059 L4 astrometry across ALL 8 bands vs {len(gq):,} Gaia DR3 stars...")
    astrom = {}
    for tile in TILES:
        astrom[tile] = {}
        for filt in FILTERS:
            l4 = pd.read_parquet(get_l4_cat_path(tile, filt))
            ra_c = l4["ra_centroid"].to_numpy()
            dec_c = l4["dec_centroid"].to_numpy()
            ok_c = np.isfinite(ra_c) & np.isfinite(dec_c)
            l4 = l4[ok_c].reset_index(drop=True)
            sc4 = SkyCoord(l4["ra_centroid"].to_numpy() * u.deg, l4["dec_centroid"].to_numpy() * u.deg)
            ig, sep, _ = scg.match_to_catalog_sky(sc4)
            m = sep.arcsec < 0.50
            if m.sum() >= 10:
                dra_mas = (l4.iloc[ig[m]]["ra_centroid"].to_numpy() - gq.loc[m, "ra_2026"].to_numpy()) * np.cos(np.deg2rad(DEC_CEN)) * 3.6e6
                ddec_mas = (l4.iloc[ig[m]]["dec_centroid"].to_numpy() - gq.loc[m, "dec_2026"].to_numpy()) * 3.6e6
                med_dra = float(np.median(dra_mas))
                med_ddec = float(np.median(ddec_mas))
                res_mas = float(np.median(np.hypot(dra_mas - med_dra, ddec_mas - med_ddec)))
                med_sep = float(np.median(sep.arcsec[m]) * 1000.0)
            else:
                med_dra = med_ddec = res_mas = med_sep = np.nan
            astrom[tile][filt] = {
                "n_l4": int(len(l4)),
                "n_gaia": int(m.sum()),
                "med_sep_mas": round(med_sep, 1),
                "med_dra_mas": round(med_dra, 1),
                "med_ddec_mas": round(med_ddec, 1),
                "internal_res_mas": round(res_mas, 1),
            }
        row_s = " | ".join(f"{f}:{astrom[tile][f]['med_sep_mas']:.0f}mas({astrom[tile][f]['med_dra_mas']:+.0f},{astrom[tile][f]['med_ddec_mas']:+.0f})" for f in FILTERS)
        print(f"  {tile}: {row_s}")

    # Direct L3 pixel-level EE(r=3px=0.165"), FWHM, core-hole rate & AB zero-point check on tile 160m57x56y30 (Cosmic Cliffs) & 160m57x55y31
    print("\n[Phase 0C] Auditing PID 1059 (photom_0098) L3 PSF FWHM, EE(3px), L4 psf_flux & AB Zero Points vs Gaia DR3 & 2MASS (tile 160m57x55y31)...")
    tile0 = "160m57x55y31"
    zp_res = {}
    # Match Gaia and 2MASS stars inside tile0
    for filt in FILTERS:
        fp3 = get_l3_path(tile0, filt)
        l4 = pd.read_parquet(get_l4_cat_path(tile0, filt))
        sc4 = SkyCoord(l4["ra_centroid"].to_numpy() * u.deg, l4["dec_centroid"].to_numpy() * u.deg)
        with asdf.open(fp3, lazy_load=True, memmap=True) as af:
            img = np.asarray(af["roman"]["data"], dtype=np.float64)
            wht = np.asarray(af["roman"]["weight"], dtype=np.float64)
            wcs = af["roman"]["meta"]["wcs"]
        H, W = img.shape

        # Measure empirical EE(3px / 12px) & FWHM on 40 isolated medium-bright L4 stars (18.0 < m_psf < 20.5)
        fl_psf = pd.to_numeric(l4["psf_flux"], errors="coerce").to_numpy()
        m_psf = np.where(fl_psf > 0, 31.40 - 2.5 * np.log10(fl_psf), np.nan)
        med_stars = l4[np.isfinite(m_psf) & (m_psf > 18.2) & (m_psf < 20.2) & (l4["is_extended"] == False)].head(60)
        ee3_list, fwhm_list, wht_list, dm_l4_list = [], [], [], []
        n_core_nan = 0
        for _, r in med_stars.iterrows():
            ix, iy = int(round(float(r["x_centroid"]))), int(round(float(r["y_centroid"])))
            if ix < 20 or iy < 20 or ix > W - 21 or iy > H - 21:
                continue
            cut = img[iy - 16 : iy + 17, ix - 16 : ix + 17]
            wcut = wht[iy - 16 : iy + 17, ix - 16 : ix + 17]
            if np.any(~np.isfinite(cut[14:19, 14:19])):
                n_core_nan += 1
                continue
            yy, xx = np.mgrid[0:33, 0:33]
            rr = np.hypot(xx - 16, yy - 16)
            bkg = float(np.nanmedian(cut[(rr >= 12) & (rr <= 15)]))
            f3 = float(np.nansum(cut[rr <= 3.0] - bkg))
            f12 = float(np.nansum(cut[rr <= 12.0] - bkg))
            if f3 <= 0 or f12 <= 0:
                continue
            ee3_list.append(f3 / f12)
            m12 = 31.40 - 2.5 * np.log10(f12 * NJY_PER_MJYSR_PX)
            mp = 31.40 - 2.5 * np.log10(float(r["psf_flux"]))
            dm_l4_list.append(m12 - mp)
            wmin = float(np.nanmin(wcut[rr <= 2.0]))
            wann = float(np.nanmedian(wcut[(rr >= 10) & (rr <= 14)]))
            if wann > 0:
                wht_list.append(wmin / wann)
            m5 = (rr <= 5.0) & np.isfinite(cut)
            w5 = np.clip(cut[m5] - bkg, 0, None)
            if w5.sum() > 0:
                fwhm_list.append(2.355 * np.sqrt(np.sum(w5 * rr[m5] ** 2) / np.sum(w5) / 2.0) * PIXEL_SCALE_ARCSEC)

        # Direct Zero-Point comparison vs Gaia G_AB (F062) or 2MASS J/H/Ks_AB (F129/F158/F213)
        zp_diff = np.nan
        zp_ref = "none"
        zp_n = 0
        if filt == "F062":
            i4, s4, _ = scg.match_to_catalog_sky(sc4)
            ok = (s4.arcsec < 0.25) & (gq["phot_g_mean_mag"].between(16.5, 19.2))
            if ok.sum() >= 5:
                m4 = 31.40 - 2.5 * np.log10(pd.to_numeric(l4.iloc[i4[ok]]["psf_flux"], errors="coerce").to_numpy())
                g_ab = gq.loc[ok, "phot_g_mean_mag"].to_numpy() + 0.115
                g = np.isfinite(m4) & np.isfinite(g_ab)
                if g.sum() >= 5:
                    zp_diff = float(np.median(m4[g] - g_ab[g]))
                    zp_ref = "Gaia_G_AB"
                    zp_n = int(g.sum())
        elif filt in ("F129", "F158", "F213"):
            i4, s4, _ = sct.match_to_catalog_sky(sc4)
            ok = s4.arcsec < 0.30
            if ok.sum() >= 5:
                m4 = 31.40 - 2.5 * np.log10(pd.to_numeric(l4.iloc[i4[ok]]["psf_flux"], errors="coerce").to_numpy())
                # 2MASS AB offsets: J+0.91, H+1.39, Ks+1.85; log-lambda interp to Roman pivot
                J_ab = tm.loc[ok, "Jmag"].to_numpy() + 0.91
                H_ab = tm.loc[ok, "Hmag"].to_numpy() + 1.39
                K_ab = tm.loc[ok, "Kmag"].to_numpy() + 1.85
                if filt == "F129":
                    pred = 0.858 * J_ab + 0.142 * H_ab
                elif filt == "F158":
                    pred = 0.836 * H_ab + 0.164 * J_ab
                else:
                    pred = 0.942 * K_ab + 0.058 * H_ab
                g = np.isfinite(m4) & np.isfinite(pred)
                if g.sum() >= 5:
                    zp_diff = float(np.median(m4[g] - pred[g]))
                    zp_ref = "2MASS_AB"
                    zp_n = int(g.sum())

        zp_res[filt] = {
            "n_psf_stars": len(ee3_list),
            "n_core_nan": n_core_nan,
            "med_ee_3px": round(float(np.median(ee3_list)), 3) if ee3_list else np.nan,
            "med_fwhm_as": round(float(np.median(fwhm_list)), 3) if fwhm_list else np.nan,
            "med_wht_ratio": round(float(np.median(wht_list)), 3) if wht_list else np.nan,
            "L3_r12_minus_L4_psf": round(float(np.median(dm_l4_list)), 3) if dm_l4_list else np.nan,
            "L4_psf_minus_ref_mag": round(zp_diff, 3) if np.isfinite(zp_diff) else None,
            "zp_ref": zp_ref,
            "zp_n": zp_n,
        }
        print(
            f"  {filt}: FWHM={zp_res[filt]['med_fwhm_as']:.3f}\" | EE(3px)={zp_res[filt]['med_ee_3px']:.3f} | "
            f"w_core/w_ann={zp_res[filt]['med_wht_ratio']:.2f} (core_nan={n_core_nan}) | "
            f"L3(r12)-L4(psf)={zp_res[filt]['L3_r12_minus_L4_psf']:+.3f} | "
            f"L4(psf)-{zp_ref}={zp_res[filt]['L4_psf_minus_ref_mag']} (N={zp_n})"
        )

    return {"astrometry_vs_gaia": astrom, "psf_and_zp_tile_x55y31": zp_res}


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    print("[Phase 0A] Fetching Gaia DR3, 2MASS, VVV, JWST Reiter+22, Spitzer Povich+11, HAWK-I Preibisch+14, Ohlendorf+13, Chandra Broos+11 & SIMBAD...")
    inv = fetch_all_catalogs()
    qa = audit_carina_astrometry_and_zp()

    out = {"literature_inventory": inv, "commissioning_qa": qa, "runtime_sec": round(time.time() - t0, 1)}
    (TABLE_DIR / "phase0_carina_qa_and_lit_inventory.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== CARINA PHASE 0 COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
