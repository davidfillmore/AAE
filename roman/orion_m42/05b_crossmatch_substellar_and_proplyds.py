#!/usr/bin/env python3
"""Phase 5b: Cross-match our 142 ultra-clean Roman Orion M42 Tier B substellar candidates
(+ 14 proplyd candidates, wide pair #262+#1183, and full clean catalog) against 10 VizieR
literature catalogs (JWST Luhman 2024 NIRCam/NIRSpec/JuMBOs, Drass+2016 HAWKI, VISION, COUP X-ray,
Ricci+2008 HST Proplyds, Robberto+2013 HST, Spitzer Megeath+2012, MLLA, HC2000) and SIMBAD.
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
from astropy.coordinates import SkyCoord

from config import (
    DERIVED_DIR,
    DIST_MOD,
    DISTANCE_PC,
    FIG_DIR,
    FILTERS,
    LANDMARKS,
    PIXEL_SCALE_ARCSEC,
    TABLE_DIR,
    ensure_dirs,
    get_l3_path,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

LIT_DIR = DERIVED_DIR / "literature"
TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]


def load_lit(fname: str, ra_col: str = "ra_deg", dec_col: str = "dec_deg") -> tuple[pd.DataFrame, SkyCoord]:
    p = LIT_DIR / fname
    if not p.exists():
        return pd.DataFrame(), SkyCoord([] * u.deg, [] * u.deg)
    df = pd.read_parquet(p)
    ra = pd.to_numeric(df[ra_col], errors="coerce")
    dec = pd.to_numeric(df[dec_col], errors="coerce")
    ok = ra.notna() & dec.notna()
    df = df[ok].reset_index(drop=True)
    sc = SkyCoord(ra[ok].to_numpy() * u.deg, dec[ok].to_numpy() * u.deg)
    return df, sc


def match_one(sc_src: SkyCoord, lit_df: pd.DataFrame, lit_sc: SkyCoord, max_arcsec: float = 0.50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(lit_sc) == 0 or len(sc_src) == 0:
        n = len(sc_src)
        return np.zeros(n, dtype=bool), np.full(n, -1, dtype=int), np.full(n, np.nan)
    idx, sep, _ = sc_src.match_to_catalog_sky(lit_sc)
    sep_as = sep.arcsec
    hit = sep_as <= max_arcsec
    return hit, np.where(hit, idx, -1), np.where(hit, sep_as, np.nan)


def safe_col(df: pd.DataFrame, idx: np.ndarray, col: str) -> np.ndarray:
    if col not in df.columns or len(df) == 0:
        return np.full(len(idx), "", dtype=object)
    vals = df[col].astype(str).to_numpy()
    return np.where(idx >= 0, vals[np.maximum(idx, 0)], "")


def safe_num(df: pd.DataFrame, idx: np.ndarray, col: str) -> np.ndarray:
    if col not in df.columns or len(df) == 0:
        return np.full(len(idx), np.nan)
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
    return np.where(idx >= 0, vals[np.maximum(idx, 0)], np.nan)


def main() -> None:
    t0 = time.time()
    ensure_dirs()

    # Load Roman master catalog + Tier B 142 substellar candidates + 14 proplyd candidates
    df_all = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet")
    tier_b = pd.read_csv(TABLE_DIR / "phase4_tier_b_dropout_pmos.csv")
    # Merge full pixel & metadata columns from df_all for cutout extraction
    tb = tier_b[["source_id"]].merge(df_all, on="source_id", how="left")
    print(f"[Phase 5b] Loaded {len(tb)} Tier B Roman substellar candidates & {len(df_all):,} total catalog sources.")

    # Load all literature catalogs
    luh1_df, luh1_sc = load_lit("luhman24_nircam__table_1.parquet")      # 79 known substellar in JWST
    luh2_df, luh2_sc = load_lit("luhman24_nircam__table_2.parquet")      # 242 JWST substellar cands
    luh3_df, luh3_sc = load_lit("luhman24_nircam__table_3.parquet")      # 64 JuMBOs evaluated by Luhman24
    nirsp_df, nirsp_sc = load_lit("luhman24_nirspec__table_1.parquet")   # 22 JWST NIRSpec confirmed BDs
    drass_df, drass_sc = load_lit("drass16_hawki__table_1.parquet")      # 2,739 VLT/HAWKI JHK
    vis_df, vis_sc = load_lit("vision16_vista__table_1.parquet")         # 3,331 VISION VISTA JHKs + Class
    coup_df, coup_sc = load_lit("coup05_xray__table_1.parquet")          # 1,595 COUP X-ray
    ricci_df, ricci_sc = load_lit("ricci08_proplyds__table_1.parquet")   # 215 HST Proplyds
    hst_acs_df, hst_acs_sc = load_lit("robberto13_hst__table_2.parquet") # 6,361 HST/ACS
    hst_nic_df, hst_nic_sc = load_lit("robberto13_hst__table_4.parquet") # 1,104 HST/NICMOS
    spitz_df, spitz_sc = load_lit("megeath12_spitzer__table_1.parquet")  # 658 Spitzer YSOs
    mlla_df, mlla_sc = load_lit("muench02_mlla__table_1.parquet")        # 1,059 MLLA
    hc00_df, hc00_sc = load_lit("hc00_keck__table_1.parquet")            # 777 HC2000
    simb_df, simb_sc = load_lit("simbad_orion_core.parquet", ra_col="ra", dec_col="dec")

    # Determine approximate JWST NIRCam Orion survey bounding box from Luhman (2024) tables 1+2+3
    luh_all_ra = np.concatenate([luh1_df["ra_deg"], luh2_df["ra_deg"], luh3_df["ra_deg"]])
    luh_all_dec = np.concatenate([luh1_df["dec_deg"], luh2_df["dec_deg"], luh3_df["dec_deg"]])
    jwst_bbox = {
        "ra_min": float(np.min(luh_all_ra)),
        "ra_max": float(np.max(luh_all_ra)),
        "dec_min": float(np.min(luh_all_dec)),
        "dec_max": float(np.max(luh_all_dec)),
    }
    print(f"[JWST Luhman24 Footprint] RA [{jwst_bbox['ra_min']:.4f}, {jwst_bbox['ra_max']:.4f}], Dec [{jwst_bbox['dec_min']:.4f}, {jwst_bbox['dec_max']:.4f}]")

    # --- 1. Cross-match our 142 Tier B candidates ---
    sc_tb = SkyCoord(tb["ra"].to_numpy() * u.deg, tb["dec"].to_numpy() * u.deg)
    in_jwst_box = (
        (tb["ra"] >= jwst_bbox["ra_min"]) & (tb["ra"] <= jwst_bbox["ra_max"])
        & (tb["dec"] >= jwst_bbox["dec_min"]) & (tb["dec"] <= jwst_bbox["dec_max"])
    )
    tb["in_jwst_footprint"] = in_jwst_box

    R_MATCH = 0.60  # 0.60" accounts for 10-25 yr baselines + ground-based (VISTA/HAWKI/COUP) PSF astrometry
    R_PM_CHECK = 1.50  # secondary check for fast foreground proper-motion interlopers

    # Match each catalog
    h_l1, i_l1, s_l1 = match_one(sc_tb, luh1_df, luh1_sc, R_MATCH)
    h_l2, i_l2, s_l2 = match_one(sc_tb, luh2_df, luh2_sc, R_MATCH)
    h_l3, i_l3, s_l3 = match_one(sc_tb, luh3_df, luh3_sc, R_MATCH)
    h_ns, i_ns, s_ns = match_one(sc_tb, nirsp_df, nirsp_sc, R_MATCH)
    h_dr, i_dr, s_dr = match_one(sc_tb, drass_df, drass_sc, R_MATCH)
    h_vi, i_vi, s_vi = match_one(sc_tb, vis_df, vis_sc, R_MATCH)
    h_co, i_co, s_co = match_one(sc_tb, coup_df, coup_sc, 0.80)  # Chandra X-ray off-axis PSF is ~0.5-0.8"
    h_ri, i_ri, s_ri = match_one(sc_tb, ricci_df, ricci_sc, R_MATCH)
    h_ha, i_ha, s_ha = match_one(sc_tb, hst_acs_df, hst_acs_sc, R_MATCH)
    h_hn, i_hn, s_hn = match_one(sc_tb, hst_nic_df, hst_nic_sc, R_MATCH)
    h_sp, i_sp, s_sp = match_one(sc_tb, spitz_df, spitz_sc, 0.80)
    h_ml, i_ml, s_ml = match_one(sc_tb, mlla_df, mlla_sc, R_MATCH)
    h_hc, i_hc, s_hc = match_one(sc_tb, hc00_df, hc00_sc, R_MATCH)
    h_sb, i_sb, s_sb = match_one(sc_tb, simb_df, simb_sc, 0.80)

    # Also check 0.6"-1.5" ring against Drass/VISION/MLLA to flag any fast-moving foreground interloper!
    h_dr15, _, s_dr15 = match_one(sc_tb, drass_df, drass_sc, R_PM_CHECK)
    h_vi15, _, s_vi15 = match_one(sc_tb, vis_df, vis_sc, R_PM_CHECK)
    tb["near_0p6_1p5_nir"] = (h_dr15 & (~h_dr)) | (h_vi15 & (~h_vi))

    # Populate matched fields cleanly
    tb["hit_jwst_known_bd"] = h_l1
    tb["jwst_known_name"] = safe_col(luh1_df, i_l1, "Name")
    tb["jwst_known_spt"] = safe_col(luh1_df, i_l1, "SpType")
    tb["sep_jwst_known_as"] = s_l1

    tb["hit_jwst_cand"] = h_l2
    tb["jwst_cand_id"] = safe_col(luh2_df, i_l2, "ID")
    tb["jwst_cand_name"] = safe_col(luh2_df, i_l2, "Name")
    tb["jwst_F162M"] = safe_num(luh2_df, i_l2, "F162Mmag")
    tb["jwst_F277W"] = safe_num(luh2_df, i_l2, "F277Wmag")
    tb["sep_jwst_cand_as"] = s_l2

    tb["hit_jumbo_luh3"] = h_l3
    tb["jumbo_name"] = safe_col(luh3_df, i_l3, "Name")
    tb["jumbo_spt"] = safe_col(luh3_df, i_l3, "SpType")
    tb["sep_jumbo_as"] = s_l3

    tb["hit_jwst_nirspec"] = h_ns
    tb["nirspec_spt"] = safe_col(nirsp_df, i_ns, "SpT")
    tb["nirspec_ak"] = safe_num(nirsp_df, i_ns, "AK")

    tb["hit_drass16"] = h_dr
    tb["drass_J"] = safe_num(drass_df, i_dr, "Jmag")
    tb["drass_H"] = safe_num(drass_df, i_dr, "Hmag")
    tb["drass_Ks"] = safe_num(drass_df, i_dr, "Ksmag")
    tb["sep_drass_as"] = s_dr

    tb["hit_vision16"] = h_vi
    tb["vision_id"] = safe_col(vis_df, i_vi, "VISION")
    tb["vision_Ks"] = safe_num(vis_df, i_vi, "Ksmag")
    tb["vision_ClassCog"] = safe_col(vis_df, i_vi, "ClassCog")
    tb["vision_ClassSex"] = safe_num(vis_df, i_vi, "ClassSex")
    tb["sep_vision_as"] = s_vi

    tb["hit_coup_xray"] = h_co
    tb["coup_id"] = safe_col(coup_df, i_co, "COUP")
    tb["coup_netcts"] = safe_num(coup_df, i_co, "NetCts")
    tb["coup_meanE_keV"] = safe_num(coup_df, i_co, "<E>")
    tb["sep_coup_as"] = s_co

    tb["hit_ricci_proplyd"] = h_ri
    tb["ricci_name"] = safe_col(ricci_df, i_ri, "Name")
    tb["ricci_type"] = safe_col(ricci_df, i_ri, "Type")

    tb["hit_hst_acs"] = h_ha
    tb["hit_hst_nic"] = h_hn
    tb["hit_spitzer_yso"] = h_sp
    tb["hit_mlla"] = h_ml
    tb["hit_hc2000"] = h_hc

    tb["hit_simbad"] = h_sb
    tb["simbad_id"] = safe_col(simb_df, i_sb, "main_id")
    tb["simbad_otype"] = safe_col(simb_df, i_sb, "otype")
    tb["simbad_spt"] = safe_col(simb_df, i_sb, "sp_type")
    tb["sep_simbad_as"] = s_sb

    # Count total distinct external catalogs matched
    cat_flags = [
        "hit_jwst_known_bd", "hit_jwst_cand", "hit_jumbo_luh3", "hit_jwst_nirspec",
        "hit_drass16", "hit_vision16", "hit_coup_xray", "hit_ricci_proplyd",
        "hit_hst_acs", "hit_hst_nic", "hit_spitzer_yso", "hit_mlla", "hit_hc2000", "hit_simbad",
    ]
    tb["n_lit_catalogs"] = sum(tb[c].astype(int) for c in cat_flags)

    # Classify each of our 142 candidates cleanly!
    # Check VISION morphology values first: in VISION Meingast+2016, ClassCog: 1 = star, 0 = galaxy/extended (let's print unique values!)
    print("\n[VISION ClassCog unique values in matched subset]:", tb.loc[tb["hit_vision16"], "vision_ClassCog"].value_counts().to_dict())
    print("[SIMBAD otype values in matched subset]:", tb.loc[tb["hit_simbad"], "simbad_otype"].value_counts().to_dict())

    classes = []
    for _, r in tb.iterrows():
        otype = str(r["simbad_otype"]).strip()
        vcog = str(r["vision_ClassCog"]).strip()
        vsex = r["vision_ClassSex"]
        # 1) Confirmed Substellar / JWST BD / ONC Member / YSO / X-ray young source
        is_jwst_sub = bool(r["hit_jwst_known_bd"] or r["hit_jwst_cand"] or r["hit_jwst_nirspec"] or r["hit_jumbo_luh3"])
        is_onc_simb = otype in ("BD*", "BD?", "LM*", "Y*O", "Y*?", "Or*", "pr*", "TT*", "V*")
        is_young_xray = bool(r["hit_coup_xray"]) and (not np.isfinite(r["coup_meanE_keV"]) or r["coup_meanE_keV"] < 3.2)
        is_gal = (otype in ("G", "GiC", "AGN", "QSO", "SyG", "LSB")) or (bool(r["hit_vision16"]) and vcog in ("0", "G", "gal") and (not np.isfinite(vsex) or vsex < 0.5))
        is_hard_agn = bool(r["hit_coup_xray"]) and np.isfinite(r["coup_meanE_keV"]) and r["coup_meanE_keV"] >= 3.2 and (not is_jwst_sub) and (not is_onc_simb)

        if is_jwst_sub:
            classes.append("Confirmed_JWST_Substellar")
        elif is_onc_simb or bool(r["hit_spitzer_yso"]) or bool(r["hit_ricci_proplyd"]) or is_young_xray:
            classes.append("Confirmed_ONC_YSO_or_Xray")
        elif is_gal or is_hard_agn:
            classes.append("Known_Galaxy_or_AGN")
        elif r["n_lit_catalogs"] > 0:
            classes.append("Known_Deep_NIR_PointSource")
        else:
            classes.append("New_Roman_Only_Candidate")
    tb["lit_class"] = classes

    print("\n=== CROSS-MATCH BREAKDOWN OF OUR 142 ROMAN TIER B SUBSTELLAR CANDIDATES ===")
    print(f"Inside JWST Luhman24 footprint: {int(tb['in_jwst_footprint'].sum())} / {len(tb)}")
    for c in cat_flags:
        print(f"  {c:<22}: {int(tb[c].sum()):3d} / {len(tb)}")
    print("\nClassification Summary:")
    for cls, cnt in tb["lit_class"].value_counts().items():
        sub_c = tb[tb["lit_class"] == cls]
        in_j = int(sub_c["in_jwst_footprint"].sum())
        print(f"  {cls:<28}: {cnt:3d} ({100*cnt/len(tb):4.1f}%) | med F213={sub_c['mag_F213'].median():.2f} | in JWST box={in_j}")

    # --- 2. Check ALL Roman clean stars against Luhman 2024 JWST/NIRCam (tables 1,2,3) & NIRSpec! ---
    clean_all = df_all[df_all["is_clean_star"]].reset_index(drop=True)
    sc_all = SkyCoord(clean_all["ra"].to_numpy() * u.deg, clean_all["dec"].to_numpy() * u.deg)
    print("\n=== FULL ROMAN CLEAN CATALOG (N=3,261) RECOVERY OF JWST LUHMAN (2024) SUBSTELLAR CATALOGS ===")
    jwst_recovered = {}
    for label, ldf, lsc in [
        ("JWST_Known_Substellar_T1", luh1_df, luh1_sc),
        ("JWST_NIRCam_Substellar_Cands_T2", luh2_df, luh2_sc),
        ("JWST_JuMBOs_T3", luh3_df, luh3_sc),
        ("JWST_NIRSpec_BDs", nirsp_df, nirsp_sc),
    ]:
        h, idx_m, sep_m = match_one(lsc, clean_all, sc_all, 0.50)
        n_hit = int(np.sum(h))
        med_s = float(np.nanmedian(sep_m) * 1000.0) if n_hit else np.nan
        print(f"  {label:<34}: {n_hit:3d} / {len(ldf):3d} recovered in Roman clean catalog (med sep = {med_s:5.1f} mas)")
        jwst_recovered[label] = {"n_recovered": n_hit, "n_total": int(len(ldf)), "med_sep_mas": med_s}
        # Store Roman matched rows for CMD overlay
        if n_hit > 0:
            rm_idx = idx_m[h]
            sub_r = clean_all.iloc[rm_idx].copy().reset_index(drop=True)
            sub_r["jwst_table"] = label
            sub_r["jwst_sep_mas"] = sep_m[h] * 1000.0
            for col in ["ID", "Name", "OName", "SpType", "SpT", "F162Mmag", "F277Wmag"]:
                if col in ldf.columns:
                    sub_r[f"lit_{col}"] = ldf.loc[h, col].to_numpy()
            jwst_recovered[label + "_df"] = sub_r

    # --- 3. Cross-Match Our 14 Proplyd Candidates & Wide Pair (#262 + #1183) ---
    proplyds = pd.read_csv(TABLE_DIR / "phase2_proplyd_candidates_top50.csv")
    sc_pr = SkyCoord(proplyds["ra"].to_numpy() * u.deg, proplyds["dec"].to_numpy() * u.deg)
    hp_ri, ip_ri, sp_ri = match_one(sc_pr, ricci_df, ricci_sc, 0.80)
    hp_sb, ip_sb, sp_sb = match_one(sc_pr, simb_df, simb_sc, 0.80)
    hp_co, ip_co, sp_co = match_one(sc_pr, coup_df, coup_sc, 0.80)
    proplyds["ricci_proplyd"] = safe_col(ricci_df, ip_ri, "Name")
    proplyds["ricci_OW94"] = safe_col(ricci_df, ip_ri, "[OW94]")
    proplyds["ricci_type"] = safe_col(ricci_df, ip_ri, "Type")
    proplyds["ricci_sep_as"] = sp_ri
    proplyds["simbad_id"] = safe_col(simb_df, ip_sb, "main_id")
    proplyds["simbad_otype"] = safe_col(simb_df, ip_sb, "otype")
    proplyds["coup_id"] = safe_col(coup_df, ip_co, "COUP")

    print("\n=== CROSS-MATCH OF OUR 14 PROPLYD CANDIDATES (incl. #1399 & #230!) ===")
    for _, r in proplyds.iterrows():
        print(
            f"  #{int(r['source_id']):4d} (r={r['r_trap_pc']:.2f}pc, F213={r['mag_F213']:.1f}) | "
            f"Ricci08={r['ricci_proplyd'] or '-':<10} OW94={r['ricci_OW94'] or '-':<9} Type={r['ricci_type'] or '-':<6} | "
            f"SIMBAD={r['simbad_id'] or '-':<20} ({r['simbad_otype'] or '-'}) | COUP={r['coup_id'] or '-'}"
        )

    # Check our imaged wide pair #262 + #1183 specifically!
    pair_ids = [262, 1183]
    pair_df = df_all[df_all["source_id"].isin(pair_ids)].reset_index(drop=True)
    sc_p = SkyCoord(pair_df["ra"].to_numpy() * u.deg, pair_df["dec"].to_numpy() * u.deg)
    print("\n=== CROSS-MATCH OF IMAGED 0.92\" (369 AU) WIDE PAIR #262 + #1183 ===")
    for _, r in pair_df.iterrows():
        sc1 = SkyCoord([r["ra"]] * u.deg, [r["dec"]] * u.deg)
        hits = []
        for cname, ldf, lsc, idcol in [
            ("SIMBAD", simb_df, simb_sc, "main_id"),
            ("JWST-T2", luh2_df, luh2_sc, "ID"),
            ("JuMBO-T3", luh3_df, luh3_sc, "Name"),
            ("Drass16", drass_df, drass_sc, "Ksmag"),
            ("VISION", vis_df, vis_sc, "VISION"),
            ("COUP", coup_df, coup_sc, "COUP"),
            ("HST-ACS", hst_acs_df, hst_acs_sc, "ONCacs"),
            ("Spitzer", spitz_df, spitz_sc, "Seq"),
        ]:
            hm, im, sm = match_one(sc1, ldf, lsc, 0.80)
            if hm[0]:
                val = str(ldf.loc[im[0], idcol]) if idcol in ldf.columns else "hit"
                extra = f" ClassCog={ldf.loc[im[0], 'ClassCog']}" if (cname == "VISION" and "ClassCog" in ldf.columns) else ""
                extra += f" otype={ldf.loc[im[0], 'otype']}" if (cname == "SIMBAD" and "otype" in ldf.columns) else ""
                hits.append(f"{cname}:{val}{extra} ({sm[0]:.2f}\")")
        print(f"  #{int(r['source_id'])} (RA={r['ra']:.5f}, Dec={r['dec']:.5f}, F213={r['mag_F213']:.2f}) -> " + (", ".join(hits) if hits else "NO PRIOR MATCH (Brand-new!)"))

    # --- 4. Save full enriched cross-match tables ---
    out_cols = [
        "source_id", "tile", "ra", "dec", "r_trap_pc",
        "mag_F106", "mag_F146", "mag_F158", "mag_F213", "lim3_F062",
        "col_158_213", "av_nicer", "M_F213_app", "M_F213_dered",
        "c35_F158", "c35_F213", "in_jwst_footprint", "n_lit_catalogs", "lit_class", "near_0p6_1p5_nir",
        "jwst_known_name", "jwst_known_spt", "jwst_cand_id", "jwst_F162M", "jwst_F277W",
        "jumbo_name", "nirspec_spt", "drass_Ks", "vision_id", "vision_Ks", "vision_ClassCog", "vision_ClassSex",
        "coup_id", "coup_meanE_keV", "ricci_name", "hit_hst_acs", "hit_hst_nic", "hit_spitzer_yso", "hit_mlla", "hit_hc2000",
        "simbad_id", "simbad_otype", "simbad_spt",
        "sep_jwst_cand_as", "sep_drass_as", "sep_vision_as", "sep_simbad_as",
    ]
    tb[[c for c in out_cols if c in tb.columns]].to_csv(TABLE_DIR / "phase5_substellar_142_crossmatch.csv", index=False)
    proplyds.to_csv(TABLE_DIR / "phase5_proplyds_crossmatch.csv", index=False)
    # Save brand-new Roman-only candidates sorted by SNR_F213
    new_only = tb[tb["lit_class"] == "New_Roman_Only_Candidate"].sort_values("snr_F213", ascending=False).reset_index(drop=True)
    new_only[[c for c in out_cols if c in new_only.columns]].to_csv(TABLE_DIR / "phase5_new_roman_only_pmo_candidates.csv", index=False)

    # Save summary JSON
    summary = {
        "n_tier_b_total": int(len(tb)),
        "n_inside_jwst_footprint": int(tb["in_jwst_footprint"].sum()),
        "n_outside_jwst_footprint": int((~tb["in_jwst_footprint"]).sum()),
        "per_catalog_hits": {c: int(tb[c].sum()) for c in cat_flags},
        "classification_counts": tb["lit_class"].value_counts().to_dict(),
        "new_roman_only_in_jwst_box": int((new_only["in_jwst_footprint"]).sum()),
        "new_roman_only_outside_jwst_box": int((~new_only["in_jwst_footprint"]).sum()),
        "new_roman_only_median_F213": float(new_only["mag_F213"].median()) if len(new_only) else None,
        "new_roman_only_faintest_F213": float(new_only["mag_F213"].max()) if len(new_only) else None,
        "full_roman_catalog_jwst_recovery": {k: v for k, v in jwst_recovered.items() if not k.endswith("_df")},
        "proplyds_matched_ricci08": int((proplyds["ricci_proplyd"] != "").sum()),
        "proplyds_matched_simbad": int((proplyds["simbad_id"] != "").sum()),
        "jwst_bbox": jwst_bbox,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (TABLE_DIR / "phase5_crossmatch_summary.json").write_text(json.dumps(summary, indent=2))

    # --- 5. Make Publication-Grade Validation Figures (fig09 & fig10) ---
    make_phase5_figures(df_all, tb, jwst_recovered, jwst_bbox, proplyds)
    print(f"\n=== PHASE 5b COMPLETE in {time.time() - t0:.1f}s ===")


def make_phase5_figures(df_all: pd.DataFrame, tb: pd.DataFrame, jwst_rec: dict, jwst_bbox: dict, proplyds: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # --- Figure 9: 3-Panel Literature Cross-Match Validation ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), constrained_layout=True)

    cls_styles = {
        "Confirmed_JWST_Substellar": ("#d62728", "o", 52, "Confirmed JWST Substellar"),
        "Confirmed_ONC_YSO_or_Xray": ("#ff7f0e", "s", 46, "Confirmed ONC / YSO / X-ray"),
        "Known_Deep_NIR_PointSource": ("#1f77b4", "^", 38, "Known Deep NIR (HAWKI/VISION/HST)"),
        "Known_Galaxy_or_AGN": ("#7f7f7f", "x", 40, "Known Galaxy / AGN"),
        "New_Roman_Only_Candidate": ("#9467bd", "D", 44, "Brand-New Roman-Only Candidate"),
    }

    # Panel A: Spatial Map with JWST footprint box!
    ax = axes[0]
    bg_stars = df_all[df_all["is_clean_star"] & (df_all["snr_F213"] >= 8)]
    ax.scatter(bg_stars["ra"], bg_stars["dec"], s=3, c="#dddddd", alpha=0.6, rasterized=True)
    # Draw JWST Luhman24 footprint box
    rect_x = [jwst_bbox["ra_min"], jwst_bbox["ra_max"], jwst_bbox["ra_max"], jwst_bbox["ra_min"], jwst_bbox["ra_min"]]
    rect_y = [jwst_bbox["dec_min"], jwst_bbox["dec_min"], jwst_bbox["dec_max"], jwst_bbox["dec_max"], jwst_bbox["dec_min"]]
    ax.plot(rect_x, rect_y, color="black", ls="--", lw=1.6, label="JWST/NIRCam (Luhman 2024) box")
    for cls, (col, mk, sz, lbl) in cls_styles.items():
        sub = tb[tb["lit_class"] == cls]
        if len(sub) > 0:
            ec = "black" if mk != "x" else col
            ax.scatter(sub["ra"], sub["dec"], s=sz, c=col, marker=mk, edgecolor=ec, lw=0.45, alpha=0.92, label=f"{lbl} ({len(sub)})", zorder=6)
    ax.scatter([TRAP_RA], [TRAP_DEC], s=140, marker="*", color="cyan", edgecolor="black", lw=0.8, zorder=12, label="θ¹ Ori C")
    ax.invert_xaxis()
    ax.set_xlabel("Right Ascension (deg)")
    ax.set_ylabel("Declination (deg)")
    ax.set_title("142 Roman Candidates vs. JWST & Literature")
    ax.legend(fontsize=7.2, loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel B: Roman NIR CMD with Literature Classes + Full-Catalog JWST-Recovered Brown Dwarfs!
    ax = axes[1]
    pt = df_all[df_all["is_clean_star"] & (df_all["snr_F158"] >= 5) & (df_all["snr_F213"] >= 5) & (~df_all["core_hole_F158"]) & (~df_all["core_hole_F213"])]
    ax.scatter(pt["col_158_213"], pt["mag_F213"], s=4, c="#cccccc", alpha=0.45, rasterized=True, label="All clean Roman stars")
    # Overlay Roman-recovered JWST/NIRCam & NIRSpec confirmed substellar objects from full catalog!
    jwst_frames = [jwst_rec[k] for k in jwst_rec if k.endswith("_df")]
    if jwst_frames:
        jf = pd.concat(jwst_frames, ignore_index=True).drop_duplicates("source_id")
        ax.scatter(jf["col_158_213"], jf["mag_F213"], s=32, facecolors="none", edgecolors="black", lw=1.0,
                   label=f"All Roman-detected JWST BDs ({len(jf)})", zorder=5)
    for cls, (col, mk, sz, lbl) in cls_styles.items():
        sub = tb[tb["lit_class"] == cls]
        if len(sub) > 0:
            ec = "black" if mk != "x" else col
            ax.scatter(sub["col_158_213"], sub["mag_F213"], s=sz * 0.85, c=col, marker=mk, edgecolor=ec, lw=0.4, alpha=0.9, label=f"{lbl}", zorder=7)
    for m_ab, mlbl in [(16.5, "~75 M_J"), (20.2, "~13 M_J"), (23.0, "~5 M_J")]:
        ax.axhline(m_ab, color="teal", ls=":", lw=0.9, alpha=0.7)
        ax.text(-0.75, m_ab - 0.16, mlbl, color="teal", fontsize=7.5)
    ax.set_xlim(-0.85, 2.35)
    ax.set_ylim(24.6, 14.5)
    ax.set_xlabel("Roman F158 − F213 (AB mag)")
    ax.set_ylabel("Roman F213 (AB mag)")
    ax.set_title("CMD Validation Against JWST & Literature")
    ax.legend(fontsize=7.0, loc="upper left", framealpha=0.90)
    ax.grid(alpha=0.22)

    # Panel C: Literature Class Distribution by F213 Magnitude Bin (shows Roman pushing past VISTA/HAWKI!)
    ax = axes[2]
    mbins = [20.2, 21.0, 21.8, 22.6, 24.1]
    mlbls = ["20.2–21.0", "21.0–21.8", "21.8–22.6", "22.6–24.0"]
    x_pos = np.arange(len(mlbls))
    bottom = np.zeros(len(mlbls))
    for cls, (col, _, _, lbl) in cls_styles.items():
        counts = []
        for b0, b1 in zip(mbins[:-1], mbins[1:]):
            counts.append(int(np.sum((tb["lit_class"] == cls) & (tb["mag_F213"] >= b0) & (tb["mag_F213"] < b1))))
        counts = np.array(counts)
        if np.sum(counts) > 0:
            ax.bar(x_pos, counts, bottom=bottom, color=col, edgecolor="black", lw=0.4, width=0.62, label=lbl)
            bottom += counts
    for xp, tot in zip(x_pos, bottom):
        ax.text(xp, tot + 1.0, f"N={int(tot)}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(mlbls)
    ax.set_xlabel("Roman F213 Magnitude Bin (AB mag)")
    ax.set_ylabel("Number of Tier B Substellar Candidates")
    ax.set_title("Discovery Frontier by Magnitude (Brand-New vs. Known)")
    ax.set_ylim(0, max(bottom) * 1.32)
    ax.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(FIG_DIR / "fig09_literature_crossmatch_validation.png")
    plt.close(fig)

    # --- Figure 10: 5-Band Cutout Gallery — Top Confirmed JWST Matches vs. Top Brand-New Roman-Only PMO Candidates! ---
    top_jwst = tb[tb["lit_class"] == "Confirmed_JWST_Substellar"].sort_values("snr_F213", ascending=False).head(4).copy()
    top_jwst["gal_tag"] = "JWST-Conf"
    # If fewer than 4 JWST-confirmed in Tier B, supplement with Confirmed ONC/X-ray
    if len(top_jwst) < 4:
        supp = tb[tb["lit_class"] == "Confirmed_ONC_YSO_or_Xray"].sort_values("snr_F213", ascending=False).head(4 - len(top_jwst)).copy()
        supp["gal_tag"] = "ONC-Conf"
        top_jwst = pd.concat([top_jwst, supp], ignore_index=True)

    # Top 6 Brand-New Roman-Only PMO candidates (highest SNR_F213, clean interior, faint F213 >= 21.5!)
    new_pool = tb[(tb["lit_class"] == "New_Roman_Only_Candidate") & (tb["edge_dist_px"] > 60)].copy()
    new_pool = new_pool.sort_values(["snr_F213"], ascending=False).head(6).copy()
    new_pool["gal_tag"] = "NEW-Roman"

    gal = pd.concat([top_jwst, new_pool], ignore_index=True)
    if len(gal) == 0:
        return

    half = 27
    stamps = {i: {} for i in range(len(gal))}
    for tile in sorted(gal["tile"].unique()):
        sidx = gal.index[gal["tile"] == tile].tolist()
        for filt in FILTERS:
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                data = np.asarray(af["roman"]["data"], dtype=np.float32)
            for idx_r in sidx:
                xc, yc = int(round(gal.loc[idx_r, f"x_{filt}"])), int(round(gal.loc[idx_r, f"y_{filt}"]))
                if half <= xc < data.shape[1] - half and half <= yc < data.shape[0] - half:
                    stamps[idx_r][filt] = data[yc - half : yc + half + 1, xc - half : xc + half + 1].copy()
            del data
            gc.collect()

    nrows = len(gal)
    fig, axes = plt.subplots(nrows, 6, figsize=(15.2, 2.0 * nrows), constrained_layout=True)
    if nrows == 1:
        axes = axes[None, :]

    def _stretch(img: np.ndarray) -> np.ndarray:
        fin = img[np.isfinite(img)]
        if fin.size == 0:
            return np.zeros_like(img)
        med = np.median(fin)
        mad = 1.4826 * np.median(np.abs(fin - med))
        lo = med - 1.5 * max(mad, 1e-3)
        hi = max(np.percentile(fin, 99.6), med + 12.0 * max(mad, 1e-3))
        norm = np.clip((img - lo) / max(hi - lo, 1e-4), 0, 1)
        return np.arcsinh(norm * 6.0) / np.arcsinh(6.0)

    for r_i in range(nrows):
        row = gal.loc[r_i]
        for c_i, filt in enumerate(FILTERS):
            ax = axes[r_i, c_i]
            img = stamps[r_i].get(filt, np.zeros((2 * half + 1, 2 * half + 1)))
            ax.imshow(_stretch(img), origin="lower", cmap="inferno")
            ax.add_patch(plt.Circle((half, half), 5.5, fill=False, edgecolor="cyan", lw=0.85))
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(filt, fontsize=10.5, fontweight="bold")
            if c_i == 0:
                sub_lbl = row["jwst_cand_id"] or row["jwst_known_spt"] or row["simbad_id"] or ("Out-JWST" if not row["in_jwst_footprint"] else "In-JWST")
                ax.set_ylabel(
                    f"#{int(row['source_id'])} [{row['gal_tag']}]\nF213={row['mag_F213']:.2f} (SNR {row['snr_F213']:.0f})\n{str(sub_lbl)[:14]}",
                    fontsize=7.8,
                )
        ax_rgb = axes[r_i, 5]
        if all(f in stamps[r_i] for f in ("F213", "F158", "F106")):
            rgb = np.clip(np.stack([_stretch(stamps[r_i]["F213"]), _stretch(stamps[r_i]["F158"]), _stretch(stamps[r_i]["F106"])], axis=-1), 0, 1)
            ax_rgb.imshow(rgb, origin="lower")
            ax_rgb.add_patch(plt.Circle((half, half), 5.5, fill=False, edgecolor="lime", lw=0.85))
        ax_rgb.set_xticks([]); ax_rgb.set_yticks([])
        if r_i == 0:
            ax_rgb.set_title("NIR RGB (213/158/106)", fontsize=9.8, fontweight="bold")
        if r_i == nrows - 1:
            bar_px = 1.0 / PIXEL_SCALE_ARCSEC
            ax_rgb.plot([5, 5 + bar_px], [6, 6], color="white", lw=2.0)
            ax_rgb.text(5, 9, '1" (400 AU)', color="white", fontsize=7.5, fontweight="bold")

    fig.suptitle("Roman Orion M42 Cross-Match Gallery: Confirmed JWST/ONC Substellar vs. Brand-New Roman-Only Candidates (3.0″ × 3.0″)", fontsize=11.8, fontweight="bold")
    fig.savefig(FIG_DIR / "fig10_new_roman_pmo_and_jwst_cutouts.png")
    plt.close(fig)
    print(f"[Figures] Saved fig09 and fig10 in {FIG_DIR}")


if __name__ == "__main__":
    main()
