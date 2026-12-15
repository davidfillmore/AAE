#!/usr/bin/env python3
"""Phase 6: the young-star selection of script 03 applied to a control field.

The 239 young-star candidates and the 29 published discoveries are selected by colour.  A background star or galaxy can
pass the same cuts: through photometric outliers, crowding, unusual colours, or dust that does not follow the mean reddening
slope.  How many do is measured here on four skycells of the same mosaic without a visible cluster or nebula.

  catalog   Gaia DR3 stars of the control skycells (VizieR, as in script 00) and their F213-anchored catalogue, built by
            the code of script 01 (tests_lib.py).
  select    the selection of script 03 with the constants of the core, on the control field and on the core.
  images    per source: the set of input images, sharpness, centroid, and sky noise in seven filters.  In both fields, every
            zone with a constant set of inputs and at least 40 stars is compared with the rest of its skycell; misaligned
            inputs would blur or displace the stars of a zone, as in the Orion mosaics of Program 1083.

Products: Derived/reanalysis/{gaia_control,control_catalog,control_selected,core_selected,control_photometry,
diagnostics_core,diagnostics_control}.parquet, outputs/tables/phase6_control_field.json and phase6_mosaic_test.json.
"""
import argparse
import json

import numpy as np
import pandas as pd

import tests_lib as tl
from config import CARINA_EPOCH_YR, CONTROL_TILES, CONTROL_TILES_EAST, GAIA_DR3_EPOCH_YR, REANALYSIS_DIR, TABLE_DIR, TILES, get_l3_path

TILE_AREA_ARCMIN2 = (5000 * 1.5e-5 * 60) ** 2


def fetch_gaia() -> pd.DataFrame:
    """Gaia DR3 over the control skycells, propagated to the Roman epoch."""
    import asdf

    p0 = tl.phase("00_fetch_gaia_and_calib")
    out = []
    for t in CONTROL_TILES:
        with asdf.open(get_l3_path(t, "F213")) as af:
            w = af["roman"]["meta"]["wcsinfo"]
        txt = p0.curl_fetch(p0.VIZIER_MIRROR, data={"-source": "I/355/gaiadr3", "-c": f"{w['ra']:.4f} {w['dec']:+.4f}", "-c.bm": "5.4", "-out.max": "30000",
                                                    "-out": "Source,RA_ICRS,DE_ICRS,Plx,e_Plx,pmRA,pmDE,RUWE,Gmag,BPmag,RPmag"}, timeout=180)
        out.append(p0.parse_vizier_tsv_tables(txt)[0])
    g = pd.concat(out, ignore_index=True).drop_duplicates("Source").reset_index(drop=True)
    v = {c: pd.to_numeric(g[c], errors="coerce").to_numpy() for c in g.columns if c != "Source"}
    dt = CARINA_EPOCH_YR - GAIA_DR3_EPOCH_YR
    d = pd.DataFrame({"source_id": g["Source"], "ra_2026": v["RA_ICRS"] + np.nan_to_num(v["pmRA"]) * dt / 3.6e6 / np.cos(np.deg2rad(v["DE_ICRS"])),
                      "dec_2026": v["DE_ICRS"] + np.nan_to_num(v["pmDE"]) * dt / 3.6e6, "phot_g_mean_mag": v["Gmag"], "phot_bp_mean_mag": v["BPmag"],
                      "phot_rp_mean_mag": v["RPmag"], "parallax": v["Plx"], "parallax_err": v["e_Plx"], "pmra": v["pmRA"], "pmdec": v["pmDE"], "ruwe": v["RUWE"]})
    d.to_parquet(REANALYSIS_DIR / "gaia_control.parquet", index=False)
    return d


def stage_catalog() -> None:
    g = fetch_gaia()
    c = tl.build_catalog(CONTROL_TILES, g)
    c.to_parquet(REANALYSIS_DIR / "control_catalog.parquet", index=False)
    print(f"[catalog] Gaia {len(g)}; control field {len(c)} sources, {int(c['is_clean_star'].sum())} clean stars; per skycell {c['tile'].value_counts().to_dict()}")


def run_selection(cat: pd.DataFrame, tiles: list[str], fz: dict) -> pd.DataFrame:
    """Photometry and cuts for every source that is bright enough, whether or not it passes the wide net."""
    morph = (~cat["is_ext_F213"]) & (cat["ellip_F213"].fillna(0) < 0.35) & (cat["fwhm_F213"].fillna(0.35) < 0.58) & ((cat["dist_bright_star_as"] >= 4.0) | (cat["mag_F213"] < 17.5))
    ok = morph & ~tl.masks_from_catalog(cat)["fg"] & (cat["snr_F213"] >= 10.0) & (cat["snr_F184"] >= 8.0) & (cat["snr_F158"] >= 8.0)
    sub = tl.l3_photometry(cat.loc[ok], tiles)
    c = tl.select(sub, fz)
    c["net"] = tl.broad_net(cat, fz)[ok.to_numpy()]
    c["mirror"] = tl.select(sub, fz, sign=-1)["yso"]
    if tiles == CONTROL_TILES:
        sub[["source_id", "mag_F062", "mag_F087"] + [k for k in sub.columns if k.startswith(("l3m_", "l3e_"))]].to_parquet(REANALYSIS_DIR / "control_photometry.parquet", index=False)
    keep = ["source_id", "tile", "ra", "dec", "mag_F062", "mag_F087", "mag_F213", "snr_F129", "snr_F158", "snr_F184", "snr_F213"]
    return pd.concat([sub[keep + [k for k in sub.columns if k.startswith("l3s_")]], c], axis=1)


def stage_select() -> None:
    fz = tl.frozen()
    core = pd.read_parquet(tl.MASTER_PATH)
    ctrl = pd.read_parquet(REANALYSIS_DIR / "control_catalog.parquet")
    out = {}
    for name, cat, tiles in (("core", core, TILES), ("control", ctrl, CONTROL_TILES)):
        s = run_selection(cat, tiles, fz)
        s.to_parquet(REANALYSIS_DIR / f"{name}_selected.parquet", index=False)
        y, n = s["yso"] & s["net"], s["net"]
        ref = s["l3c_F213"].between(13.5, 24.5) & (s["l3s_F129"] >= 8)
        out[name] = {"sources": int(len(cat)), "measured": int(len(s)), "in_wide_net": int(n.sum()), "candidates": int(y.sum()), "class1": int((s["class1"] & n).sum()), "class2": int((s["class2"] & n).sum()),
                     "candidates_F213_below_22": int((y & (s["l3c_F213"] <= 22)).sum()), "opposite_excess_all": int(s["mirror"].sum()), "candidates_ignoring_the_wide_net": int(s["yso"].sum()),
                     "per_skycell": {t: int((y & (s["tile"] == t)).sum()) for t in tiles}, "median_F158_F213": float((s["l3c_F158"] - s["l3c_F213"])[ref].median())}
        print(name, out[name])
    (TABLE_DIR / "phase6_control_field.json").write_text(json.dumps(out, indent=1))


def stage_images() -> None:
    from config import NARROW_7_FILTERS

    core, ctrl = pd.read_parquet(tl.MASTER_PATH).set_index("source_id"), pd.read_parquet(REANALYSIS_DIR / "control_catalog.parquet").set_index("source_id")
    for name, cat, tiles in (("core", core, TILES), ("control", ctrl, CONTROL_TILES)):
        tl.all_diagnostics(cat, tiles).to_parquet(REANALYSIS_DIR / f"diagnostics_{name}.parquet")
    out = {}
    for name, cat, tiles in (("core", core, TILES), ("control", ctrl, CONTROL_TILES)):
        d, out[name] = pd.read_parquet(REANALYSIS_DIR / f"diagnostics_{name}.parquet"), {}
        stars = cat["is_clean_star"] & cat["mag_F213"].between(16.5, 20.5)
        for f in NARROW_7_FILTERS:
            use, conc, rows, covered = stars & (cat[f"snr_{f}"] > 20), d[f"f2_{f}"] / d[f"f5_{f}"], [], 0
            for t in tiles:
                k, here = use & (cat["tile"] == t), d.loc[cat["tile"] == t, f"zone_{f}"]
                ref, px, py = conc[k].median(), d.loc[k, f"dx_{f}"].median(), d.loc[k, f"dy_{f}"].median()
                for z, g in d[k].groupby(f"zone_{f}"):
                    if len(g) >= 40:
                        rows.append((int(np.bitwise_count(np.uint32(z))), len(g), conc[g.index].median() / ref - 1, np.hypot(g[f"dx_{f}"].median() - px, g[f"dy_{f}"].median() - py)))
                        covered += int((here == z).sum())
            r = pd.DataFrame(rows, columns=["inputs", "stars", "sharpness", "shift"])
            out[name][f] = {"zones": len(r), "share_of_sources_in_tested_zones": covered / len(cat), "inputs_min_max": [int(r["inputs"].min()), int(r["inputs"].max())],
                            "relative_sharpness_min_max": [float(r["sharpness"].min()), float(r["sharpness"].max())], "centroid_shift_px_median_max": [float(r["shift"].median()), float(r["shift"].max())]}
            print(name, f, out[name][f])
    (TABLE_DIR / "phase6_mosaic_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["catalog", "select", "images"], required=True)
    {"catalog": stage_catalog, "select": stage_select, "images": stage_images}[ap.parse_args().stage]()
