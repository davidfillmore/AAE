#!/usr/bin/env python3
"""Phase 10: real-passband synthetic photometry for the Roman WFI Orion study.

Review items addressed: Valency W8/C8 (cross-filter zero points need spectra, not a log-lambda
interpolation), W6 (colour zero-point inputs), internal CR5 (benchmark / zero-point uncertainty),
CR2 and W1 (isochrone masses on an explicit absolute-magnitude scale) and CR1 (a stellar branch for
the classifier).

Stages (run all by default, or pick with --stages):
  download   fetch and cache every external input under REANALYSIS_DIR/passbands/
  a          passband table (pivot, width, AB-Vega) for Roman WFI and the comparison systems
  b          extinction coefficients A_band/A_V with the real passbands (G23 and F99)
  c          synthetic colour loci in the Roman AB system (stars, PMS photospheres, M/L/T dwarfs)
  d          cross-system colour terms and the colour-term-corrected zero-point audit: science field
             (HAWK-I, VISION, 2MASS, NIRCam; by tile group and by stellar profile) and off-cloud control field
  e          isochrones in Roman AB absolute magnitudes

External inputs (all public, anonymous HTTPS, fetched with curl to a .part file then renamed):
  SVO Filter Profile Service ........ filter curves + metadata (detector type, Vega zero point)
  STScI CALSPEC ..................... alpha_lyr_stis_011.fits (Vega)
  STScI reference atlases ........... Pickles (1998) UVKLIB stellar flux library
  SPLAT repository (GitHub) ......... SpeX Prism Library spectra + source/spectral metadata;
                                      ATMO 2020 evolutionary tracks (CSV copy of Phillips+2020)
  SVO theoretical spectra server .... BT-Settl CIFIST and ATMO 2020 (chemical equilibrium) spectra
  I. Baraffe's model pages .......... BHAC15, COND03 and DUSTY00 isochrones
  Zenodo 5063476 .................... Sonora Bobcat evolution tables
  VizieR (CfA mirror, ASU-TSV) ...... 2MASS, VISION, UKIDSS GCS, VHS, Pan-STARRS1 and Gaia DR3 cones over the
                                      control tiles; 2MASS over the science field

The Phase 1-8 master catalogue, the control catalogue and the empirical PSFs are only read.
"""
import argparse
import io
import json
import re
import subprocess
import tarfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from urllib.parse import quote as urlquote

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from dust_extinction.parameter_averages import F99, G23

from astro_models import HONAKER26_ROMAN_POLYS, compute_roman_extinction_ratios, eval_honaker26_color
from config import (
    ARCHIVE_BASE,
    DERIVED_DIR,
    DIST_MOD,
    FILTER_BAND_UM,
    FILTER_WAVE_UM,
    GAIA_DR3_EPOCH_YR,
    ORION_EPOCH_YR,
    REANALYSIS_DIR,
    TABLE_DIR,
    ensure_dirs,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

PB_DIR = REANALYSIS_DIR / "passbands"
LIT_DIR = DERIVED_DIR / "literature"

C_AA_S = 2.99792458e18          # speed of light, Angstrom / s
SIGMA_SB = 5.670374419e-5       # erg cm^-2 s^-1 K^-4
RSUN_CM = 6.957e10
PC_CM = 3.0856775814913673e18
MJUP_MSUN = 9.5458e-4           # Jupiter mass in solar masses
WAVE = np.arange(3000.0, 26000.0 + 1e-6, 2.0)   # master wavelength grid, Angstrom

ROMAN = ["F062", "F106", "F146", "F158", "F213"]
SVO_FILTERS = {
    "F062": "Roman/WFI.F062", "F087": "Roman/WFI.F087", "F106": "Roman/WFI.F106", "F129": "Roman/WFI.F129",
    "F146": "Roman/WFI.F146", "F158": "Roman/WFI.F158", "F184": "Roman/WFI.F184", "F213": "Roman/WFI.F213",
    "HAWKI_J": "Paranal/HAWKI.J", "HAWKI_H": "Paranal/HAWKI.H", "HAWKI_Ks": "Paranal/HAWKI.Ks",
    "VISTA_J": "Paranal/VISTA.J", "VISTA_H": "Paranal/VISTA.H", "VISTA_Ks": "Paranal/VISTA.Ks",
    "2MASS_J": "2MASS/2MASS.J", "2MASS_H": "2MASS/2MASS.H", "2MASS_Ks": "2MASS/2MASS.Ks",
    "NIRCam_F115W": "JWST/NIRCam.F115W", "NIRCam_F140M": "JWST/NIRCam.F140M",
    "NIRCam_F162M": "JWST/NIRCam.F162M", "NIRCam_F182M": "JWST/NIRCam.F182M",
    "MKO_K": "MKO/NSFCam.K",
    # control-field anchors
    "PS1_g": "PAN-STARRS/PS1.g", "PS1_r": "PAN-STARRS/PS1.r", "PS1_i": "PAN-STARRS/PS1.i",
    "PS1_z": "PAN-STARRS/PS1.z", "PS1_y": "PAN-STARRS/PS1.y",
    "Gaia_G": "GAIA/GAIA3.G", "Gaia_BP": "GAIA/GAIA3.Gbp", "Gaia_RP": "GAIA/GAIA3.Grp",
    "UKIDSS_Z": "UKIRT/UKIDSS.Z", "UKIDSS_Y": "UKIRT/UKIDSS.Y", "UKIDSS_J": "UKIRT/UKIDSS.J",
    "UKIDSS_H": "UKIRT/UKIDSS.H", "UKIDSS_K": "UKIRT/UKIDSS.K",
    "VISTA_Y": "Paranal/VISTA.Y",
}
# Photometric system in which each comparison catalogue reports the band (Roman is AB throughout).
FILTER_SYSTEM = {k: "AB" for k in ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")}
FILTER_SYSTEM.update({k: "AB" for k in ("PS1_g", "PS1_r", "PS1_i", "PS1_z", "PS1_y")})
FILTER_SYSTEM.update({k: "Vega" for k in SVO_FILTERS if k not in FILTER_SYSTEM})

# AB - Vega offsets that are fixed by the catalogue definitions rather than by a Vega spectrum:
# 2MASS zero-magnitude flux densities of Cohen, Wheaton & Megeath (2003): 1594, 1024, 666.7 Jy;
# Gaia (E)DR3 VEGAMAG and AB zero points of Riello et al. (2021).
ABV_CATALOGUE = {
    "2MASS_J": -2.5 * np.log10(1594.0 / 3631.0), "2MASS_H": -2.5 * np.log10(1024.0 / 3631.0),
    "2MASS_Ks": -2.5 * np.log10(666.7 / 3631.0),
    "Gaia_G": 25.8010 - 25.6874, "Gaia_BP": 25.3540 - 25.3385, "Gaia_RP": 25.1040 - 24.7479,
}
# Ground-based JHK systems zero-pointed on 2MASS stars: band -> 2MASS band that anchors it.
TWOMASS_ANCHOR = {
    "HAWKI_J": "2MASS_J", "HAWKI_H": "2MASS_H", "HAWKI_Ks": "2MASS_Ks",
    "VISTA_Y": "2MASS_J", "VISTA_J": "2MASS_J", "VISTA_H": "2MASS_H", "VISTA_Ks": "2MASS_Ks",
    "UKIDSS_Z": "2MASS_J", "UKIDSS_Y": "2MASS_J", "UKIDSS_J": "2MASS_J", "UKIDSS_H": "2MASS_H",
    "UKIDSS_K": "2MASS_Ks",
}

CONTROL_CATALOG = REANALYSIS_DIR / "control" / "control_catalog.parquet"
CONTROL_REPORTS = REANALYSIS_DIR / "control" / "control_phase1_reports.json"
VIZIER_MIRROR = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
# External photometry over the off-cloud control tiles (VizieR table identifiers).
CONTROL_EXTERNAL = {
    "tmass": "II/246/out",            # 2MASS PSC, JHKs (Vega, Cohen+2003 zero points)
    "vision": "J/A+A/587/A153",       # Meingast+2016 VISTA Orion A, JHKs (Vega, tied to 2MASS)
    "ukidss_gcs": "II/319/gcs9",      # UKIDSS DR9 Galactic Clusters Survey, ZYJHK (Vega, WFCAM system)
    "vhs": "II/367/vhs_dr5",          # VISTA Hemisphere Survey DR5, (Y)J(H)Ks (Vega, VISTA system)
    "ps1": "II/349/ps1",              # Pan-STARRS1 DR1 mean PSF photometry, grizy (AB)
    "gaia": "I/355/gaiadr3",          # Gaia DR3, G/BP/RP (Vega) + proper motions
}

SVO_FPS = "https://svo2.cab.inta-csic.es/theory/fps"
SVO_THEORY = "https://svo2.cab.inta-csic.es/theory/newov2/ssap.php"
SPLAT_RAW = "https://raw.githubusercontent.com/aburgasser/splat/main/src/splat"
PICKLES_URL = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/pickles/dat_uvk"
CALSPEC_VEGA_URL = "https://ssb.stsci.edu/cdbs/calspec/alpha_lyr_stis_011.fits"
BARAFFE_URL = "https://perso.ens-lyon.fr/isabelle.baraffe"
SONORA_EVOL_URL = "https://zenodo.org/api/records/5063476/files/evolution_and_photometery.tar.gz/content"

# BT-Settl CIFIST grid subset: every 100 K to 4000 K, coarser above; low gravities only where
# young substellar objects need them.
BT_TEFF_COOL = [1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400,
                2500, 2600, 2700, 2800, 2900, 3000]
BT_TEFF_WARM = [3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800, 3900, 4000,
                4200, 4400, 4600, 4800, 5000, 5500, 6000, 6500, 7000]
BT_LOGG_COOL = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
BT_LOGG_WARM = [3.5, 4.0, 4.5, 5.0]

ISO_AGES_MYR = [1.0, 2.0, 3.0, 5.0, 10.0]
MASS_MARKS_MJUP = [75.0, 13.0, 5.0, 3.0, 2.0]

SPT_DECADE = {"O": 0, "B": 10, "A": 20, "F": 30, "G": 40, "K": 50, "M": 60, "L": 70, "T": 80, "Y": 90}


# --------------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------------
def fetch(url: str, dest: Path, min_bytes: int = 64, max_time: int = 1800) -> Path:
    """curl a URL to dest via a .part file (atomic rename); reuse a cached copy if present."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    res = subprocess.run(
        ["curl", "-fSL", "-sS", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30",
         "--max-time", str(max_time), "-o", str(part), url],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not part.exists() or part.stat().st_size < min_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"download failed (curl {res.returncode}) {url}: {res.stderr.strip()[:160]}")
    part.rename(dest)
    return dest


def fetch_many(jobs: list[tuple[str, Path]], workers: int = 6, label: str = "") -> list[str]:
    """Fetch many (url, dest) pairs; return the list of failures instead of raising."""
    failures: list[str] = []

    def _one(job):
        try:
            fetch(*job)
            return None
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            return f"{job[0]} :: {exc}"

    todo = [j for j in jobs if not (j[1].exists() and j[1].stat().st_size >= 64)]
    if todo:
        print(f"  [{label}] fetching {len(todo)} of {len(jobs)} files ...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(_one, todo):
            if out:
                failures.append(out)
    return failures


def parse_ssap(xml_text: str) -> pd.DataFrame:
    rows = []
    for tr in re.findall(r"<TR>(.*?)</TR>", xml_text, flags=re.S):
        td = re.findall(r"<TD>(.*?)</TD>", tr, flags=re.S)
        fid = re.search(r"fid=(\d+)", tr)
        if len(td) >= 2 and fid:
            rows.append({"teff": float(td[0]), "logg": float(td[1]), "fid": int(fid.group(1))})
    return pd.DataFrame(rows)


def rebin_flux_conserving(w: np.ndarray, f: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Mean f_lambda in each master-grid bin from a finely sampled spectrum (exact for trapezoids)."""
    order = np.argsort(w)
    w, f = w[order], f[order]
    keep = np.concatenate([[True], np.diff(w) > 0])
    w, f = w[keep], f[keep]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(w))])
    step = grid[1] - grid[0]
    edges = np.concatenate([grid - 0.5 * step, [grid[-1] + 0.5 * step]])
    c_e = np.interp(edges, w, cum)
    out = np.diff(c_e) / step
    out[(edges[:-1] < w[0]) | (edges[1:] > w[-1])] = np.nan
    return out


def _bt_binned_path(teff: float, logg: float) -> Path:
    return PB_DIR / "btsettl_cifist" / f"bt_{int(teff):05d}_g{logg:.1f}.npz"


def _bt_fetch_and_bin(job: tuple[float, float, int]) -> str | None:
    teff, logg, fid = job
    out = _bt_binned_path(teff, logg)
    if out.exists():
        return None
    raw = out.with_suffix(".txt")
    try:
        fetch(f"{SVO_THEORY}?model=bt-settl-cifist&fid={fid}&format=ascii", raw, min_bytes=1_000_000)
        arr = pd.read_csv(raw, sep=r"\s+", comment="#", header=None, engine="c", dtype=np.float64).to_numpy()
        w, f = arr[:, 0], arr[:, 1]
        ok = np.isfinite(w) & np.isfinite(f) & (w > 0)
        w, f = w[ok], f[ok]
        order = np.argsort(w)
        w, f = w[order], f[order]
        fbol = float(np.trapezoid(f, w))                      # surface flux, erg cm^-2 s^-1
        flux = rebin_flux_conserving(w, f, WAVE).astype(np.float32)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, flux=flux, teff=teff, logg=logg, fbol=fbol)
        tmp.rename(out)
        raw.unlink(missing_ok=True)       # 44 MB of text per model; the binned copy is what we keep
        return None
    except Exception as exc:  # noqa: BLE001
        raw.unlink(missing_ok=True)
        return f"BT-Settl teff={teff} logg={logg}: {exc}"


def select_spex(spec: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    """Join SPLAT spectral and source metadata and tag the field / young samples used here."""
    m = spec.merge(src, on="SOURCE_KEY", how="left", suffixes=("", "_src"))
    m["snr"] = pd.to_numeric(m["MEDIAN_SNR"], errors="coerce")
    spt_txt = m["LIT_TYPE"].where(m["LIT_TYPE"].notna(), m["NIR_TYPE"])
    spt_txt = spt_txt.where(spt_txt.notna(), m["OPT_TYPE"]).where(lambda s: s.notna(), m["SPEX_TYPE"])
    m["spt_txt"] = spt_txt
    m["spt_code"] = [parse_spt(s) for s in spt_txt]
    grav_nir = m["GRAVITY_CLASS_NIR"].fillna("").str.upper()
    grav_sp = m["SPEX_GRAVITY_CLASSIFICATION"].fillna("").str.upper()
    grav_opt = m["GRAVITY_CLASS_OPTICAL"].fillna("").str.lower()
    lib = m["LIBRARY"].fillna("").str.lower()
    cluster = m["CLUSTER"].fillna("").str.strip()
    plain = (
        (m["QUALITY_FLAG"] == "OK") & m["spt_code"].between(60.0, 89.5)
        & m["LUMINOSITY_CLASS"].isna() & m["METALLICITY_CLASS"].isna()
        & m["BINARY"].isna() & m["SBINARY"].isna()
        & m["OBJECT_TYPE"].isin(["VLM", "STAR"])
    )
    low_g = grav_nir.isin(["VL-G", "INT-G", "LOW-G"]) | grav_opt.isin(["beta", "gamma", "delta"]) | lib.str.contains("young")
    sfr = cluster.isin(["Taurus", "IC348"])
    m["sample"] = ""
    m.loc[plain & (m["snr"] >= 40) & (~low_g) & (lib == "") & cluster.isin(["", "Field"])
          & grav_sp.isin(["", "FLD-G"]), "sample"] = "field"
    m.loc[plain & (m["snr"] >= 30) & low_g & (~sfr), "sample"] = "young"
    m.loc[plain & (m["snr"] >= 30) & sfr, "sample"] = "young_sfr"
    m["gravity"] = np.where(grav_nir != "", grav_nir, np.where(grav_opt != "", grav_opt, ""))
    return m[m["sample"] != ""].reset_index(drop=True)


def control_tile_cones() -> dict[str, tuple[float, float, float]]:
    """Centre (deg) and covering radius (arcmin) of each control tile, from the control catalogue."""
    c = pd.read_parquet(CONTROL_CATALOG, columns=["tile", "ra", "dec"])
    out = {}
    for tile, g in c.groupby("tile"):
        ra0, ra1, de0, de1 = g["ra"].min(), g["ra"].max(), g["dec"].min(), g["dec"].max()
        dec_c = 0.5 * (de0 + de1)
        half_diag = 0.5 * np.hypot((ra1 - ra0) * np.cos(np.radians(dec_c)), de1 - de0) * 60.0
        out[str(tile)] = (float(0.5 * (ra0 + ra1)), float(dec_c), float(half_diag + 0.25))
    return out


def science_field_cone() -> tuple[float, float, float]:
    """Centre (deg) and covering radius (arcmin) of the science field, from the master catalogue."""
    c = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet", columns=["ra", "dec"])
    ra0, ra1, de0, de1 = c["ra"].min(), c["ra"].max(), c["dec"].min(), c["dec"].max()
    dec_c = 0.5 * (de0 + de1)
    half_diag = 0.5 * np.hypot((ra1 - ra0) * np.cos(np.radians(dec_c)), de1 - de0) * 60.0
    return float(0.5 * (ra0 + ra1)), float(dec_c), float(half_diag + 0.25)


def stage_download() -> dict:
    """Fetch every external input. Returns a per-source status report for the summary."""
    status: dict = {}
    PB_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []
    for sid in SVO_FILTERS.values():
        stem = sid.replace("/", "_")
        jobs.append((f"{SVO_FPS}/getdata.php?format=ascii&id={sid}", PB_DIR / "filters" / f"{stem}.dat"))
        jobs.append((f"{SVO_FPS}/fps.php?ID={sid}", PB_DIR / "filters" / f"{stem}.xml"))
    fail = fetch_many(jobs, workers=4, label="SVO filters")
    status["svo_filters"] = {"n": len(SVO_FILTERS), "failures": fail}

    fail = fetch_many([(CALSPEC_VEGA_URL, PB_DIR / "calspec" / "alpha_lyr_stis_011.fits")], label="CALSPEC Vega")
    status["calspec_vega"] = {"failures": fail}

    jobs = [(f"{PICKLES_URL}/pickles_uk.fits", PB_DIR / "pickles" / "pickles_uk.fits")]
    jobs += [(f"{PICKLES_URL}/pickles_uk_{i}.fits", PB_DIR / "pickles" / f"pickles_uk_{i}.fits") for i in range(1, 132)]
    fail = fetch_many(jobs, workers=6, label="Pickles 1998")
    status["pickles1998"] = {"n": 131, "failures": fail}

    jobs = [
        (f"{SPLAT_RAW}/db/source_data.csv", PB_DIR / "spex" / "source_data.csv"),
        (f"{SPLAT_RAW}/db/spectral_data.csv", PB_DIR / "spex" / "spectral_data.csv"),
        (f"{SPLAT_RAW}/resources/Libraries/STANDARDS_DWARF_SPEX-PRISM.csv", PB_DIR / "spex" / "STANDARDS_DWARF_SPEX-PRISM.csv"),
        (f"{SPLAT_RAW}/resources/EvolutionaryModels/atmo2020-ceq.csv", PB_DIR / "isochrones" / "splat_atmo2020-ceq.csv"),
        (f"{BARAFFE_URL}/BHAC15dir/BHAC15_iso.2mass", PB_DIR / "isochrones" / "BHAC15_iso.2mass"),
        (f"{BARAFFE_URL}/COND03_models", PB_DIR / "isochrones" / "COND03_models"),
        (f"{BARAFFE_URL}/DUSTY00_models", PB_DIR / "isochrones" / "DUSTY00_models"),
        (SONORA_EVOL_URL, PB_DIR / "isochrones" / "sonora_bobcat" / "evolution_and_photometery.tar.gz"),
    ]
    fail = fetch_many(jobs, workers=4, label="metadata + isochrones")
    status["metadata_and_isochrones"] = {"failures": fail}

    spec = pd.read_csv(PB_DIR / "spex" / "spectral_data.csv", encoding="utf-8-sig")
    src = pd.read_csv(PB_DIR / "spex" / "source_data.csv", encoding="utf-8-sig")
    sel = select_spex(spec, src)
    jobs = [
        (f"{SPLAT_RAW}/resources/Spectra/Public/SPEX-PRISM/{fn}.gz", PB_DIR / "spex" / "spectra" / f"{fn}.gz")
        for fn in sel["DATA_FILE"]
    ]
    fail = fetch_many(jobs, workers=8, label="SpeX Prism Library")
    status["spex_prism"] = {"n_selected": int(len(sel)), "by_sample": sel["sample"].value_counts().to_dict(), "failures": fail}

    # Model atmospheres from the SVO theoretical-spectra server
    for model in ("bt-settl-cifist", "atmo2020_ceq"):
        fetch(f"{SVO_THEORY}?model={model}&REQUEST=queryData", PB_DIR / "ssap" / f"{model}.xml", min_bytes=1000)
    atmo = parse_ssap((PB_DIR / "ssap" / "atmo2020_ceq.xml").read_text(errors="replace"))
    jobs = [
        (f"{SVO_THEORY}?model=atmo2020_ceq&fid={int(r.fid)}&format=ascii",
         PB_DIR / "atmo2020_ceq" / f"atmo_{int(r.teff):05d}_g{r.logg:.1f}.txt")
        for r in atmo.itertuples()
    ]
    fail = fetch_many(jobs, workers=4, label="ATMO 2020 CEQ spectra")
    status["atmo2020_ceq_spectra"] = {"n": int(len(atmo)), "failures": fail}

    bt = parse_ssap((PB_DIR / "ssap" / "bt-settl-cifist.xml").read_text(errors="replace"))
    want = [(t, g) for t in BT_TEFF_COOL for g in BT_LOGG_COOL] + [(t, g) for t in BT_TEFF_WARM for g in BT_LOGG_WARM]
    lookup = {(r.teff, r.logg): r.fid for r in bt.itertuples()}
    bt_jobs = [(float(t), float(g), int(lookup[(float(t), float(g))])) for t, g in want if (float(t), float(g)) in lookup]
    missing_nodes = [(t, g) for t, g in want if (float(t), float(g)) not in lookup]
    todo = [j for j in bt_jobs if not _bt_binned_path(j[0], j[1]).exists()]
    if todo:
        print(f"  [BT-Settl CIFIST] fetching + binning {len(todo)} of {len(bt_jobs)} spectra (44 MB each, transient) ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        fail = [x for x in ex.map(_bt_fetch_and_bin, todo) if x]
    status["btsettl_cifist_spectra"] = {"n": len(bt_jobs), "grid_nodes_absent_on_server": missing_nodes, "failures": fail}

    # External photometry over the off-cloud control tiles (cone per tile, VizieR ASU-TSV)
    if CONTROL_CATALOG.exists():
        jobs = []
        for tile, (ra, dec, rad) in control_tile_cones().items():
            for key, source in CONTROL_EXTERNAL.items():
                url = (f"{VIZIER_MIRROR}?-source={urlquote(source, safe='/')}&-c={ra:.4f}+{dec:.4f}&-c.rm={rad:.2f}"
                       "&-out.all=1&-out.add=_RAJ2000,_DEJ2000&-out.max=50000")
                jobs.append((url, PB_DIR / "control_external" / f"{key}__{tile}.tsv"))
        fail = fetch_many(jobs, workers=3, label="control-field external catalogues")
        status["control_external"] = {"n": len(jobs), "catalogues": CONTROL_EXTERNAL, "failures": fail}
    else:
        status["control_external"] = {"n": 0, "failures": [], "note": "control catalogue absent; control-field test skipped"}

    # 2MASS over the science field: photometric-system test of the HAWK-I and VISION catalogues, bright-end check
    ra, dec, rad = science_field_cone()
    url = (f"{VIZIER_MIRROR}?-source={urlquote(CONTROL_EXTERNAL['tmass'], safe='/')}&-c={ra:.4f}+{dec:.4f}&-c.rm={rad:.2f}"
           "&-out.all=1&-out.add=_RAJ2000,_DEJ2000&-out.max=50000")
    fail = fetch_many([(url, SCIENCE_TMASS)], label="science-field 2MASS")
    status["science_external"] = {"n": 1, "catalogues": {"tmass": CONTROL_EXTERNAL["tmass"]}, "failures": fail}

    for key, val in status.items():
        nf = len(val.get("failures", []))
        print(f"  [download] {key}: {'OK' if nf == 0 else str(nf) + ' FAILED'}")
        for msg in val.get("failures", [])[:5]:
            print(f"      {msg}")
    return status


# --------------------------------------------------------------------------------------------
# Spectral types
# --------------------------------------------------------------------------------------------
def parse_spt(text) -> float:
    """Spectral type -> decade code (O0=0, B0=10, ..., M0=60, L0=70, T0=80). Ranges are averaged."""
    if not isinstance(text, str):
        return np.nan
    hits = re.findall(r"([OBAFGKMLTY])\s*(\d+(?:\.\d+)?)", text.strip())
    if not hits:
        return np.nan
    vals = [SPT_DECADE[c] + float(n) for c, n in hits[:2]]
    if len(vals) == 2 and abs(vals[1] - vals[0]) > 5:
        vals = vals[:1]
    return float(np.mean(vals))


def spt_label(code: float) -> str:
    if not np.isfinite(code):
        return ""
    letter = {v: k for k, v in SPT_DECADE.items()}[int(code // 10) * 10]
    return f"{letter}{code - int(code // 10) * 10:.1f}".replace(".0", "")


# --------------------------------------------------------------------------------------------
# Passbands and synthetic photometry
# --------------------------------------------------------------------------------------------
class Passband:
    def __init__(self, key: str):
        self.key = key
        self.svo_id = SVO_FILTERS[key]
        stem = self.svo_id.replace("/", "_")
        arr = np.loadtxt(PB_DIR / "filters" / f"{stem}.dat")
        self.wave, self.thr = arr[:, 0], np.clip(arr[:, 1], 0.0, None)
        xml = (PB_DIR / "filters" / f"{stem}.xml").read_text(errors="replace")
        meta = dict(re.findall(r'<PARAM\s+name="([^"]+)"[^>]*?value="([^"]*)"', xml))
        self.photon = meta.get("DetectorType", "0").strip() == "1"
        self.svo_pivot = float(meta["WavelengthPivot"]) if meta.get("WavelengthPivot") else np.nan
        self.svo_vega_zp_jy = float(meta["ZeroPoint"]) if meta.get("ZeroPoint") else np.nan
        self.t_grid = np.interp(WAVE, self.wave, self.thr, left=0.0, right=0.0)
        dw = np.gradient(WAVE)
        if self.photon:      # photon-counting detector: weight f_lambda by lambda
            self.w_num = self.t_grid * WAVE * dw
            self.den = C_AA_S * np.sum(self.t_grid / WAVE * dw)
        else:                # energy-integrating response (e.g. the 2MASS RSRs already carry lambda)
            self.w_num = self.t_grid * dw
            self.den = C_AA_S * np.sum(self.t_grid / WAVE ** 2 * dw)
        self.t_int = np.sum(self.t_grid * dw)
        self.w_cov = self.t_grid * dw

    def pivot(self) -> float:
        dw = np.gradient(WAVE)
        if self.photon:
            return float(np.sqrt(np.sum(self.t_grid * WAVE * dw) / np.sum(self.t_grid / WAVE * dw)))
        return float(np.sqrt(np.sum(self.t_grid * dw) / np.sum(self.t_grid / WAVE ** 2 * dw)))

    def half_max_edges(self) -> tuple[float, float]:
        half = 0.5 * self.thr.max()
        above = np.where(self.thr >= half)[0]
        i0, i1 = above[0], above[-1]
        lo = np.interp(half, [self.thr[i0 - 1], self.thr[i0]], [self.wave[i0 - 1], self.wave[i0]]) if i0 > 0 else self.wave[0]
        hi = np.interp(half, [self.thr[i1 + 1], self.thr[i1]], [self.wave[i1 + 1], self.wave[i1]]) if i1 < len(self.wave) - 1 else self.wave[-1]
        return float(lo), float(hi)

    def effective_width(self) -> float:
        return float(np.trapezoid(self.thr, self.wave) / self.thr.max())

    def fnu(self, flam: np.ndarray, min_coverage: float = 0.995) -> np.ndarray:
        """Band-averaged f_nu (erg s^-1 cm^-2 Hz^-1) for spectra on the master grid (last axis)."""
        f = np.atleast_2d(np.asarray(flam, dtype=np.float64))
        valid = np.isfinite(f)
        cover = (valid @ self.w_cov) / self.t_int
        val = (np.where(valid, f, 0.0) @ self.w_num) / self.den
        return np.where((cover >= min_coverage) & (val > 0), val, np.nan)

    def abmag(self, flam: np.ndarray, min_coverage: float = 0.995) -> np.ndarray:
        return -2.5 * np.log10(self.fnu(flam, min_coverage)) - 48.60


def load_passbands() -> dict[str, Passband]:
    return {k: Passband(k) for k in SVO_FILTERS}


def load_vega() -> np.ndarray:
    with fits.open(PB_DIR / "calspec" / "alpha_lyr_stis_011.fits") as h:
        t = h[1].data
        return np.interp(WAVE, t["WAVELENGTH"].astype(float), t["FLUX"].astype(float), left=np.nan, right=np.nan)


def ext_curve(law: str, rv: float) -> np.ndarray:
    """A_lambda / A_V on the master grid."""
    model = G23(Rv=rv) if law == "G23" else F99(Rv=rv)
    return np.asarray(model(WAVE * 1e-4 * u.micron), dtype=np.float64)


def planck_flam(teff: float) -> np.ndarray:
    lam_cm = WAVE * 1e-8
    x = np.clip(1.438776877 / (lam_cm * teff), 1e-6, 500.0)
    return 1.0 / (lam_cm ** 5 * np.expm1(x))


# --------------------------------------------------------------------------------------------
# Spectral libraries on the master grid
# --------------------------------------------------------------------------------------------
class ModelGrid:
    """Model-atmosphere surface fluxes on the master grid with bilinear (Teff, logg) interpolation."""

    def __init__(self, name: str):
        self.name = name
        self.nodes: dict[tuple[float, float], np.ndarray] = {}
        self.norm: dict[tuple[float, float], float] = {}
        if name == "BT-Settl-CIFIST":
            for p in sorted((PB_DIR / "btsettl_cifist").glob("bt_*.npz")):
                z = np.load(p)
                key = (float(z["teff"]), float(z["logg"]))
                self.nodes[key] = z["flux"].astype(np.float64)
                self.norm[key] = float(z["fbol"]) / (SIGMA_SB * key[0] ** 4)
        elif name == "ATMO2020-CEQ":
            for p in sorted((PB_DIR / "atmo2020_ceq").glob("atmo_*.txt")):
                m = re.match(r"atmo_(\d+)_g([\d.]+)\.txt", p.name)
                arr = np.loadtxt(p)
                w, f = arr[:, 0], arr[:, 1]
                key = (float(m.group(1)), float(m.group(2)))
                self.nodes[key] = np.interp(WAVE, w, f, left=np.nan, right=np.nan)
                self.norm[key] = float(np.trapezoid(f, w)) / (SIGMA_SB * key[0] ** 4)
        else:
            raise ValueError(name)
        self.teffs = np.array(sorted({k[0] for k in self.nodes}))
        self.loggs = np.array(sorted({k[1] for k in self.nodes}))

    def covers(self, teff: float, logg: float) -> bool:
        return bool(self.teffs.min() <= teff <= self.teffs.max()) and len(self.nodes) > 0

    def spectrum(self, teff: float, logg: float) -> np.ndarray | None:
        """Surface f_lambda (erg cm^-2 s^-1 A^-1) renormalised so that the node spectra integrate to
        sigma*Teff^4; None outside the Teff range. logg is clamped to the available nodes."""
        if not self.covers(teff, logg):
            return None
        t_lo = self.teffs[self.teffs <= teff].max()
        t_hi = self.teffs[self.teffs >= teff].min()
        out, wsum = 0.0, 0.0
        for tn in {t_lo, t_hi}:
            wt = 1.0 if t_hi == t_lo else (1.0 - abs(teff - tn) / (t_hi - t_lo))
            gs = np.array(sorted(g for (t, g) in self.nodes if t == tn))
            gc = float(np.clip(logg, gs.min(), gs.max()))
            g_lo, g_hi = gs[gs <= gc].max(), gs[gs >= gc].min()
            for gn in {g_lo, g_hi}:
                wg = 1.0 if g_hi == g_lo else (1.0 - abs(gc - gn) / (g_hi - g_lo))
                node = self.nodes[(tn, gn)] / self.norm[(tn, gn)]
                # interpolate at fixed bolometric flux: scale each node to the target Teff
                out = out + wt * wg * node * (teff / tn) ** 4
                wsum += wt * wg
        return out / wsum

    def closure(self, teff: float, logg: float) -> float:
        """Weighted mean of integral(F_lambda)/sigma*Teff^4 over the nodes used by spectrum(); a value
        far from 1 marks model atmospheres that are not flux-converged at their nominal Teff."""
        if not self.covers(teff, logg):
            return np.nan
        t_lo = self.teffs[self.teffs <= teff].max()
        t_hi = self.teffs[self.teffs >= teff].min()
        acc, wsum = 0.0, 0.0
        for tn in {t_lo, t_hi}:
            wt = 1.0 if t_hi == t_lo else (1.0 - abs(teff - tn) / (t_hi - t_lo))
            gs = np.array(sorted(g for (t, g) in self.nodes if t == tn))
            gc = float(np.clip(logg, gs.min(), gs.max()))
            g_lo, g_hi = gs[gs <= gc].max(), gs[gs >= gc].min()
            for gn in {g_lo, g_hi}:
                wg = 1.0 if g_hi == g_lo else (1.0 - abs(gc - gn) / (g_hi - g_lo))
                acc += wt * wg * self.norm[(tn, gn)]
                wsum += wt * wg
        return float(acc / wsum)


def load_pickles() -> pd.DataFrame:
    with fits.open(PB_DIR / "pickles" / "pickles_uk.fits") as h:
        idx = [(str(a).strip(), str(b).strip()) for a, b in h[1].data]
    rows = []
    for fname, sptype in idx:
        m = re.match(r"^([wr]?)([OBAFGKM])(\d+(?:\.\d+)?)(I{1,3}|IV|V)$", sptype)
        if not m:
            continue
        metal, letter, num, lum = m.groups()
        # compact ranges such as B57V (B5-7) or K01II (K0-1) are written without a separator
        if "." not in num and len(num) == 2 and not (letter == "M" and num == "10"):
            sub = 0.5 * (float(num[0]) + float(num[1]))
        else:
            sub = float(num)
        with fits.open(PB_DIR / "pickles" / f"{fname}.fits") as h:
            t = h[1].data
            w, f = t["WAVELENGTH"].astype(float), t["FLUX"].astype(float)
        flam = np.interp(WAVE, w, f, left=np.nan, right=np.nan)
        flam[flam <= 0] = np.nan
        rows.append({"file": fname, "spt": sptype, "spt_code": SPT_DECADE[letter] + sub, "lum": lum,
                     "metal": metal, "flam": flam})
    return pd.DataFrame(rows)


def load_spex() -> pd.DataFrame:
    spec = pd.read_csv(PB_DIR / "spex" / "spectral_data.csv", encoding="utf-8-sig")
    src = pd.read_csv(PB_DIR / "spex" / "source_data.csv", encoding="utf-8-sig")
    sel = select_spex(spec, src)
    flams, keep = [], []
    for i, fn in enumerate(sel["DATA_FILE"]):
        p = PB_DIR / "spex" / "spectra" / f"{fn}.gz"
        if not p.exists():
            continue
        try:
            with fits.open(p) as h:
                d = np.asarray(h[0].data, dtype=np.float64)
        except Exception:  # noqa: BLE001 - unreadable file is simply skipped and counted
            continue
        if d.ndim != 2 or d.shape[0] < 2:
            continue
        w, f = d[0] * 1e4, d[1]
        ok = np.isfinite(w) & np.isfinite(f) & (w > 0)
        if ok.sum() < 100:
            continue
        w, f = w[ok], f[ok]
        order = np.argsort(w)
        flam = np.interp(WAVE, w[order], f[order], left=np.nan, right=np.nan)
        flams.append(flam)
        keep.append(i)
    out = sel.iloc[keep].reset_index(drop=True)
    out["flam"] = flams
    return out


# --------------------------------------------------------------------------------------------
# Shared context
# --------------------------------------------------------------------------------------------
class Context:
    """Passbands, Vega zero points and spectral libraries, loaded once and shared by all stages."""

    def __init__(self):
        self.pb = load_passbands()
        self.vega = load_vega()
        # AB magnitude of CALSPEC Vega in each band (Vega == 0.0 mag): the spectrum-based AB - Vega
        self.abv_calspec = {k: float(p.abmag(self.vega)[0]) for k, p in self.pb.items()}
        # Adopted AB - Vega: catalogue-defined where one exists (2MASS, Gaia), 2MASS-anchored for the
        # ground-based JHK systems that are zero-pointed on 2MASS stars, CALSPEC Vega otherwise.
        self.abv = dict(self.abv_calspec)
        self.abv_basis = {k: "CALSPEC alpha_lyr_stis_011, Vega = 0" for k in self.pb}
        for k, v in ABV_CATALOGUE.items():
            self.abv[k] = float(v)
            self.abv_basis[k] = ("Cohen+2003 zero-magnitude flux density" if k.startswith("2MASS")
                                 else "Riello+2021 Gaia EDR3 AB and VEGAMAG zero points")
        for k, anchor in TWOMASS_ANCHOR.items():
            self.abv[k] = self.abv_calspec[k] + (ABV_CATALOGUE[anchor] - self.abv_calspec[anchor])
            self.abv_basis[k] = f"CALSPEC Vega colour relative to {anchor}, zero point of Cohen+2003 (2MASS-anchored)"

    @cached_property
    def bt(self) -> ModelGrid:
        return ModelGrid("BT-Settl-CIFIST")

    @cached_property
    def atmo(self) -> ModelGrid:
        return ModelGrid("ATMO2020-CEQ")

    @cached_property
    def pickles(self) -> pd.DataFrame:
        return load_pickles()

    @cached_property
    def spex(self) -> pd.DataFrame:
        return load_spex()

    def ab(self, flams: np.ndarray, keys=None) -> pd.DataFrame:
        """AB magnitudes in every passband for spectra on the master grid."""
        f = np.atleast_2d(np.asarray(flams, dtype=np.float64))
        return pd.DataFrame({k: self.pb[k].abmag(f) for k in (keys or self.pb)})

    def cat(self, flams: np.ndarray, keys=None) -> pd.DataFrame:
        """Magnitudes in the system each catalogue reports (AB for Roman and PS1, Vega otherwise)."""
        t = self.ab(flams, keys)
        for k in t.columns:
            if FILTER_SYSTEM[k] == "Vega":
                t[k] = t[k] - self.abv[k]
        return t


def redden(flam: np.ndarray, alav: np.ndarray, av: float) -> np.ndarray:
    return flam * 10.0 ** (-0.4 * av * alav)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1) + "\n")


def rnd(x, n=4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# --------------------------------------------------------------------------------------------
# Stage a: passband table
# --------------------------------------------------------------------------------------------
def tophat_pivot_um(w0: float, w1: float) -> float:
    """Photon-counting pivot wavelength of a top-hat band."""
    return float(np.sqrt((w1 ** 2 - w0 ** 2) / (2.0 * np.log(w1 / w0))))


def stage_a(ctx: Context) -> dict:
    filters = {}
    for k, p in ctx.pb.items():
        lo, hi = p.half_max_edges()
        rec = {
            "svo_id": p.svo_id,
            "catalogue_system": FILTER_SYSTEM[k],
            "detector_type": "photon-counting" if p.photon else "energy-integrating",
            "pivot_um": rnd(p.pivot() / 1e4, 5),
            "svo_pivot_um": rnd(p.svo_pivot / 1e4, 5),
            "half_max_blue_um": rnd(lo / 1e4, 5),
            "half_max_red_um": rnd(hi / 1e4, 5),
            "fwhm_um": rnd((hi - lo) / 1e4, 5),
            "effective_width_um": rnd(p.effective_width() / 1e4, 5),
            "ab_minus_vega_calspec": rnd(ctx.abv_calspec[k]),
            "ab_minus_vega_svo_zeropoint": rnd(-2.5 * np.log10(p.svo_vega_zp_jy / 3631.0)),
            "ab_minus_vega_adopted": rnd(ctx.abv[k]),
            "ab_minus_vega_adopted_basis": ctx.abv_basis[k],
        }
        if k in FILTER_BAND_UM:
            w0, w1 = FILTER_BAND_UM[k]
            rec["config_tophat_edges_um"] = [w0, w1]
            rec["config_tophat_pivot_um"] = rnd(tophat_pivot_um(w0, w1), 5)
            rec["config_filter_wave_um"] = FILTER_WAVE_UM[k]
            rec["tophat_minus_real_blue_edge_um"] = rnd(w0 - lo / 1e4, 5)
            rec["tophat_minus_real_red_edge_um"] = rnd(w1 - hi / 1e4, 5)
            rec["tophat_minus_real_pivot_um"] = rnd(tophat_pivot_um(w0, w1) - p.pivot() / 1e4, 5)
            rec["config_wave_minus_real_pivot_um"] = rnd(FILTER_WAVE_UM[k] - p.pivot() / 1e4, 5)
        filters[k] = rec
    out = {
        "description": "Passband table from SVO Filter Profile Service curves; photon- or energy-weighted as "
                       "flagged by SVO DetectorType. Wavelengths in micron. AB - Vega is the AB magnitude of "
                       "a zero-magnitude Vega-system source.",
        "vega_spectrum": "CALSPEC alpha_lyr_stis_011.fits (Vega = 0.0 mag in every band)",
        "master_grid_angstrom": [float(WAVE[0]), float(WAVE[-1]), float(WAVE[1] - WAVE[0])],
        "filters": filters,
        "zero_point_convention_shift_mag": {
            "note": "CALSPEC-Vega AB-Vega minus the Cohen+2003 2MASS definition. Predicted AB magnitudes of "
                    "2MASS-anchored catalogues would be fainter by this amount under a CALSPEC Vega = 0 "
                    "convention; it is carried as a systematic of the zero-point audit.",
            **{k: rnd(ctx.abv_calspec[k] - ABV_CATALOGUE[k]) for k in ("2MASS_J", "2MASS_H", "2MASS_Ks")},
        },
    }
    write_json(TABLE_DIR / "phase10_passbands.json", out)
    print("  [a] passband table ->", TABLE_DIR / "phase10_passbands.json")
    for k in ROMAN:
        r = filters[k]
        print(f"      {k}: pivot {r['pivot_um']:.4f} um, 50% edges {r['half_max_blue_um']:.4f}-{r['half_max_red_um']:.4f}, "
              f"W_eff {r['effective_width_um']:.4f}, AB-Vega {r['ab_minus_vega_calspec']:.3f} "
              f"(config top-hat {r['config_tophat_edges_um']}, pivot {r['config_tophat_pivot_um']:.4f})")
    return out


# --------------------------------------------------------------------------------------------
# Stage b: extinction coefficients
# --------------------------------------------------------------------------------------------
EXT_LAWS = [("G23", 3.1), ("G23", 4.0), ("G23", 5.5), ("F99", 3.1), ("F99", 4.0), ("F99", 5.5)]
EXT_TEFF = [2000.0, 2500.0, 2800.0, 3000.0, 3500.0, 4000.0, 5000.0, 6000.0]
EXT_AV = [0.0, 5.0, 10.0, 20.0, 30.0]      # 0 = small-A_V limit, evaluated at A_V = 0.01
EXT_LOGG = 4.0


def band_extinction(ctx: Context, flam: np.ndarray, alav: np.ndarray, av: float, keys=ROMAN) -> dict:
    """A_band / A_V for a source spectrum behind A_V mag of dust (A_V -> 0 limit when av == 0)."""
    av_eff = av if av > 0 else 0.01
    m0 = ctx.ab(flam, keys).iloc[0]
    m1 = ctx.ab(redden(flam, alav, av_eff), keys).iloc[0]
    return {k: float((m1[k] - m0[k]) / av_eff) for k in keys}


def extinction_derived(a: dict) -> dict:
    k062_106, k106_158 = a["F062"] - a["F106"], a["F106"] - a["F158"]
    k158_213, k106_213 = a["F158"] - a["F213"], a["F106"] - a["F213"]
    return {
        "k_F062_F106": k062_106, "k_F106_F158": k106_158, "k_F158_F213": k158_213,
        "slope_optnir": k062_106 / k106_213,          # E(F062-F106)/E(F106-F213)
        "slope_nir": k106_158 / k158_213,             # E(F106-F158)/E(F158-F213) = Q_YHK slope
        "beta_qh2o": (a["F146"] - a["F158"]) / k106_213,
    }


def paper_index_slopes() -> tuple[float, float]:
    """The fixed index slopes the manuscript uses: beta(Q_H2O) from script 04 (G23 R_V 5.5, 3000 K) and
    the Q_YHK slope from script 06 (G23 R_V 5.5, 2800 K), both top-hat + blackbody at A_V = 5."""
    e04 = compute_roman_extinction_ratios(rv=5.5, teff_k=3000.0, av_ref=5.0, model_name="G23")
    e06 = compute_roman_extinction_ratios(rv=5.5, teff_k=2800.0, av_ref=5.0, model_name="G23")
    beta = (e04["F146"] - e04["F158"]) / (e04["F106"] - e04["F213"])
    yhk = (e06["F106"] - e06["F158"]) / (e06["F158"] - e06["F213"])
    return float(beta), float(yhk)


def real_index_slopes(ctx: Context) -> tuple[float, float]:
    """Same two slopes with the real passbands and BT-Settl photospheres (G23 R_V 5.5, A_V = 5)."""
    alav = ext_curve("G23", 5.5)
    beta = extinction_derived(band_extinction(ctx, ctx.bt.spectrum(3000.0, EXT_LOGG), alav, 5.0))["beta_qh2o"]
    yhk = extinction_derived(band_extinction(ctx, ctx.bt.spectrum(2800.0, EXT_LOGG), alav, 5.0))["slope_nir"]
    return float(beta), float(yhk)


def stage_b(ctx: Context) -> dict:
    rows = []
    curves = {(law, rv): ext_curve(law, rv) for law, rv in EXT_LAWS}
    for (law, rv), alav in curves.items():
        for teff in EXT_TEFF:
            paper = compute_roman_extinction_ratios(rv=rv, teff_k=teff, av_ref=5.0, model_name=law)
            pd_ = extinction_derived(paper)
            for sed, flam in (("BT-Settl CIFIST logg 4.0", ctx.bt.spectrum(teff, EXT_LOGG)), ("blackbody", planck_flam(teff))):
                for av in EXT_AV:
                    a = band_extinction(ctx, flam, alav, av)
                    d = extinction_derived(a)
                    row = {"law": law, "rv": rv, "sed": sed, "teff_k": teff, "av": av}
                    row.update({f"A_{k}_over_AV": a[k] for k in ROMAN})
                    row.update(d)
                    row.update({f"paper_A_{k}_over_AV": paper[k] for k in ROMAN})
                    row.update({f"paper_{k}": v for k, v in pd_.items()})
                    rows.append(row)
    df = pd.DataFrame(rows)
    df_out = df.copy()
    df_out["teff_k"] = df_out["teff_k"].astype(int)
    df_out.to_csv(TABLE_DIR / "phase10_extinction_coefficients.csv", index=False, float_format="%.5f")

    def pick(law, rv, teff, av, sed="BT-Settl CIFIST logg 4.0"):
        m = (df["law"] == law) & (df["rv"] == rv) & (df["teff_k"] == teff) & (df["av"] == av) & (df["sed"] == sed)
        return df[m].iloc[0]

    summ = {"definitions": {
        "slope_optnir": "E(F062-F106)/E(F106-F213)", "slope_nir": "E(F106-F158)/E(F158-F213) (also the Q_YHK slope)",
        "beta_qh2o": "(A_F146-A_F158)/(A_F106-A_F213)",
        "real": "SVO passbands, photon-counting, BT-Settl CIFIST logg 4.0 photosphere",
        "paper": "astro_models.compute_roman_extinction_ratios: top-hat bands, blackbody, A_V = 5"}}
    # the settings the manuscript actually uses
    r = pick("G23", 5.5, 3500.0, 5.0)
    rb = pick("G23", 5.5, 3500.0, 5.0, "blackbody")
    summ["script03_G23_Rv5.5_T3500_AV5"] = {
        "A_over_AV_real": {k: rnd(r[f"A_{k}_over_AV"]) for k in ROMAN},
        "A_over_AV_real_passband_blackbody": {k: rnd(rb[f"A_{k}_over_AV"]) for k in ROMAN},
        "A_over_AV_paper": {k: rnd(r[f"paper_A_{k}_over_AV"]) for k in ROMAN},
        "k_real": [rnd(r["k_F062_F106"]), rnd(r["k_F106_F158"]), rnd(r["k_F158_F213"])],
        "k_real_passband_blackbody": [rnd(rb["k_F062_F106"]), rnd(rb["k_F106_F158"]), rnd(rb["k_F158_F213"])],
        "k_paper": [rnd(r["paper_k_F062_F106"]), rnd(r["paper_k_F106_F158"]), rnd(r["paper_k_F158_F213"])],
    }
    r31 = pick("G23", 3.1, 3500.0, 5.0)
    summ["G23_Rv3.1_T3500_AV5"] = {
        "A_over_AV_real": {k: rnd(r31[f"A_{k}_over_AV"]) for k in ROMAN},
        "A_over_AV_paper": {k: rnd(r31[f"paper_A_{k}_over_AV"]) for k in ROMAN},
    }
    summ["slopes_T3500_AV5"] = {
        f"{law}_Rv{rv}": {
            "slope_optnir_real": rnd(pick(law, rv, 3500.0, 5.0)["slope_optnir"]),
            "slope_optnir_real_passband_blackbody": rnd(pick(law, rv, 3500.0, 5.0, "blackbody")["slope_optnir"]),
            "slope_optnir_paper": rnd(pick(law, rv, 3500.0, 5.0)["paper_slope_optnir"]),
            "slope_nir_real": rnd(pick(law, rv, 3500.0, 5.0)["slope_nir"]),
            "slope_nir_real_passband_blackbody": rnd(pick(law, rv, 3500.0, 5.0, "blackbody")["slope_nir"]),
            "slope_nir_paper": rnd(pick(law, rv, 3500.0, 5.0)["paper_slope_nir"]),
        } for law, rv in EXT_LAWS}
    summ["slope_dependence_G23_Rv5.5"] = {
        "optnir_vs_AV_T3500": {str(av): rnd(pick("G23", 5.5, 3500.0, av)["slope_optnir"]) for av in EXT_AV},
        "nir_vs_AV_T3500": {str(av): rnd(pick("G23", 5.5, 3500.0, av)["slope_nir"]) for av in EXT_AV},
        "optnir_vs_Teff_AV5": {str(int(t)): rnd(pick("G23", 5.5, t, 5.0)["slope_optnir"]) for t in EXT_TEFF},
        "nir_vs_Teff_AV5": {str(int(t)): rnd(pick("G23", 5.5, t, 5.0)["slope_nir"]) for t in EXT_TEFF},
    }
    r = pick("G23", 5.5, 3000.0, 5.0)
    summ["beta_qh2o_script04_G23_Rv5.5_T3000_AV5"] = {
        "real": rnd(r["beta_qh2o"]), "paper": rnd(r["paper_beta_qh2o"]),
        "real_passband_blackbody": rnd(pick("G23", 5.5, 3000.0, 5.0, "blackbody")["beta_qh2o"]),
        "real_vs_AV": {str(av): rnd(pick("G23", 5.5, 3000.0, av)["beta_qh2o"]) for av in EXT_AV},
        "real_vs_Teff_AV5": {str(int(t)): rnd(pick("G23", 5.5, t, 5.0)["beta_qh2o"]) for t in EXT_TEFF},
        "real_Rv3.1": rnd(pick("G23", 3.1, 3000.0, 5.0)["beta_qh2o"]),
        "real_F99_Rv5.5": rnd(pick("F99", 5.5, 3000.0, 5.0)["beta_qh2o"]),
    }
    r = pick("G23", 5.5, 2800.0, 5.0)
    summ["q_yhk_slope_script06_G23_Rv5.5_T2800_AV5"] = {
        "real": rnd(r["slope_nir"]), "paper": rnd(r["paper_slope_nir"]),
        "real_passband_blackbody": rnd(pick("G23", 5.5, 2800.0, 5.0, "blackbody")["slope_nir"]),
        "real_vs_AV": {str(av): rnd(pick("G23", 5.5, 2800.0, av)["slope_nir"]) for av in EXT_AV},
        "real_Rv3.1": rnd(pick("G23", 3.1, 2800.0, 5.0)["slope_nir"]),
        "real_F99_Rv5.5": rnd(pick("F99", 5.5, 2800.0, 5.0)["slope_nir"]),
    }
    # How far the "reddening-free" indices drift with A_V when the manuscript's fixed slopes are used
    beta_paper, yhk_paper = paper_index_slopes()
    drift = {}
    for teff in (2500.0, 3000.0, 4000.0):
        flam_t = ctx.bt.spectrum(teff, EXT_LOGG)
        rec = {}
        for av in (2.0, 5.0, 10.0, 15.0, 20.0, 30.0):
            a = band_extinction(ctx, flam_t, curves[("G23", 5.5)], av)
            rec[str(av)] = {
                "dQ_H2O": rnd(((a["F146"] - a["F158"]) - beta_paper * (a["F106"] - a["F213"])) * av, 3),
                "dQ_YHK": rnd(((a["F106"] - a["F158"]) - yhk_paper * (a["F158"] - a["F213"])) * av, 3),
            }
        drift[str(int(teff))] = rec
    summ["index_drift_with_AV_G23_Rv5.5_paper_slopes"] = {
        "note": "Change of Q_H2O = (F146-F158) - beta (F106-F213) [beta = %.4f] and Q_YHK = (F106-F158) - s (F158-F213) "
                "[s = %.4f] produced by A_V mag of G23 R_V = 5.5 dust for a BT-Settl photosphere; zero would be "
                "reddening-free." % (beta_paper, yhk_paper),
        "by_teff_then_AV": drift,
    }
    # slope(R_V) curves for inverting a measured colour-colour slope (fiducial 3500 K, A_V = 5)
    flam = ctx.bt.spectrum(3500.0, EXT_LOGG)
    inv = {}
    for law, lo, hi in (("G23", 2.5, 5.6), ("F99", 2.5, 6.0)):
        rvs = np.round(np.arange(lo, hi + 1e-9, 0.1), 2)
        so, sn = [], []
        for rv in rvs:
            d = extinction_derived(band_extinction(ctx, flam, ext_curve(law, float(rv)), 5.0))
            so.append(d["slope_optnir"]); sn.append(d["slope_nir"])
        inv[law] = {"rv": rvs.tolist(), "slope_optnir": [rnd(x) for x in so], "slope_nir": [rnd(x) for x in sn]}
    summ["slope_vs_rv_T3500_AV5"] = inv
    g = inv["G23"]
    so = np.array(g["slope_optnir"], dtype=float)
    order = np.argsort(so)

    def rv_of(slope):
        return rnd(np.interp(slope, so[order], np.array(g["rv"])[order], left=np.nan, right=np.nan), 2)

    summ["rv_from_measured_optnir_slope_G23_real"] = {
        "monotonic": bool(np.all(np.diff(so) < 0) or np.all(np.diff(so) > 0)),
        "slope_range_real": [rnd(so.min()), rnd(so.max())],
        "slope_1.181": rv_of(1.181), "slope_1.181_plus_0.094": rv_of(1.275), "slope_1.181_minus_0.094": rv_of(1.087),
        "slope_1.030": rv_of(1.030),
        "note": "null = outside the range the G23 parameterisation can produce (R_V 2.5-5.6) with real passbands",
    }
    print("  [b] extinction coefficients ->", TABLE_DIR / "phase10_extinction_coefficients.csv", f"({len(df)} rows)")
    return summ


# --------------------------------------------------------------------------------------------
# Evolutionary models
# --------------------------------------------------------------------------------------------
BARAFFE_FILES = {"BHAC15": "BHAC15_iso.2mass", "COND03": "COND03_models", "DUSTY00": "DUSTY00_models"}
BARAFFE_COLUMNS = {
    "BHAC15": ["mass", "teff", "logl", "logg", "radius", "li", "Mj", "Mh", "Mk"],
    "COND03": ["mass", "teff", "logl", "logg", "radius", "Mv", "Mr", "Mi", "Mj", "Mh", "Mk", "Mll", "Mm"],
    "DUSTY00": ["mass", "teff", "logl", "logg", "radius", "li", "Mv", "Mr", "Mi", "Mj", "Mh", "Mk", "Mll", "Mm"],
}
# System of the K magnitude each evolutionary model publishes, and the passband used here to stand in for it
PUBLISHED_K = {
    "BHAC15": ("2MASS Ks (Vega)", "2MASS_Ks"),
    "COND03": ("CIT K (Vega); MKO K passband used for the colour term", "MKO_K"),
    "DUSTY00": ("CIT K (Vega); MKO K passband used for the colour term", "MKO_K"),
    "SonoraBobcat": ("2MASS Ks (Vega), Sonora Bobcat cloudless atmospheres", "2MASS_Ks"),
}
ATMOSPHERES = ("BT-Settl CIFIST", "ATMO 2020 CEQ")
SYNTH_KEYS = ["F062", "F106", "F129", "F146", "F158", "F184", "F213", "2MASS_J", "2MASS_H", "2MASS_Ks", "MKO_K"]


def parse_baraffe(model: str) -> pd.DataFrame:
    cols = BARAFFE_COLUMNS[model]
    rows, age = [], None
    for line in (PB_DIR / "isochrones" / BARAFFE_FILES[model]).read_text(errors="replace").splitlines():
        m = re.search(r"t\s*\(Gyr\)\s*=\s*([\d.]+)", line)
        if m:
            age = float(m.group(1))
            continue
        if age is None or line.lstrip().startswith("!"):
            continue
        try:
            vals = [float(x) for x in line.split()]
        except ValueError:
            continue
        if len(vals) == len(cols):
            rows.append(dict(zip(cols, vals), age_gyr=age))
    return pd.DataFrame(rows)


def load_atmo_tracks() -> pd.DataFrame:
    t = pd.read_csv(PB_DIR / "isochrones" / "splat_atmo2020-ceq.csv")
    return t.rename(columns={"age": "age_gyr", "temperature": "teff", "luminosity": "logl", "gravity": "logg"})[
        ["mass", "age_gyr", "teff", "logl", "radius", "logg"]]


def load_sonora() -> tuple[pd.DataFrame, object]:
    """Sonora Bobcat [M/H] = 0 evolution blocks and an interpolator for the published 2MASS Ks
    surface-brightness magnitude, Ks(10 pc) + 5 log10(R/Rsun), over (Teff, log g)."""
    from scipy.interpolate import LinearNDInterpolator

    with tarfile.open(PB_DIR / "isochrones" / "sonora_bobcat" / "evolution_and_photometery.tar.gz") as tf:
        evo_txt = tf.extractfile("evolution_tables/evo_tables+0.0/nc+0.0_co1.0_age").read().decode("latin-1")
        mag_txt = tf.extractfile("photometry_tables/mag_table+0.0").read().decode("latin-1")
    rows = []
    for line in evo_txt.splitlines():
        parts = line.split()
        if len(parts) == 6:
            try:
                v = [float(x) for x in parts]
            except ValueError:
                continue
            rows.append({"age_gyr": v[0], "mass": v[1], "logl": v[2], "teff": v[3], "logg": v[4], "radius": v[5]})
    evo = pd.DataFrame(rows)
    pts, val = [], []
    for line in mag_txt.splitlines():
        parts = line.split()
        if len(parts) < 16:
            continue
        try:
            v = [float(x) for x in parts]
        except ValueError:
            continue
        pts.append((v[0] / 100.0, v[1]))                      # Teff/100, log g
        val.append(v[15] + 5.0 * np.log10(v[3]))              # 2MASS Ks + 5 log10(R/Rsun)
    return evo, LinearNDInterpolator(np.array(pts), np.array(val))


def block_at_age(df: pd.DataFrame, age_gyr: float) -> tuple[pd.DataFrame, str]:
    """Isochrone at one age from tabulated age blocks; log-age interpolation at fixed mass if absent."""
    ages = np.array(sorted(df["age_gyr"].unique()))
    hit = np.where(np.isclose(ages, age_gyr, rtol=1e-4, atol=0))[0]
    if len(hit):
        return df[np.isclose(df["age_gyr"], ages[hit[0]])].sort_values("mass").reset_index(drop=True), "tabulated"
    if not (ages.min() < age_gyr < ages.max()):
        return df.iloc[0:0].copy(), "outside tabulated ages"
    lo, hi = ages[ages < age_gyr].max(), ages[ages > age_gyr].min()
    a = df[np.isclose(df["age_gyr"], lo)].assign(mkey=lambda d: d["mass"].round(5)).set_index("mkey")
    b = df[np.isclose(df["age_gyr"], hi)].assign(mkey=lambda d: d["mass"].round(5)).set_index("mkey")
    common = a.index.intersection(b.index)
    w = (np.log10(age_gyr) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    out = (1.0 - w) * a.loc[common] + w * b.loc[common]
    out["age_gyr"] = age_gyr
    out["mass"] = common.to_numpy(dtype=float)
    return (out.sort_values("mass").reset_index(drop=True),
            f"interpolated in log age between the {lo * 1e3:g} and {hi * 1e3:g} Myr blocks at fixed mass")


def atmo_at_age(tracks: pd.DataFrame, age_gyr: float) -> tuple[pd.DataFrame, str]:
    rows = []
    for mass, g in tracks.groupby("mass"):
        g = g.sort_values("age_gyr")
        la = np.log10(g["age_gyr"].to_numpy())
        x = np.log10(age_gyr)
        if not (la[0] - 1e-9 <= x <= la[-1] + 1e-9):
            continue
        rows.append({"mass": float(mass), "age_gyr": age_gyr,
                     **{c: float(np.interp(x, la, g[c].to_numpy())) for c in ("teff", "logl", "radius", "logg")}})
    return pd.DataFrame(rows).sort_values("mass").reset_index(drop=True), "interpolated along each mass track (dense log-age grid)"


def isochrone_table(ctx: Context) -> pd.DataFrame:
    """Every evolutionary model x age x mass x atmosphere library, with Roman AB absolute magnitudes."""
    if getattr(ctx, "_iso", None) is not None:
        return ctx._iso
    sonora_evo, sonora_ks = load_sonora()
    sources = {
        "BHAC15": parse_baraffe("BHAC15"), "COND03": parse_baraffe("COND03"), "DUSTY00": parse_baraffe("DUSTY00"),
        "ATMO2020": load_atmo_tracks(), "SonoraBobcat": sonora_evo,
    }
    grids = {"BT-Settl CIFIST": ctx.bt, "ATMO 2020 CEQ": ctx.atmo}
    out = []
    for model, src in sources.items():
        for age in ISO_AGES_MYR:
            iso, how = atmo_at_age(src, age / 1e3) if model == "ATMO2020" else block_at_age(src, age / 1e3)
            if iso.empty:
                continue
            for atm, grid in grids.items():
                keep, flams = [], []
                for j, r in iso.iterrows():
                    f = grid.spectrum(float(r["teff"]), float(r["logg"]))
                    if f is None:
                        continue
                    keep.append(j); flams.append(f)
                if not keep:
                    continue
                sub = iso.loc[keep].reset_index(drop=True)
                ab = ctx.ab(np.array(flams), SYNTH_KEYS)
                dm = -5.0 * np.log10(sub["radius"].to_numpy() * RSUN_CM / (10.0 * PC_CM))
                rec = pd.DataFrame({
                    "model": model, "atmosphere": atm, "age_myr": age, "age_source": how,
                    "mass_msun": sub["mass"], "mass_mjup": sub["mass"] / MJUP_MSUN,
                    "teff": sub["teff"], "logl": sub["logl"], "logg": sub["logg"], "radius_rsun": sub["radius"],
                })
                for k in ("F062", "F106", "F129", "F146", "F158", "F184", "F213"):
                    rec[f"M_{k}_AB"] = ab[k].to_numpy() + dm
                rec["M_J_2MASS_Vega"] = ab["2MASS_J"].to_numpy() + dm - ctx.abv["2MASS_J"]
                rec["M_H_2MASS_Vega"] = ab["2MASS_H"].to_numpy() + dm - ctx.abv["2MASS_H"]
                rec["M_Ks_2MASS_Vega"] = ab["2MASS_Ks"].to_numpy() + dm - ctx.abv["2MASS_Ks"]
                rec["F213AB_minus_Ks2MASSVega"] = rec["M_F213_AB"] - rec["M_Ks_2MASS_Vega"]
                rec["F213AB_minus_KMKOVega"] = ab["F213"].to_numpy() - (ab["MKO_K"].to_numpy() - ctx.abv["MKO_K"])
                rec["atm_flux_closure"] = [grid.closure(float(t), float(g)) for t, g in zip(sub["teff"], sub["logg"])]
                rec["atm_logg_clamped"] = [not (grid.loggs.min() <= float(g) <= grid.loggs.max()) for g in sub["logg"]]
                if model in ("BHAC15", "COND03", "DUSTY00"):
                    rec["M_K_published"] = sub["Mk"].to_numpy()
                elif model == "SonoraBobcat":
                    sb = sonora_ks(np.column_stack([sub["teff"].to_numpy() / 100.0, sub["logg"].to_numpy()]))
                    rec["M_K_published"] = sb - 5.0 * np.log10(sub["radius"].to_numpy())
                else:
                    rec["M_K_published"] = np.nan
                rec["K_published_system"] = PUBLISHED_K.get(model, ("none published in the track file", ""))[0]
                kkey = PUBLISHED_K.get(model, ("", ""))[1]
                if kkey == "2MASS_Ks":
                    ct = rec["F213AB_minus_Ks2MASSVega"]
                elif kkey == "MKO_K":
                    ct = rec["F213AB_minus_KMKOVega"]
                else:
                    ct = np.nan
                rec["M_F213_AB_from_published_K"] = rec["M_K_published"] + ct
                out.append(rec)
    ctx._iso = pd.concat(out, ignore_index=True)
    return ctx._iso


def interp_at_mass(iso: pd.DataFrame, col: str, mass_mjup: float) -> float:
    g = iso[np.isfinite(iso[col])].sort_values("mass_mjup")
    if len(g) < 2 or not (g["mass_mjup"].iloc[0] <= mass_mjup <= g["mass_mjup"].iloc[-1]):
        return np.nan
    return float(np.interp(np.log10(mass_mjup), np.log10(g["mass_mjup"].to_numpy()), g[col].to_numpy()))


def mass_at_mag(iso: pd.DataFrame, col: str, mag: float) -> float:
    """Mass (M_Jup) at which an isochrone reaches a given absolute magnitude (lowest-mass crossing)."""
    g = iso[np.isfinite(iso[col])].sort_values("mass_mjup")
    lm, y = np.log10(g["mass_mjup"].to_numpy()), g[col].to_numpy()
    for i in range(len(g) - 1):
        if (y[i] - mag) * (y[i + 1] - mag) <= 0 and y[i] != y[i + 1]:
            return float(10 ** (lm[i] + (mag - y[i]) / (y[i + 1] - y[i]) * (lm[i + 1] - lm[i])))
    return np.nan


# --------------------------------------------------------------------------------------------
# Stage c: synthetic colour loci in the Roman AB system
# --------------------------------------------------------------------------------------------
COLOURS = [("F062", "F106"), ("F106", "F146"), ("F146", "F158"), ("F106", "F158"), ("F158", "F213"),
           ("F106", "F213"), ("F106", "F129"), ("F129", "F158"), ("F129", "F213")]
H26_COLOURS = ["F106-F129", "F106-F158", "F106-F213", "F129-F158", "F129-F213", "F158-F213"]
ROMAN_ALL = ["F062", "F106", "F129", "F146", "F158", "F184", "F213"]


def roman_colours(ab: pd.DataFrame, beta_paper: float, yhk_paper: float, beta_real: float, yhk_real: float) -> pd.DataFrame:
    c = pd.DataFrame({f"{a}-{b}": (ab[a] - ab[b]).to_numpy() for a, b in COLOURS})
    c["Q_H2O_paper_beta"] = c["F146-F158"] - beta_paper * c["F106-F213"]
    c["Q_H2O_real_beta"] = c["F146-F158"] - beta_real * c["F106-F213"]
    c["Q_YHK_paper_slope"] = c["F106-F158"] - yhk_paper * c["F158-F213"]
    c["Q_YHK_real_slope"] = c["F106-F158"] - yhk_real * c["F158-F213"]
    return c


def robust_sd(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) >= 3 else np.nan


def stage_c(ctx: Context) -> dict:
    beta_paper, yhk_paper = paper_index_slopes()
    beta_real, yhk_real = real_index_slopes(ctx)
    slopes = (beta_paper, yhk_paper, beta_real, yhk_real)
    colour_cols = [f"{a}-{b}" for a, b in COLOURS] + ["Q_H2O_paper_beta", "Q_H2O_real_beta", "Q_YHK_paper_slope", "Q_YHK_real_slope"]
    frames = []

    # 1) Pickles (1998) flux-calibrated stellar library: dwarfs, subgiants, giants, supergiants
    pk = ctx.pickles
    c = roman_colours(ctx.ab(np.array(pk["flam"].tolist()), ROMAN_ALL), *slopes)
    pop = pk["lum"].map({"V": "MS_dwarf", "IV": "subgiant", "III": "giant", "II": "bright_giant", "I": "supergiant"})
    meta = pd.DataFrame({
        "population": pop.to_numpy(), "library": "Pickles 1998 UVKLIB (flux-calibrated; NIR partly photometry-based)",
        "label": pk["spt"].to_numpy(), "spt_code": pk["spt_code"].to_numpy(),
        "metallicity_flag": pk["metal"].map({"": "solar", "w": "metal-weak", "r": "metal-rich"}).to_numpy(), "n_spectra": 1,
    })
    frames.append(pd.concat([meta, c], axis=1))

    # 2) BT-Settl model dwarfs (log g 4.5 above 4500 K, 5.0 below) and ATMO 2020 cloud-free field dwarfs
    for lib, grid, teffs in (("BT-Settl CIFIST", ctx.bt, [t for t in ctx.bt.teffs]),
                             ("ATMO 2020 CEQ (cloud-free)", ctx.atmo, [t for t in ctx.atmo.teffs if 400 <= t <= 2400])):
        logg = [4.5 if t > 4500 else 5.0 for t in teffs]
        fl = np.array([grid.spectrum(t, g) for t, g in zip(teffs, logg)])
        c = roman_colours(ctx.ab(fl, ROMAN_ALL), *slopes)
        meta = pd.DataFrame({
            "population": ["MS_dwarf_model" if t >= 2400 else "field_MLT_model" for t in teffs], "library": lib,
            "label": [f"Teff {int(t)} K, log g {g:.1f}" for t, g in zip(teffs, logg)],
            "teff": teffs, "logg": logg, "n_spectra": 1,
        })
        frames.append(pd.concat([meta, c], axis=1))

    # 3) PMS photospheres and substellar objects along the evolutionary isochrones
    iso = isochrone_table(ctx)
    sel = iso[
        ((iso["model"] == "BHAC15") & (iso["atmosphere"] == "BT-Settl CIFIST"))
        | ((iso["model"] == "ATMO2020") & (iso["mass_mjup"] <= 80.0))
        | ((iso["model"].isin(["COND03", "DUSTY00"])) & (iso["atmosphere"] == "BT-Settl CIFIST") & (iso["mass_mjup"] <= 80.0))
    ]
    sel = sel[sel["age_myr"].isin([1.0, 2.0, 3.0, 5.0])].reset_index(drop=True)
    ab = pd.DataFrame({k: sel[f"M_{k}_AB"].to_numpy() for k in ROMAN_ALL})
    c = roman_colours(ab, *slopes)
    meta = pd.DataFrame({
        "population": np.where(sel["mass_mjup"] > 75.0, "PMS_star_isochrone", "PMS_substellar_isochrone"),
        "library": (sel["model"] + " tracks + " + sel["atmosphere"] + " spectra").to_numpy(),
        "label": [f"{m} {a:g} Myr {x:.4f} Msun" for m, a, x in zip(sel["model"], sel["age_myr"], sel["mass_msun"])],
        "teff": sel["teff"].to_numpy(), "logg": sel["logg"].to_numpy(), "age_myr": sel["age_myr"].to_numpy(),
        "mass_msun": sel["mass_msun"].to_numpy(), "mass_mjup": sel["mass_mjup"].to_numpy(),
        "M_F213_AB": sel["M_F213_AB"].to_numpy(), "atm_flux_closure": sel["atm_flux_closure"].to_numpy(), "n_spectra": 1,
    })
    frames.append(pd.concat([meta, c], axis=1))

    # 4) SpeX Prism Library M/L/T dwarfs (no coverage of F062): per-object synthesis, per-subtype medians
    sx = ctx.spex
    cs = roman_colours(ctx.ab(np.array(sx["flam"].tolist()), ROMAN_ALL), *slopes)
    obj = pd.concat([sx[["DATA_FILE", "sample", "spt_txt", "spt_code", "gravity", "snr", "CLUSTER"]].reset_index(drop=True), cs], axis=1)
    # split the low-gravity objects by gravity class: VL-G / gamma / delta versus INT-G / beta
    grav = obj["gravity"].fillna("")
    young = obj["sample"] == "young"
    obj.loc[young & grav.isin(["VL-G", "LOW-G", "gamma", "delta"]), "sample"] = "young_vlg"
    obj.loc[young & grav.isin(["INT-G", "beta"]), "sample"] = "young_intg"
    obj.loc[obj["sample"] == "young", "sample"] = "young_unclassified"
    obj.to_parquet(PB_DIR / "spex_synthetic_roman_colours.parquet", index=False)
    obj["bin"] = np.floor(obj["spt_code"] + 0.5)
    sample_pop = {"field": "MLT_field_SpeX", "young_vlg": "MLT_young_VLG_SpeX", "young_intg": "MLT_young_INTG_SpeX",
                  "young_unclassified": "MLT_young_unclassified_SpeX", "young_sfr": "MLT_young_SFR_reddened_SpeX"}
    for sample, g_s in obj.groupby("sample"):
        rows = []
        for b, g in g_s.groupby("bin"):
            if len(g) < 2:
                continue
            row = {"population": sample_pop[sample],
                   "library": "SpeX Prism Library (SPLAT), ground-based 0.7-2.5 um; F062 not covered",
                   "label": spt_label(b), "spt_code": float(b), "n_spectra": int(len(g))}
            for col in colour_cols:
                row[col] = float(np.nanmedian(g[col])) if np.isfinite(g[col]).sum() >= 2 else np.nan
                row[f"sd_{col}"] = robust_sd(g[col])
            sptn = float(b) - 60.0
            for hc in H26_COLOURS:
                for hpop in ("field", "young"):
                    lo, hi = HONAKER26_ROMAN_POLYS[(hc, hpop)]["range"]
                    row[f"h26_{hpop}_{hc}"] = float(eval_honaker26_color(hc, sptn, hpop)) if lo <= sptn <= hi else np.nan
            rows.append(row)
        frames.append(pd.DataFrame(rows))

    loci = pd.concat(frames, ignore_index=True)
    lead = ["population", "library", "label", "spt_code", "teff", "logg", "age_myr", "mass_msun", "mass_mjup",
            "M_F213_AB", "atm_flux_closure", "metallicity_flag", "n_spectra"]
    loci = loci[[c_ for c_ in lead if c_ in loci.columns] + [c_ for c_ in loci.columns if c_ not in lead]]
    loci.to_csv(TABLE_DIR / "phase10_synthetic_colour_loci.csv", index=False, float_format="%.4f")

    # Honaker+2026 polynomials versus direct synthesis from the same kind of spectra
    h26 = {}
    for sample, hpop, tag in (("MLT_field_SpeX", "field", "field"), ("MLT_young_VLG_SpeX", "young", "young_VLG"),
                              ("MLT_young_INTG_SpeX", "young", "young_INTG")):
        g = loci[(loci["population"] == sample) & (loci["n_spectra"] >= 3)]
        rec = {}
        for hc in H26_COLOURS:
            d = (g[hc] - g[f"h26_{hpop}_{hc}"]).to_numpy(dtype=float)
            w = g["n_spectra"].to_numpy(dtype=float)
            ok = np.isfinite(d)
            if ok.sum() < 3:
                continue
            rec[hc] = {
                "n_subtype_bins": int(ok.sum()), "spt_range": [spt_label(g["spt_code"][ok].min()), spt_label(g["spt_code"][ok].max())],
                "median_synth_minus_poly": rnd(np.median(d[ok]), 3), "mean_weighted_by_n": rnd(np.average(d[ok], weights=w[ok]), 3),
                "rms": rnd(np.sqrt(np.mean(d[ok] ** 2)), 3), "max_abs": rnd(np.max(np.abs(d[ok])), 3),
                "honaker_quoted_rms": HONAKER26_ROMAN_POLYS[(hc, hpop)]["rms"],
            }
        h26[tag] = rec
    summ = {
        "index_slopes": {"beta_qh2o_paper": rnd(beta_paper), "beta_qh2o_real": rnd(beta_real),
                         "q_yhk_slope_paper": rnd(yhk_paper), "q_yhk_slope_real": rnd(yhk_real)},
        "n_rows": int(len(loci)), "rows_by_population": loci["population"].value_counts().to_dict(),
        "spex_objects": obj["sample"].value_counts().to_dict(),
        "honaker26_polynomials_vs_direct_synthesis": h26,
        "per_object_table": str((PB_DIR / "spex_synthetic_roman_colours.parquet").relative_to(ARCHIVE_BASE)),
    }
    print("  [c] colour loci ->", TABLE_DIR / "phase10_synthetic_colour_loci.csv", f"({len(loci)} rows)")
    return summ


# --------------------------------------------------------------------------------------------
# Stage e: isochrones in Roman AB absolute magnitudes
# --------------------------------------------------------------------------------------------
REVIEWER_CR2 = {"model": "COND03", "age_myr": 1.0, "k_to_f213": 1.84,
                "claims": {13.0: 10.04, 5.0: 11.67, 2.5: 13.33}}
M_F213_SELECTION_CUT = 20.2 - DIST_MOD      # apparent F213 >= 20.2 AB at 400 pc, A = 0


def stage_e(ctx: Context) -> dict:
    iso = isochrone_table(ctx)
    cols = ["model", "atmosphere", "age_myr", "age_source", "mass_msun", "mass_mjup", "teff", "logl", "logg",
            "radius_rsun", "M_F062_AB", "M_F106_AB", "M_F146_AB", "M_F158_AB", "M_F213_AB", "M_J_2MASS_Vega",
            "M_H_2MASS_Vega", "M_Ks_2MASS_Vega", "F213AB_minus_Ks2MASSVega", "M_K_published", "K_published_system",
            "M_F213_AB_from_published_K", "atm_flux_closure", "atm_logg_clamped"]
    iso[cols].to_csv(TABLE_DIR / "phase10_isochrones_roman.csv", index=False, float_format="%.4f")

    marks = []
    for (model, atm, age), g in iso.groupby(["model", "atmosphere", "age_myr"]):
        for mj in MASS_MARKS_MJUP + [2.5]:
            marks.append({
                "model": model, "atmosphere": atm, "age_myr": age, "mass_mjup": mj,
                "teff": interp_at_mass(g, "teff", mj), "logg": interp_at_mass(g, "logg", mj),
                "M_F213_AB": interp_at_mass(g, "M_F213_AB", mj),
                "M_Ks_2MASS_Vega_synth": interp_at_mass(g, "M_Ks_2MASS_Vega", mj),
                "M_K_published": interp_at_mass(g, "M_K_published", mj),
                "M_F213_AB_from_published_K": interp_at_mass(g, "M_F213_AB_from_published_K", mj),
                "F213AB_minus_Ks2MASSVega": interp_at_mass(g, "F213AB_minus_Ks2MASSVega", mj),
                "atm_flux_closure": interp_at_mass(g, "atm_flux_closure", mj),
            })
    marks = pd.DataFrame(marks)
    marks = marks[np.isfinite(marks["M_F213_AB"])].reset_index(drop=True)

    def mark_table(age):
        out = {}
        for (model, atm), g in marks[marks["age_myr"] == age].groupby(["model", "atmosphere"]):
            out[f"{model} | {atm}"] = {f"{mj:g}": rnd(v, 2) for mj, v in zip(g["mass_mjup"], g["M_F213_AB"])}
        return out

    # validation: synthetic 2MASS Ks against the Ks that BHAC15 publish for the same Teff, log g, R
    b = iso[(iso["model"] == "BHAC15") & (iso["atmosphere"] == "BT-Settl CIFIST")]
    val = {}
    for band, pub in (("J", "Mj"), ("H", "Mh"), ("Ks", "Mk")):
        src = parse_baraffe("BHAC15")
        m = b.merge(src[["age_gyr", "mass", pub]].assign(age_myr=lambda d: d["age_gyr"] * 1e3),
                    left_on=["age_myr", "mass_msun"], right_on=["age_myr", "mass"], how="inner")
        d = m[f"M_{band}_2MASS_Vega"] - m[pub]
        val[band] = {"n": int(len(d)), "median_synth_minus_published": rnd(d.median(), 3),
                     "robust_sd": rnd(robust_sd(d), 3), "min": rnd(d.min(), 3), "max": rnd(d.max(), 3)}

    # reviewer CR2: COND 1 Myr published K + 1.84 versus direct synthesis
    cr2 = {}
    for atm in ATMOSPHERES:
        g = iso[(iso["model"] == "COND03") & (iso["age_myr"] == 1.0) & (iso["atmosphere"] == atm)]
        if g.empty:
            continue
        rec = {}
        for mj, claim in REVIEWER_CR2["claims"].items():
            rec[f"{mj:g}"] = {
                "reviewer_M_F213": claim,
                "published_K_plus_1.84": rnd(interp_at_mass(g, "M_K_published", mj) + 1.84, 2),
                "teff": rnd(interp_at_mass(g, "teff", mj), 0), "logg": rnd(interp_at_mass(g, "logg", mj), 2),
                "direct_synthesis_M_F213_AB": rnd(interp_at_mass(g, "M_F213_AB", mj), 2),
                "direct_synthesis_M_Ks_2MASS_Vega": rnd(interp_at_mass(g, "M_Ks_2MASS_Vega", mj), 2),
                "synth_F213AB_minus_Ks2MASSVega": rnd(interp_at_mass(g, "F213AB_minus_Ks2MASSVega", mj), 3),
                "synth_F213AB_minus_KMKOVega": rnd(interp_at_mass(g, "F213AB_minus_KMKOVega", mj), 3),
                "published_K_plus_synth_colour_term": rnd(interp_at_mass(g, "M_F213_AB_from_published_K", mj), 2),
                "atm_flux_closure": rnd(interp_at_mass(g, "atm_flux_closure", mj), 3),
            }
        cr2[atm] = rec

    # F213_AB - Ks_Vega colour term versus Teff for young (log g 3.5) and field (log g 5.0) gravities
    ct = {}
    for atm, grid in (("BT-Settl CIFIST", ctx.bt), ("ATMO 2020 CEQ", ctx.atmo)):
        for logg in (3.5, 5.0):
            rec = {}
            for teff in (600, 800, 1000, 1200, 1500, 1800, 2100, 2400, 2800, 3200, 3600, 4000, 5000):
                f = grid.spectrum(float(teff), logg)
                if f is None:
                    continue
                ab = ctx.ab(f, ["F213", "2MASS_Ks", "MKO_K"]).iloc[0]
                rec[str(teff)] = {"F213AB_minus_Ks2MASSVega": rnd(ab["F213"] - ab["2MASS_Ks"] + ctx.abv["2MASS_Ks"], 3),
                                  "F213AB_minus_KMKOVega": rnd(ab["F213"] - ab["MKO_K"] + ctx.abv["MKO_K"], 3),
                                  "flux_closure": rnd(grid.closure(float(teff), logg), 3)}
            ct[f"{atm} logg {logg}"] = rec

    cut = {}
    for (model, atm, age), g in iso.groupby(["model", "atmosphere", "age_myr"]):
        cut[f"{model} | {atm} | {age:g} Myr"] = rnd(mass_at_mag(g, "M_F213_AB", M_F213_SELECTION_CUT), 2)

    marks.to_csv(PB_DIR / "phase10_isochrone_mass_marks.csv", index=False, float_format="%.4f")
    summ = {
        "n_rows": int(len(iso)),
        "rows_by_model_atmosphere": {f"{k[0]} | {k[1]}": int(v) for k, v in iso.groupby(["model", "atmosphere"]).size().items()},
        "age_source": {f"{k[0]} {k[1]:g} Myr": v for k, v in iso.groupby(["model", "age_myr"])["age_source"].first().items()},
        "M_F213_AB_at_mass_marks_mjup": {f"{age:g} Myr": mark_table(age) for age in ISO_AGES_MYR},
        "bhac15_published_vs_synthetic_2MASS_Vega": val,
        "reviewer_CR2_check_COND03_1Myr": cr2,
        "F213AB_minus_K_Vega_vs_teff": ct,
        "selection_cut": {"apparent_F213_AB": 20.2, "distance_modulus": DIST_MOD, "M_F213_AB": rnd(M_F213_SELECTION_CUT, 3),
                          "mass_mjup_at_cut": cut},
        "mass_marks_table": str((PB_DIR / "phase10_isochrone_mass_marks.csv").relative_to(ARCHIVE_BASE)),
    }
    print("  [e] isochrones ->", TABLE_DIR / "phase10_isochrones_roman.csv", f"({len(iso)} rows)")
    return summ


# --------------------------------------------------------------------------------------------
# Stage d: cross-system colour terms and the zero-point audit
# --------------------------------------------------------------------------------------------
JHK_SYSTEMS = {
    "HAWKI": ("HAWKI_J", "HAWKI_H", "HAWKI_Ks"), "VISTA": ("VISTA_J", "VISTA_H", "VISTA_Ks"),
    "2MASS": ("2MASS_J", "2MASS_H", "2MASS_Ks"), "UKIDSS": ("UKIDSS_J", "UKIDSS_H", "UKIDSS_K"),
}
CT_PAIRS = [p_ for j, h, k in JHK_SYSTEMS.values() for p_ in (("F106", j), ("F146", j), ("F146", h), ("F158", h), ("F213", k))]
CT_PAIRS += [("F106", "UKIDSS_Y"), ("F106", "VISTA_Y"), ("F106", "PS1_y"), ("F106", "PS1_z"), ("F062", "PS1_r"),
             ("F062", "PS1_i"), ("F062", "Gaia_G"), ("F062", "Gaia_RP"), ("F106", "NIRCam_F115W"),
             ("F146", "NIRCam_F140M"), ("F158", "NIRCam_F162M"), ("F213", "NIRCam_F182M"), ("F213", "MKO_K")]
EXT_COLOURS = [c_ for j, h, k in JHK_SYSTEMS.values() for c_ in ((j, h), (h, k), (j, k))]
EXT_COLOURS += [("UKIDSS_Y", "UKIDSS_J"), ("UKIDSS_Z", "UKIDSS_Y"), ("VISTA_Y", "VISTA_J"), ("PS1_g", "PS1_r"),
                ("PS1_r", "PS1_i"), ("PS1_i", "PS1_z"), ("PS1_z", "PS1_y"), ("Gaia_BP", "Gaia_RP"),
                ("NIRCam_F115W", "NIRCam_F162M"), ("NIRCam_F140M", "NIRCam_F162M"), ("NIRCam_F162M", "NIRCam_F182M")]
SCI_TEFF = [2000.0, 2200.0, 2400.0, 2600.0, 2800.0, 3000.0, 3200.0, 3400.0, 3600.0, 3800.0, 4000.0, 4400.0,
            4800.0, 5500.0, 6000.0]
SCI_AV = np.arange(0.0, 40.01, 0.5)
SCI_BINS = [16.0, 17.0, 18.0, 18.5, 19.5, 20.5]
MANUSCRIPT_ZP = {       # Table 1 of the manuscript (log-lambda transformations), for the reproduction check
    "vlt_hawki_drass16": {"n_all": 200, "dZP_F106": 0.580, "dZP_F158": 0.674, "dZP_F213": 0.447, "dCol_106_158": -0.137,
                          "dCol_158_213": 0.108, "n_faint_unclipped": 81, "faint_dZP_F106": 0.543, "faint_dZP_F158": 0.644,
                          "faint_dZP_F213": 0.428, "faint_dCol_158_213": 0.061},
    "vision_vista16": {"n_all": 132, "dZP_F106": 0.616, "dZP_F158": 0.795, "dZP_F213": 0.459, "dCol_106_158": -0.165,
                       "dCol_158_213": 0.228},
}


# The F213 visit coadds of the western science tiles are built from inputs with inconsistent WCS (main-thread
# finding), so every science-field comparison is also reported for the two eastern tiles and for the other four.
TILE_GROUPS = {
    "science_east_x39": ("083m06x39y56", "083m06x39y57"),
    "science_other_four": ("083m06x40y56", "083m06x40y57", "083m06x41y56", "083m06x41y57"),
}
AUDIT_BANDS = ("F106", "F146", "F158", "F213")
C35_WINDOW = (-0.05, 0.10)      # (c35 - stellar locus) that counts as a stellar profile; c35 = flux(r=3 px)/flux(r=5 px)
C35_PRISTINE = (-0.02, 0.10)    # tighter window: stars whose core is undamaged to within ~2 per cent of the locus
C35_CLASSES = [(-9.0, -0.12), (-0.12, -0.05), (-0.05, -0.02), (-0.02, 0.03), (0.03, 0.10), (0.10, 9.0)]
SCIENCE_TMASS = PB_DIR / "science_external" / "tmass__core.tsv"
EPSF_DIR = REANALYSIS_DIR / "epsf"


def colour_term_frame(ctx: Context, flams: np.ndarray) -> pd.DataFrame:
    """Roman(AB) minus catalogue-system magnitudes, and catalogue-system colours, for spectra."""
    t = ctx.cat(flams)
    out = {f"{a}-{b}": (t[a] - t[b]).to_numpy() for a, b in CT_PAIRS}
    out.update({f"{a}-{b}": (t[a] - t[b]).to_numpy() for a, b in EXT_COLOURS})
    return pd.DataFrame(out)


def colour_term_table(ctx: Context) -> pd.DataFrame:
    frames = []

    def add(meta: dict, flams: np.ndarray):
        frames.append(pd.concat([pd.DataFrame(meta), colour_term_frame(ctx, flams)], axis=1))

    # model photospheres: field dwarfs, PMS gravities, cool dwarfs at young and field gravity
    for pop, teffs, logg_of in (
        ("field_dwarf", [t for t in ctx.bt.teffs if t >= 2400], lambda t: 4.5 if t > 4500 else 5.0),
        ("PMS_lowg", [t for t in ctx.bt.teffs if 2000 <= t <= 6000], lambda t: 3.5 if t <= 4000 else 4.0),
        ("young_substellar", [t for t in ctx.bt.teffs if t < 2400], lambda t: 3.5),
        ("field_substellar", [t for t in ctx.bt.teffs if t < 2400], lambda t: 5.0),
    ):
        gs = [logg_of(t) for t in teffs]
        add({"population": pop, "library": "BT-Settl CIFIST", "label": [f"Teff {int(t)} K, log g {g:.1f}" for t, g in zip(teffs, gs)],
             "teff": teffs, "logg": gs, "av": 0.0, "law": "", "n_spectra": 1},
            np.array([ctx.bt.spectrum(t, g) for t, g in zip(teffs, gs)]))
    for pop, logg in (("young_substellar", 3.5), ("field_substellar", 5.0)):
        teffs = [t for t in ctx.atmo.teffs if 500 <= t <= 2400]
        add({"population": pop, "library": "ATMO 2020 CEQ (cloud-free)", "label": [f"Teff {int(t)} K, log g {logg:.1f}" for t in teffs],
             "teff": teffs, "logg": logg, "av": 0.0, "law": "", "n_spectra": 1},
            np.array([ctx.atmo.spectrum(t, logg) for t in teffs]))
    # reddened PMS photospheres: how the terms move along the reddening vector
    for law, rv in (("G23", 5.5), ("G23", 3.1), ("F99", 3.1)):
        alav = ext_curve(law, rv)
        for teff in (2800.0, 3500.0, 4500.0):
            base = ctx.bt.spectrum(teff, 3.5 if teff <= 4000 else 4.0)
            avs = [2.0, 5.0, 10.0, 20.0, 30.0]
            add({"population": "PMS_lowg_reddened", "library": "BT-Settl CIFIST",
                 "label": [f"Teff {int(teff)} K, A_V {a:g}, {law} R_V {rv}" for a in avs],
                 "teff": teff, "logg": 3.5 if teff <= 4000 else 4.0, "av": avs, "law": f"{law} Rv={rv}", "n_spectra": 1},
                np.array([redden(base, alav, a) for a in avs]))
    # empirical: Pickles stars (NIR unreliable, flagged) and SpeX M/L/T subtype medians
    pk = ctx.pickles
    keep = pk["lum"].isin(["V", "III"]) & (pk["metal"] == "")
    add({"population": pk.loc[keep, "lum"].map({"V": "MS_dwarf", "III": "giant"}).to_numpy(),
         "library": "Pickles 1998 UVKLIB (optical reliable; NIR terms scatter by 0.1-0.2 mag)",
         "label": pk.loc[keep, "spt"].to_numpy(), "spt_code": pk.loc[keep, "spt_code"].to_numpy(), "av": 0.0, "law": "", "n_spectra": 1},
        np.array(pk.loc[keep, "flam"].tolist()))
    sx = ctx.spex
    per = pd.concat([sx[["sample", "spt_code", "gravity"]].reset_index(drop=True),
                     colour_term_frame(ctx, np.array(sx["flam"].tolist()))], axis=1)
    grav = per["gravity"].fillna("")
    per.loc[(per["sample"] == "young") & grav.isin(["VL-G", "LOW-G", "gamma", "delta"]), "sample"] = "young_vlg"
    per.loc[(per["sample"] == "young") & grav.isin(["INT-G", "beta"]), "sample"] = "young_intg"
    per["bin"] = np.floor(per["spt_code"] + 0.5)
    ctx._spex_terms = per
    val_cols = [c_ for c_ in per.columns if "-" in c_]
    rows = []
    for (sample, b), g in per[per["sample"].isin(["field", "young_vlg", "young_intg"])].groupby(["sample", "bin"]):
        if len(g) < 3:
            continue
        row = {"population": {"field": "MLT_field", "young_vlg": "MLT_young_VLG", "young_intg": "MLT_young_INTG"}[sample],
               "library": "SpeX Prism Library (SPLAT)", "label": spt_label(b), "spt_code": float(b), "av": 0.0, "law": "",
               "n_spectra": int(len(g))}
        row.update({c_: (float(np.nanmedian(g[c_])) if np.isfinite(g[c_]).sum() >= 3 else np.nan) for c_ in val_cols})
        rows.append(row)
    frames.append(pd.DataFrame(rows))
    tab = pd.concat(frames, ignore_index=True)
    lead = ["population", "library", "label", "spt_code", "teff", "logg", "av", "law", "n_spectra"]
    return tab[lead + [c_ for c_ in tab.columns if c_ not in lead]]


def boot_median(x, n_boot: int = 1000, seed: int = 10) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return (float(np.median(x)) if len(x) else np.nan), np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    return float(np.median(x)), float(np.std(meds))


def stat(x, nd: int = 3) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    med, se = boot_median(x)
    return {"n": int(len(x)), "median": rnd(med, nd), "se_boot": rnd(se, nd), "robust_sd": rnd(robust_sd(x), nd)}


def bin_stats(mag, delta, edges) -> list[dict]:
    mag, delta = np.asarray(mag, dtype=float), np.asarray(delta, dtype=float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mag >= lo) & (mag < hi) & np.isfinite(delta)
        if m.sum() >= 5:
            out.append({"mag_lo": lo, "mag_hi": hi, **stat(delta[m])})
    return out


def reddened_grid(ctx: Context, law: str, rv: float) -> pd.DataFrame:
    """Catalogue-system magnitudes of BT-Settl PMS photospheres over a (Teff, A_V) grid."""
    cache = ctx.__dict__.setdefault("_grids", {})
    if (law, rv) in cache:
        return cache[(law, rv)]
    alav = ext_curve(law, rv)
    att = 10.0 ** (-0.4 * SCI_AV[:, None] * alav[None, :])
    frames = []
    edges = np.concatenate([[SCI_TEFF[0]], 0.5 * (np.array(SCI_TEFF[1:]) + np.array(SCI_TEFF[:-1])), [SCI_TEFF[-1]]])
    for i, teff in enumerate(SCI_TEFF):
        logg = 3.5 if teff <= 4000 else 4.0
        t = ctx.cat(ctx.bt.spectrum(teff, logg)[None, :] * att)
        t.insert(0, "av", SCI_AV)
        t.insert(0, "teff", teff)
        t["prior_w"] = edges[i + 1] - edges[i]          # flat prior in Teff on a non-uniform grid
        frames.append(t)
    cache[(law, rv)] = pd.concat(frames, ignore_index=True)
    return cache[(law, rv)]


def posterior_terms(grid: pd.DataFrame, colours: list, terms: dict) -> dict:
    """Marginalise colour terms over (Teff, A_V) given observed colours.

    colours: [(band_a, band_b, values, sigma)], terms: {name: (band_a, band_b)}; all bands are grid columns."""
    n = len(colours[0][2])
    chi2 = np.zeros((n, len(grid)))
    for a, b, val, sig in colours:
        model = (grid[a] - grid[b]).to_numpy()
        chi2 += ((np.asarray(val, dtype=float)[:, None] - model[None, :]) / np.asarray(sig, dtype=float)[:, None]) ** 2
    chi2 = np.where(np.isfinite(chi2), chi2, 1e9)
    w = np.exp(-0.5 * (chi2 - chi2.min(axis=1, keepdims=True))) * grid["prior_w"].to_numpy()[None, :]
    w /= w.sum(axis=1, keepdims=True)
    out = {"chi2_min": chi2.min(axis=1)}
    for name, (a, b) in terms.items():
        t = (grid[a] - grid[b]).to_numpy()
        mean = w @ t
        out[name] = mean
        out[name + "_sd"] = np.sqrt(np.clip(w @ t ** 2 - mean ** 2, 0.0, None))
    for q in ("teff", "av"):
        out[q] = w @ grid[q].to_numpy()
    return out


def fixed_teff_terms(grid: pd.DataFrame, teff: float, a: str, b: str, colour_obs, terms: dict) -> dict:
    """Colour terms for one fixed photosphere, reddened until it matches the observed (a - b) colour."""
    g = grid[grid["teff"] == teff].sort_values("av")
    model = (g[a] - g[b]).to_numpy()
    av = np.interp(np.asarray(colour_obs, dtype=float), model, g["av"].to_numpy())
    return {name: np.interp(av, g["av"].to_numpy(), (g[x] - g[y]).to_numpy()) for name, (x, y) in terms.items()}


def science_audit_sample(df_all: pd.DataFrame) -> pd.DataFrame:
    """Exactly the script-06 audit sample: clean, unsaturated, hole-free, SNR > 20 in F106/F158/F213."""
    return df_all[
        df_all["is_clean_star"]
        & (~df_all["core_hole_F106"]) & (~df_all["core_hole_F158"]) & (~df_all["core_hole_F213"])
        & (~df_all["sat_F106"]) & (~df_all["sat_F158"]) & (~df_all["sat_F213"])
        & (df_all["snr_F106"] > 20) & (df_all["snr_F158"] > 20) & (df_all["snr_F213"] > 20)
    ].reset_index(drop=True)


def stellar_c35_locus(df: pd.DataFrame, band: str) -> float:
    """r3/r5 concentration of the stellar (main) mode: clean, unsaturated, isolated, SNR > 50, 17-21 AB."""
    col = f"c35_{band}"
    if df is None or col not in df.columns:
        return np.nan
    m = (df["is_clean_star"] & (~df[f"sat_{band}"]) & (~df[f"core_hole_{band}"]) & (df[f"snr_{band}"] > 50)
         & (df["nn_arcsec"] > 2.0) & df[f"mag_{band}"].between(17.0, 21.0) & np.isfinite(df[col]))
    x = df.loc[m, col].to_numpy(dtype=float)
    if len(x) < 10:
        return np.nan
    med = float(np.median(x))
    for _ in range(3):
        k = np.abs(x - med) < 0.06
        if k.sum() < 10:
            break
        med = float(np.median(x[k]))
    return med


def stellar_profile(df: pd.DataFrame, band: str, locus: dict, window: tuple = C35_WINDOW) -> np.ndarray:
    """True where the band's r3/r5 concentration lies in the window around the stellar locus and the aperture
    was re-centred; resolved, blended, doubled or core-damaged sources fail. All True if no locus is known."""
    ref = locus.get(band, np.nan)
    col = f"c35_{band}"
    if ref is None or not np.isfinite(ref) or col not in df.columns:
        return np.ones(len(df), dtype=bool)
    c35 = df[col].to_numpy(dtype=float)
    ok = np.isfinite(c35) & (c35 >= ref + window[0]) & (c35 <= ref + window[1])
    if f"recentered_{band}" in df.columns:
        ok &= df[f"recentered_{band}"].fillna(False).to_numpy(dtype=bool)
    return ok


def tile_groups(tiles) -> np.ndarray:
    lut = {t: g for g, ts in TILE_GROUPS.items() for t in ts}
    return np.array([lut.get(str(t), "science_other") for t in tiles])


def offsets_summary(d: dict, k: np.ndarray, stellar: dict | None = None) -> dict:
    """Median offsets per band and per colour for the rows in k. With `stellar`, each band uses only the rows
    whose profile is stellar in that band (colours: in both bands)."""
    rec = {}
    for b, v in d.items():
        kb = k & np.isfinite(v)
        if stellar is not None:
            kb &= stellar[b]
        rec[f"dZP_{b}"] = stat(v[kb])
    for name, a, b in (("dCol_106_158", "F106", "F158"), ("dCol_158_213", "F158", "F213")):
        if a in d and b in d:
            kc = k & np.isfinite(d[a] - d[b])
            if stellar is not None:
                kc &= stellar[a] & stellar[b]
            rec[name] = stat((d[a] - d[b])[kc])
    return rec


def strata_summary(d: dict, tiles: np.ndarray, stellar: dict, pristine: dict, per_tile: bool = True) -> dict:
    """Offsets for the eastern science tiles, for the other four and (per_tile) for every tile: all clean stars,
    the stellar-profile subset and the pristine-profile subset, with the fraction that keeps a stellar profile."""
    tiles = np.asarray([str(t) for t in tiles])
    grp = tile_groups(tiles)
    out = {"by_tile_group": {}}
    todo = [(g, grp == g, {"tiles": list(TILE_GROUPS[g])}) for g in TILE_GROUPS]
    if per_tile:
        out["by_tile"] = {}
        todo += [(t, tiles == t, {}) for t in sorted(set(tiles))]
    for name, k, extra in todo:
        frac = lambda masks: {b: (rnd(np.mean(masks[b][k & np.isfinite(d[b])]), 3) if (k & np.isfinite(d[b])).any() else None) for b in d}
        rec = {**extra, "n": int(k.sum()), "all_clean": offsets_summary(d, k), "stellar_profile": offsets_summary(d, k, stellar),
               "pristine_profile": offsets_summary(d, k, pristine), "frac_stellar_profile": frac(stellar),
               "frac_pristine_profile": frac(pristine)}
        out["by_tile_group" if name in TILE_GROUPS else "by_tile"][name] = rec
    return out


def concentration_classes(d: np.ndarray, c35: np.ndarray, ref: float) -> list[dict]:
    """Offset against the r3/r5 concentration relative to the stellar locus, for the r = 3 px magnitudes and
    for the r = 5 px equivalent, d + 2.5 log10(c35 / locus)."""
    c35 = np.where(c35 > 0, c35, np.nan)
    dc = c35 - ref
    d5 = d + 2.5 * np.log10(c35 / ref)
    out = []
    for lo, hi in C35_CLASSES:
        k = np.isfinite(d) & np.isfinite(dc) & (dc >= lo) & (dc < hi)
        if k.sum() >= 4:
            med, se = boot_median(d[k])
            out.append({"c35_minus_locus_lo": lo, "c35_minus_locus_hi": hi, "n": int(k.sum()), "median_r3": rnd(med, 3),
                        "se_boot": rnd(se, 3), "median_r5_equivalent": rnd(np.nanmedian(d5[k]), 3)})
    return out


def load_science_tmass() -> pd.DataFrame | None:
    """2MASS PSC over the science field. m_/e_ columns: Qflg A or B and Cflg 0 in that band (anchors);
    c_/ce_ columns: Qflg A-C (colours for the (Teff, A_V) fit)."""
    if not SCIENCE_TMASS.exists():
        return None
    t = read_vizier_tsv(SCIENCE_TMASS)
    if t.empty:
        return None
    num = lambda col: pd.to_numeric(t[col], errors="coerce").to_numpy(dtype=float)
    q = t["Qflg"].fillna("").astype(str).str.strip()
    cf = t["Cflg"].fillna("").astype(str).str.strip()
    out = pd.DataFrame({"ra": num("_RAJ2000"), "dec": num("_DEJ2000")})
    for i, (b, col) in enumerate((("J", "Jmag"), ("H", "Hmag"), ("Ks", "Kmag"))):
        m_, e_ = num(col), num("e_" + col)
        fin = np.isfinite(m_) & np.isfinite(e_)
        strict = fin & q.str[i].isin(list("AB")).to_numpy() & (cf.str[i] == "0").to_numpy()
        loose = fin & q.str[i].isin(list("ABC")).to_numpy()
        out[f"m_{b}"], out[f"e_{b}"] = np.where(strict, m_, np.nan), np.where(strict, e_, np.nan)
        out[f"c_{b}"], out[f"ce_{b}"] = np.where(loose, m_, np.nan), np.where(loose, e_, np.nan)
    return out[np.isfinite(out["ra"]) & np.isfinite(out["dec"])].reset_index(drop=True)


def system_test_vs_2mass(ctx: Context, cat: pd.DataFrame, system: str, tm: pd.DataFrame, origin_cols: dict | None = None) -> dict:
    """Empirical test of the photometric system of a published JHKs catalogue of the nebula. For the stars it
    shares with 2MASS, (catalogue - 2MASS) in one band is regressed on a 2MASS colour that does not contain that
    band: the slope is ~0 if the catalogue was transformed to the 2MASS system and equals the synthetic
    colour-term slope along the reddening vector if it is on the instrument's natural system. Rows identical to
    2MASS (2MASS values copied in for saturated stars) are dropped."""
    jb, hb, kb = JHK_SYSTEMS[system]
    sc = SkyCoord(pd.to_numeric(cat["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(cat["dec_deg"]).to_numpy() * u.deg)
    idx, sep, _ = sc.match_to_catalog_sky(SkyCoord(tm["ra"].to_numpy() * u.deg, tm["dec"].to_numpy() * u.deg))
    ok = sep.arcsec < 0.4
    t = tm.iloc[idx].reset_index(drop=True)
    grid = reddened_grid(ctx, "G23", 5.5)
    g = grid[grid["teff"] == 3600.0]
    spec = {"J": ("Jmag", "e_Jmag", jb, ("H", "Ks")), "H": ("Hmag", "e_Hmag", hb, ("J", "Ks")), "Ks": ("Ksmag", "e_Ksmag", kb, ("J", "H"))}
    out = {"match_radius_arcsec": 0.4, "n_matched": int(ok.sum()), "bands": {}}
    chi_nat, chi_2m, nb = 0.0, 0.0, 0
    for b, (mcol, ecol, pb, (ca, cb)) in spec.items():
        X = pd.to_numeric(cat[mcol], errors="coerce").to_numpy(dtype=float)
        eX = np.nan_to_num(pd.to_numeric(cat[ecol], errors="coerce").to_numpy(dtype=float), nan=0.0)
        y = X - t[f"m_{b}"].to_numpy()
        x = (t[f"c_{ca}"] - t[f"c_{cb}"]).to_numpy()
        base = ok & np.isfinite(y) & np.isfinite(x) & (eX < 0.06) & (t[f"e_{b}"].to_numpy() < 0.08)
        copied = base & (np.abs(y) < 0.0006)
        k = base & ~copied
        if origin_cols:
            k &= (cat[origin_cols[b]].fillna("").astype(str).str.strip() == "VISION").to_numpy()
        if k.sum() < 30:
            out["bands"][b] = {"n": int(k.sum()), "note": "too few stars"}
            continue
        k[k] = clip_mask(y[k], 3.0)
        xx, yy = x[k], y[k]
        slope = float(np.polyfit(xx, yy, 1)[0])
        rng = np.random.default_rng(12)
        bs = [np.polyfit(xx[j], yy[j], 1)[0] for j in (rng.integers(0, len(xx), len(xx)) for _ in range(400))]
        se = float(np.std(bs))
        lo, hi = np.percentile(xx, [5, 95])
        gx = (g[f"2MASS_{ca}"] - g[f"2MASS_{cb}"]).to_numpy()
        gy = (g[pb] - g[f"2MASS_{b}"]).to_numpy()
        r = (gx >= lo) & (gx <= hi)
        nat = float(np.polyfit(gx[r], gy[r], 1)[0]) if r.sum() >= 3 else np.nan
        med, mse = boot_median(yy)
        out["bands"][b] = {
            "n": int(k.sum()), "n_rows_identical_to_2MASS_dropped": int(copied.sum()),
            "catalogue_mag_range_5_95": [rnd(v, 2) for v in np.percentile(X[k], [5, 95])],
            "median_catalogue_minus_2MASS": rnd(med, 3), "se_boot": rnd(mse, 3), "robust_sd": rnd(robust_sd(yy), 3),
            "colour_index": f"2MASS {ca}-{cb}", "colour_range_5_95": [rnd(lo, 2), rnd(hi, 2)],
            "slope_observed": rnd(slope, 4), "slope_se": rnd(se, 4),
            "slope_if_natural_system": rnd(nat, 4), "slope_if_2MASS_system": 0.0,
        }
        if np.isfinite(nat) and se > 0:
            chi_nat += ((slope - nat) / se) ** 2
            chi_2m += (slope / se) ** 2
            nb += 1
    out["chi2_slopes_if_natural_system"] = rnd(chi_nat, 2)
    out["chi2_slopes_if_2MASS_system"] = rnd(chi_2m, 2)
    out["n_bands_tested"] = nb
    out["preferred_system"] = ("2MASS" if chi_2m < chi_nat else system) if nb else None
    return out


def audit_jhk_survey(ctx: Context, c: pd.DataFrame, cat: pd.DataFrame, system: str, ab_off: tuple, key: str,
                     locus: dict, tmass: pd.DataFrame | None = None, origin_cols: dict | None = None) -> dict:
    """Science-field zero-point audit against one JHKs catalogue: the manuscript's log-lambda transformation
    reproduced, an empirical test of the catalogue's photometric system, then colour-term-corrected offsets with
    the (Teff, A_V) marginalisation, stratified by tile group and by stellar profile."""
    jb, hb, kb = JHK_SYSTEMS[system]
    sc = SkyCoord(c["ra"].to_numpy() * u.deg, c["dec"].to_numpy() * u.deg)
    scc = SkyCoord(pd.to_numeric(cat["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(cat["dec_deg"]).to_numpy() * u.deg)
    idx, sep, _ = sc.match_to_catalog_sky(scc)
    ok = (sep.arcsec < 0.20) & c["mag_F213"].between(16.0, 20.5).to_numpy()
    m = cat.iloc[idx[ok]]
    num = lambda col: pd.to_numeric(m[col], errors="coerce").to_numpy()
    J, H, Ks = num("Jmag"), num("Hmag"), num("Ksmag")
    eJ, eH, eK = num("e_Jmag"), num("e_Hmag"), num("e_Ksmag")
    cc = c.loc[ok].reset_index(drop=True)
    g = (np.isfinite(J) & np.isfinite(H) & np.isfinite(Ks) & np.isfinite(cc["mag_F106"].to_numpy())
         & np.isfinite(cc["mag_F158"].to_numpy()) & np.isfinite(cc["mag_F213"].to_numpy()))
    J, H, Ks, eJ, eH, eK = J[g], H[g], Ks[g], eJ[g], eH[g], eK[g]
    cc = cc.loc[g].reset_index(drop=True)
    roman = {b: cc[f"mag_{b}"].to_numpy(dtype=float) for b in AUDIT_BANDS}
    m106, m158, m213 = roman["F106"], roman["F158"], roman["F213"]
    n = len(cc)
    everyone = np.ones(n, dtype=bool)
    faint = m213 >= 18.5
    tiles = cc["tile"].astype(str).to_numpy()
    grp = tile_groups(tiles)
    stellar = {b: stellar_profile(cc, b, locus) for b in AUDIT_BANDS}
    pristine = {b: stellar_profile(cc, b, locus, C35_PRISTINE) for b in AUDIT_BANDS}
    c35 = {b: np.where(cc[f"c35_{b}"].to_numpy(dtype=float) > 0, cc[f"c35_{b}"].to_numpy(dtype=float), np.nan) for b in AUDIT_BANDS}
    out = {"n": n, "n_faint_18.5_20.5": int(faint.sum()), "catalogue_passbands": system,
           "vega_to_ab_used_by_manuscript": list(ab_off),
           "vega_to_ab_adopted_here": [rnd(ctx.abv[b], 3) for b in (jb, hb, kb)],
           "n_by_tile": {t: int((tiles == t).sum()) for t in sorted(set(tiles))}}

    # (1) manuscript's log-lambda transformation, reproduced
    Jab, Hab, Kab = J + ab_off[0], H + ab_off[1], Ks + ab_off[2]
    p106, p158, p213 = Jab - 0.618 * (Hab - Jab), 0.8424 * Hab + 0.1576 * Jab, 0.9579 * Kab + 0.0421 * Hab
    ll = {"dZP_F106": np.median(m106 - p106), "dZP_F158": np.median(m158 - p158), "dZP_F213": np.median(m213 - p213),
          "dCol_106_158": np.median((m106 - m158) - (p106 - p158)), "dCol_158_213": np.median((m158 - m213) - (p158 - p213)),
          "faint_dZP_F106": np.median(m106[faint] - p106[faint]), "faint_dZP_F158": np.median(m158[faint] - p158[faint]),
          "faint_dZP_F213": np.median(m213[faint] - p213[faint]),
          "faint_dCol_158_213": np.median((m158[faint] - m213[faint]) - (p158[faint] - p213[faint]))}
    ref = MANUSCRIPT_ZP.get(key, {})
    out["log_lambda_reproduction"] = {k: rnd(v, 3) for k, v in ll.items()}
    out["log_lambda_reproduction"]["matches_manuscript_table"] = bool(
        ref.get("n_all") == n and all(abs(ll[k] - v) < 0.0015 for k, v in ref.items() if k in ll))
    dll = {"F106": m106 - p106, "F158": m158 - p158, "F213": m213 - p213}
    out["log_lambda_reproduction_by_tile_group"] = {
        gname: {"n": int((grp == gname).sum()),
                **{f"dZP_{b}": (rnd(np.median(v[grp == gname]), 3) if (grp == gname).any() else None) for b, v in dll.items()},
                **{f"dZP_{b}_stellar_profile": (rnd(np.median(v[(grp == gname) & stellar[b]]), 3) if ((grp == gname) & stellar[b]).any() else None)
                   for b, v in dll.items()}}
        for gname in TILE_GROUPS}

    # (2) which photometric system is the catalogue on?
    if tmass is not None and system != "2MASS":
        test = system_test_vs_2mass(ctx, cat, system, tmass, origin_cols)
    else:
        test = {"skipped": "no 2MASS catalogue of the science field" if tmass is None else "catalogue is 2MASS"}
    out["photometric_system_test_vs_2MASS"] = test
    use_2mass = test.get("preferred_system") == "2MASS"

    # (3) colour-term-corrected comparison
    sJH, sHK = np.sqrt(eJ ** 2 + eH ** 2 + 0.03 ** 2), np.sqrt(eH ** 2 + eK ** 2 + 0.03 ** 2)
    anchors = {"F106": J, "F146": H, "F158": H, "F213": Ks}

    def run(law, rv, bands):
        grid = reddened_grid(ctx, law, rv)
        tm_ = {b: (b, x) for b, x in zip(AUDIT_BANDS, (bands[0], bands[1], bands[1], bands[2]))}
        post = posterior_terms(grid, [(bands[0], bands[1], J - H, sJH), (bands[1], bands[2], H - Ks, sHK)], tm_)
        return grid, post, {b: roman[b] - (anchors[b] + post[b]) for b in tm_}

    def block(bands, full):
        grid, post, d = run("G23", 5.5, bands)
        col1, col2 = d["F106"] - d["F158"], d["F158"] - d["F213"]
        res = {"passbands": list(bands), "n": n}
        for b in AUDIT_BANDS:
            res[f"dZP_{b}"] = {**stat(d[b]), "template_sd_median": rnd(np.nanmedian(post[b + "_sd"]), 3),
                               "colour_term_median": rnd(np.nanmedian(post[b]), 3)}
        res["dCol_106_158"] = {**stat(col1), "difference_of_band_medians": rnd(np.median(d["F106"]) - np.median(d["F158"]), 3)}
        res["dCol_158_213"] = {**stat(col2), "difference_of_band_medians": rnd(np.median(d["F158"]) - np.median(d["F213"]), 3)}
        res["stellar_profile"] = {"n_by_band": {b: int(stellar[b].sum()) for b in AUDIT_BANDS}, **offsets_summary(d, everyone, stellar)}
        res["pristine_profile"] = {"n_by_band": {b: int(pristine[b].sum()) for b in AUDIT_BANDS}, **offsets_summary(d, everyone, pristine)}
        res["faint_18.5_20.5"] = {"n": int(faint.sum()), "all_clean": offsets_summary(d, faint),
                                  "stellar_profile": offsets_summary(d, faint, stellar)}
        res.update(strata_summary(d, tiles, stellar, pristine, per_tile=full))
        if not full:
            return res, d, post
        res["by_F213_bin"] = {f"dZP_{b}": bin_stats(m213, d[b], SCI_BINS) for b in ("F106", "F158", "F213")}
        res["by_F213_bin"]["dCol_158_213"] = bin_stats(m213, col2, SCI_BINS)
        res["by_F213_bin_stellar_profile"] = {f"dZP_{b}": bin_stats(m213[stellar[b]], d[b][stellar[b]], SCI_BINS)
                                              for b in ("F106", "F158", "F213")}
        known = [b for b in AUDIT_BANDS if np.isfinite(locus.get(b, np.nan))]
        res["by_concentration"] = {b: concentration_classes(d[b], c35[b], locus[b]) for b in known}
        res["r5_aperture_equivalent_median"] = {b: rnd(np.nanmedian(d[b] + 2.5 * np.log10(c35[b] / locus[b])), 3) for b in known}
        res["corr_offset_vs_c35"] = {b: rnd(pd.Series(d[b]).corr(pd.Series(c35[b]), method="spearman"), 2) for b in known}
        flag = cc["is_ir_excess_yso"].fillna(False).to_numpy(dtype=bool)
        fs = lambda k: {b: rnd(np.mean(stellar[b][k]), 3) if k.any() else None for b in ("F158", "F213")}
        res["by_ir_excess_flag"] = {"flagged": {"n": int(flag.sum()), "frac_stellar_profile": fs(flag), **offsets_summary(d, flag)},
                                    "not_flagged": {"n": int((~flag).sum()), "frac_stellar_profile": fs(~flag), **offsets_summary(d, ~flag)},
                                    "flagged_with_stellar_F158_and_F213": {"n": int((flag & stellar["F158"] & stellar["F213"]).sum()),
                                                                           **offsets_summary(d, flag & stellar["F158"] & stellar["F213"])}}
        near = cc["nn_arcsec"].to_numpy(dtype=float) <= 2.0
        res["by_neighbour_distance"] = {"nn_le_2_arcsec": {"n": int(near.sum()), **offsets_summary(d, near)},
                                        "nn_gt_2_arcsec": {"n": int((~near).sum()), **offsets_summary(d, ~near)}}
        res["fit_diagnostics"] = {"median_teff": rnd(np.median(post["teff"]), 0), "median_av": rnd(np.median(post["av"]), 2),
                                  "av_16_84": [rnd(x, 2) for x in np.percentile(post["av"], [16, 84])],
                                  "median_chi2_min": rnd(np.median(post["chi2_min"]), 2),
                                  "frac_chi2_min_gt_6": rnd(np.mean(post["chi2_min"] > 6.0), 3)}
        res["log_lambda_minus_colour_term_prediction_median"] = {
            "F106": rnd(np.median(p106 - (J + post["F106"])), 3), "F158": rnd(np.median(p158 - (H + post["F158"])), 3),
            "F213": rnd(np.median(p213 - (Ks + post["F213"])), 3)}
        # sensitivity: fixed photospheres along the reddening vector, another law, good fits only
        var = {}
        terms = {b: (b, x) for b, x in zip(AUDIT_BANDS, (bands[0], bands[1], bands[1], bands[2]))}
        for teff in (2600.0, 3000.0, 4000.0, 5500.0):
            ft = fixed_teff_terms(grid, teff, bands[0], bands[1], J - H, terms)
            var[f"fixed_Teff_{int(teff)}"] = {**{f"dZP_{b}": rnd(np.median(roman[b] - anchors[b] - ft[b]), 3) for b in ("F106", "F158", "F213")},
                                             "dCol_158_213": rnd(np.median((m158 - H - ft["F158"]) - (m213 - Ks - ft["F213"])), 3)}
        _, _, dv = run("G23", 3.1, bands)
        var["G23_Rv3.1"] = {**{f"dZP_{b}": rnd(np.median(dv[b]), 3) for b in ("F106", "F158", "F213")},
                            "dCol_158_213": rnd(np.median(dv["F158"] - dv["F213"]), 3)}
        good = post["chi2_min"] <= 6.0
        var["good_fits_only_chi2_le_6"] = {"n": int(good.sum()), **{f"dZP_{b}": rnd(np.median(d[b][good]), 3) for b in ("F106", "F158", "F213")},
                                           "dCol_158_213": rnd(np.median(col2[good]), 3)}
        res["sensitivity"] = var
        return res, d, post

    blocks = {}
    blocks["natural_system"], d_pref, post_pref = block((jb, hb, kb), full=not use_2mass)
    if system != "2MASS":
        blocks["2MASS_system"], d_2m, post_2m = block(JHK_SYSTEMS["2MASS"], full=use_2mass)
        if use_2mass:
            d_pref, post_pref = d_2m, post_2m
    out["colour_term_corrected"] = blocks
    out["preferred"] = "2MASS_system" if use_2mass else "natural_system"
    ctx.__dict__.setdefault("_sci_rows", {})[key] = pd.DataFrame({
        "tile": tiles, "group": grp, "F213": m213, "J": J, "H": H, "Ks": Ks,
        "d106": d_pref["F106"], "d146": d_pref["F146"], "d158": d_pref["F158"], "d213": d_pref["F213"],
        "c35_F158": c35["F158"], "c35_F213": c35["F213"], "stellar_F158": stellar["F158"], "stellar_F213": stellar["F213"],
        "teff": post_pref["teff"], "av": post_pref["av"]})
    return out


def audit_science_tmass(ctx: Context, df_all: pd.DataFrame, tm: pd.DataFrame, locus: dict) -> dict:
    """Roman against 2MASS directly in the science field: bright, isolated stars (2MASS beam ~2.5 arcsec), one
    Roman band at a time, colour terms from the (Teff, A_V) fit to the 2MASS J-H and H-Ks colours."""
    grid = reddened_grid(ctx, "G23", 5.5)
    st = SkyCoord(tm["ra"].to_numpy() * u.deg, tm["dec"].to_numpy() * u.deg)
    out = {"selection": "is_clean_star, band SNR > 20, unsaturated, no core hole, nearest Roman neighbour > 3 arcsec; 2MASS match "
                        "< 0.3 arcsec, anchor band Qflg A/B and Cflg 0, J/H/Ks all Qflg A-C for the (Teff, A_V) fit",
           "comparisons": {}}
    for band, anchor in (("F106", "J"), ("F146", "H"), ("F158", "H"), ("F213", "Ks")):
        base = (df_all["is_clean_star"] & (df_all[f"snr_{band}"] > 20) & (~df_all[f"sat_{band}"]) & (~df_all[f"core_hole_{band}"])
                & np.isfinite(df_all[f"mag_{band}"]) & (df_all["nn_arcsec"] > 3.0))
        c = df_all[base].reset_index(drop=True)
        idx, sep, _ = SkyCoord(c["ra"].to_numpy() * u.deg, c["dec"].to_numpy() * u.deg).match_to_catalog_sky(st)
        t = tm.iloc[idx].reset_index(drop=True)
        J, H, K = (t[f"c_{x}"].to_numpy() for x in ("J", "H", "Ks"))
        eJ, eH, eK = (t[f"ce_{x}"].to_numpy() for x in ("J", "H", "Ks"))
        a = t[f"m_{anchor}"].to_numpy()
        use = (sep.arcsec < 0.3) & np.isfinite(a) & np.isfinite(J) & np.isfinite(H) & np.isfinite(K)
        if use.sum() < 8:
            out["comparisons"][band] = {"anchor": f"2MASS_{anchor}", "n": int(use.sum()), "note": "too few stars"}
            continue
        cu = c.loc[use].reset_index(drop=True)
        post = posterior_terms(grid, [("2MASS_J", "2MASS_H", (J - H)[use], np.sqrt(eJ[use] ** 2 + eH[use] ** 2 + 0.03 ** 2)),
                                      ("2MASS_H", "2MASS_Ks", (H - K)[use], np.sqrt(eH[use] ** 2 + eK[use] ** 2 + 0.03 ** 2))],
                               {"t": (band, f"2MASS_{anchor}")})
        mag = cu[f"mag_{band}"].to_numpy(dtype=float)
        d = mag - (a[use] + post["t"])
        stel = stellar_profile(cu, band, locus)
        pris = stellar_profile(cu, band, locus, C35_PRISTINE)
        tiles = cu["tile"].astype(str).to_numpy()
        grp = tile_groups(tiles)
        out["comparisons"][band] = {
            "anchor": f"2MASS_{anchor}", "n": int(use.sum()), "roman_mag_range": [rnd(mag.min(), 2), rnd(mag.max(), 2)],
            "all_clean": stat(d), "stellar_profile": stat(d[stel]), "pristine_profile": stat(d[pris]),
            "frac_stellar_profile": rnd(np.mean(stel), 3),
            "template_sd_median": rnd(np.nanmedian(post["t_sd"]), 3), "colour_term_median": rnd(np.nanmedian(post["t"]), 3),
            "fit_median_teff": rnd(np.median(post["teff"]), 0), "fit_median_av": rnd(np.median(post["av"]), 2),
            "by_tile_group": {gname: {"all_clean": stat(d[grp == gname]), "stellar_profile": stat(d[(grp == gname) & stel]),
                                      "pristine_profile": stat(d[(grp == gname) & pris]),
                                      "frac_stellar_profile": rnd(np.mean(stel[grp == gname]), 3) if (grp == gname).any() else None}
                              for gname in TILE_GROUPS},
            "by_tile": {tile: {"all_clean": stat(d[tiles == tile]), "stellar_profile": stat(d[(tiles == tile) & stel])}
                        for tile in sorted(set(tiles))},
        }
    return out


def audit_nircam(ctx: Context, df_all: pd.DataFrame, locus: dict, hawki_bands: tuple) -> dict:
    """Roman F106/F158/F213 against JWST/NIRCam F115W/F162M/F182M (Luhman 2024, Table 2), with the photometric
    system of the published NIRCam magnitudes checked empirically against HAWK-I H. hawki_bands are the
    passbands that represent the Drass+2016 magnitudes (natural HAWK-I or 2MASS, from the system test)."""
    hj, hh, hk = hawki_bands
    l2 = pd.read_parquet(LIT_DIR / "luhman24_nircam__table_2.parquet")
    num = lambda col: pd.to_numeric(l2[col], errors="coerce").to_numpy() if col in l2.columns else np.full(len(l2), np.nan)
    sc2 = SkyCoord(num("ra_deg") * u.deg, num("dec_deg") * u.deg)
    out = {}
    # system check: F162M (catalogue) - H (HAWK-I, Vega) for stars in both catalogues
    dr = pd.read_parquet(LIT_DIR / "drass16_hawki__table_1.parquet")
    scd = SkyCoord(pd.to_numeric(dr["ra_deg"]).to_numpy() * u.deg, pd.to_numeric(dr["dec_deg"]).to_numpy() * u.deg)
    i_d, s_d, _ = sc2.match_to_catalog_sky(scd)
    okd = s_d.arcsec < 0.20
    grid = reddened_grid(ctx, "G23", 5.5)
    Jd, Hd, Kd = (pd.to_numeric(dr.iloc[i_d[okd]][col], errors="coerce").to_numpy() for col in ("Jmag", "Hmag", "Ksmag"))
    f162 = num("F162Mmag")[okd]
    gg = np.isfinite(Jd) & np.isfinite(Hd) & np.isfinite(Kd) & np.isfinite(f162)
    if gg.sum() >= 5:
        post = posterior_terms(grid, [(hj, hh, (Jd - Hd)[gg], np.full(gg.sum(), 0.06)),
                                      (hh, hk, (Hd - Kd)[gg], np.full(gg.sum(), 0.06))],
                               {"t": ("NIRCam_F162M", hh)})
        resid = (f162 - Hd)[gg] - post["t"]
        out["photometric_system_check"] = {
            "n": int(gg.sum()), "median_F162Mcat_minus_H_HAWKI": rnd(np.median((f162 - Hd)[gg]), 3),
            "synthetic_F162M_Vega_minus_H_Vega_median": rnd(np.median(post["t"]), 3),
            "hawki_magnitudes_represented_by": list(hawki_bands),
            "residual_if_catalogue_is_Vega": {**stat(resid)},
            "residual_if_catalogue_is_AB": rnd(np.median(resid) - ctx.abv["NIRCam_F162M"], 3),
            "conclusion": "Vega" if abs(np.median(resid)) < abs(np.median(resid) - ctx.abv["NIRCam_F162M"]) else "AB",
        }
    # manuscript sample: clean stars with SNR_F158 > 15, 0.10 arcsec
    c158 = df_all[df_all["is_clean_star"] & (df_all["snr_F158"] > 15)].reset_index(drop=True)
    sc158 = SkyCoord(c158["ra"].to_numpy() * u.deg, c158["dec"].to_numpy() * u.deg)
    i2, s2, _ = sc2.match_to_catalog_sky(sc158)
    ok2 = s2.arcsec < 0.10
    r = c158.iloc[i2[ok2]].reset_index(drop=True)
    f115, f140, f162, f182 = (num(col)[ok2] for col in ("F115Wmag", "F140Mmag", "F162Mmag", "F182Mmag"))
    e = lambda col: np.where(np.isfinite(num(col)[ok2]), num(col)[ok2], 0.05)
    m158 = r["mag_F158"].to_numpy(dtype=float)
    gj = np.isfinite(f162) & np.isfinite(m158)
    old = m158[gj] - (f162[gj] + 1.36)
    out["manuscript_reproduction"] = {"n": int(gj.sum()), "median_F158_minus_F162M_plus_1.36": rnd(np.median(old), 3),
                                      "robust_sd": rnd(robust_sd(old), 3)}
    use = gj & np.isfinite(f115) & np.isfinite(f140)
    cols = [("NIRCam_F115W", "NIRCam_F162M", (f115 - f162)[use], np.sqrt(e("e_F115Wmag")[use] ** 2 + e("e_F162Mmag")[use] ** 2 + 0.03 ** 2)),
            ("NIRCam_F140M", "NIRCam_F162M", (f140 - f162)[use], np.sqrt(e("e_F140Mmag")[use] ** 2 + e("e_F162Mmag")[use] ** 2 + 0.03 ** 2))]
    post = posterior_terms(grid, cols, {"F158": ("F158", "NIRCam_F162M"), "F106": ("F106", "NIRCam_F115W"),
                                        "F213": ("F213", "NIRCam_F182M")})
    ru = r.loc[use].reset_index(drop=True)
    m158u, m106u, m213u = (ru[f"mag_{b}"].to_numpy(dtype=float) for b in ("F158", "F106", "F213"))
    d158 = m158u - (f162[use] + post["F158"])
    ok106 = np.isfinite(m106u) & (ru["snr_F106"].to_numpy() > 15)
    ok213 = (np.isfinite(m213u) & np.isfinite(f182[use]) & (ru["snr_F213"].to_numpy() > 15)
             & (~ru["sat_F213"].to_numpy(dtype=bool)) & (~ru["core_hole_F213"].to_numpy(dtype=bool)))
    d = {"F106": np.where(ok106, m106u - (f115[use] + post["F106"]), np.nan), "F158": d158,
         "F213": np.where(ok213, m213u - (f182[use] + post["F213"]), np.nan)}
    stellar = {b: stellar_profile(ru, b, locus) for b in d}
    pristine = {b: stellar_profile(ru, b, locus, C35_PRISTINE) for b in d}
    out["colour_term_corrected"] = {
        "n": int(use.sum()),
        "dZP_F158_vs_F162M": {**stat(d158), "template_sd_median": rnd(np.median(post["F158_sd"]), 3),
                              "colour_term_F158AB_minus_F162MVega_median": rnd(np.median(post["F158"]), 3)},
        "dZP_F106_vs_F115W": {**stat(d["F106"]), "template_sd_median": rnd(np.median(post["F106_sd"][ok106]), 3),
                              "colour_term_F106AB_minus_F115WVega_median": rnd(np.median(post["F106"][ok106]), 3)},
        "dZP_F213_vs_F182M": {**stat(d["F213"]), "template_sd_median": rnd(np.median(post["F213_sd"][ok213]), 3) if ok213.any() else None,
                              "colour_term_F213AB_minus_F182MVega_median": rnd(np.median(post["F213"][ok213]), 3) if ok213.any() else None,
                              "note": "F182M sits on the 1.9 um steam band; this term is the most model-dependent of the three"},
        "stellar_profile": {"n_by_band": {b: int((stellar[b] & np.isfinite(d[b])).sum()) for b in d},
                            **offsets_summary(d, np.ones(len(ru), dtype=bool), stellar)},
        "pristine_profile": {"n_by_band": {b: int((pristine[b] & np.isfinite(d[b])).sum()) for b in d},
                             **offsets_summary(d, np.ones(len(ru), dtype=bool), pristine)},
        **strata_summary(d, ru["tile"].astype(str).to_numpy(), stellar, pristine),
        "fit_median_teff": rnd(np.median(post["teff"]), 0), "fit_median_av": rnd(np.median(post["av"]), 2),
        "by_F158_bin": bin_stats(m158u, d158, [15.0, 17.0, 18.0, 19.0, 20.0, 21.0, 23.0]),
        "vega_to_ab_adopted": {"F115W": rnd(ctx.abv["NIRCam_F115W"], 3), "F162M": rnd(ctx.abv["NIRCam_F162M"], 3),
                               "F182M": rnd(ctx.abv["NIRCam_F182M"], 3)},
    }
    return out


def concentration_trends(df: pd.DataFrame, label: str, locus: dict) -> dict:
    """flux(r=3 px)/flux(r=5 px) of is_clean_star sources against magnitude: the stellar-mode median, the
    fraction below the stellar window (resolved, blended, doubled or core-damaged) and, for reference, the
    concentration locus that the catalogue itself stores and uses for its point-source cut."""
    out = {"sample": label, "selection": "is_clean_star, unsaturated, no core hole, SNR > 20, nearest neighbour > 1.5 arcsec",
           "stellar_window_c35_minus_locus": list(C35_WINDOW)}
    gaia = df["gaia_matched"].fillna(False).to_numpy(dtype=bool) if "gaia_matched" in df.columns else None
    for b in ROMAN:
        if f"c35_{b}" not in df.columns:
            continue
        m = (df["is_clean_star"] & (~df[f"sat_{b}"]) & (~df[f"core_hole_{b}"]) & (df[f"snr_{b}"] > 20)
             & np.isfinite(df[f"c35_{b}"]) & (df["nn_arcsec"] > 1.5)).to_numpy()
        mag, c35 = df.loc[m, f"mag_{b}"].to_numpy(dtype=float), df.loc[m, f"c35_{b}"].to_numpy(dtype=float)
        ref = locus.get(b, np.nan)
        if ref is None or not np.isfinite(ref):
            ref = float(np.nanmedian(c35)) if len(c35) else np.nan
        low = c35 < ref + C35_WINDOW[0]
        star = ~low & (c35 <= ref + C35_WINDOW[1])
        rows = []
        for lo, hi in zip([15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0], [16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 24.0]):
            k = (mag >= lo) & (mag < hi)
            if k.sum() < 8:
                continue
            med, se = boot_median(c35[k & star]) if (k & star).sum() >= 5 else (np.nan, np.nan)
            rows.append({"mag_lo": lo, "mag_hi": hi, "n": int(k.sum()), "frac_below_stellar_window": rnd(np.mean(low[k]), 3),
                         "c35_median_all": rnd(np.median(c35[k]), 4), "c35_median_stellar_mode": rnd(med, 4), "c35_se": rnd(se, 4),
                         "m3_minus_m5_vs_locus_stellar_mode": rnd(-2.5 * np.log10(med / ref), 3) if np.isfinite(med) else None})
        rec = {"n": int(m.sum()), "c35_stellar_locus_used": rnd(ref, 4),
               "frac_below_stellar_window": rnd(np.mean(low), 3) if len(low) else None, "by_magnitude": rows}
        if f"c35_locus_{b}" in df.columns:
            stored = float(df[f"c35_locus_{b}"].iloc[0])
            rec["c35_locus_stored_in_catalogue"] = rnd(stored, 4)
            rec["catalogue_point_source_floor_c35"] = rnd(stored - 0.14, 4)
        if gaia is not None and len(low):
            gm = gaia[m]
            rec["gaia_matched_fraction"] = {"stellar_window": rnd(np.mean(gm[star]), 3) if star.any() else None,
                                            "below_window": rnd(np.mean(gm[low]), 3) if low.any() else None}
        out[b] = rec
    return out


def epsf_encircled_energy() -> dict:
    """EE(r = 3 px) relative to the flux inside the largest full circle of the main thread's empirical PSFs
    (reanalysis/epsf), and their r3/r5 ratio: a check of the aperture scale that does not use L4 psf_flux.
    Empty if the PSFs are absent."""
    out = {}
    for b in ROMAN:
        path = EPSF_DIR / f"epsf_{b}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            p, osamp = np.asarray(z["data"], dtype=float), int(z["oversampling"])
            n_stars = int(z["n_stars"]) if "n_stars" in z.files else None
        ny, nx = p.shape
        yy, xx = np.mgrid[:ny, :nx]
        cy0, cx0 = np.unravel_index(np.argmax(p), p.shape)
        w = p * (np.hypot(yy - cy0, xx - cx0) < 3 * osamp)
        cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
        sub = 5
        ps = np.repeat(np.repeat(p, sub, 0), sub, 1) / sub ** 2
        ys, xs = (np.mgrid[:ny * sub, :nx * sub] + 0.5) / sub - 0.5
        rs = np.hypot(ys - cy, xs - cx) / osamp
        r_out = float(np.floor(min(cy, cx, ny - 1 - cy, nx - 1 - cx) / osamp))
        f = {r_: float(ps[rs <= r_].sum()) for r_ in (3.0, 5.0, 10.0, r_out - 2.0, r_out)}
        out[b] = {"n_stars": n_stars, "outer_radius_px": r_out, "ee3_over_flux_within_outer_radius": rnd(f[3.0] / f[r_out]),
                  "ee5_over_flux_within_outer_radius": rnd(f[5.0] / f[r_out]), "c35": rnd(f[3.0] / f[5.0]),
                  "curve_of_growth_last_2px_fraction": rnd(1.0 - f[r_out - 2.0] / f[r_out], 4)}
    return out


# ---- control-field test -------------------------------------------------------------------
SURVEY_BANDS = {     # survey -> band -> (magnitude column, error column, passband key)
    "tmass": {"J": ("Jmag", "e_Jmag", "2MASS_J"), "H": ("Hmag", "e_Hmag", "2MASS_H"), "Ks": ("Kmag", "e_Kmag", "2MASS_Ks")},
    "vision": {"J": ("Jmag", "e_Jmag", "2MASS_J"), "H": ("Hmag", "e_Hmag", "2MASS_H"), "Ks": ("Ksmag", "e_Ksmag", "2MASS_Ks")},
    "ukidss_gcs": {"Z": ("Zmag", "e_Zmag", "UKIDSS_Z"), "Y": ("Ymag", "e_Ymag", "UKIDSS_Y"), "J": ("Jmag", "e_Jmag", "UKIDSS_J"),
                   "H": ("Hmag", "e_Hmag", "UKIDSS_H"), "K": ("Kmag1", "e_Kmag1", "UKIDSS_K")},
    "vhs": {"J": ("Jap3", "e_Jap3", "VISTA_J"), "Ks": ("Ksap3", "e_Ksap3", "VISTA_Ks")},
    "ps1": {"g": ("gmag", "e_gmag", "PS1_g"), "r": ("rmag", "e_rmag", "PS1_r"), "i": ("imag", "e_imag", "PS1_i"),
            "z": ("zmag", "e_zmag", "PS1_z"), "y": ("ymag", "e_ymag", "PS1_y")},
    "gaia": {"G": ("Gmag", "e_Gmag", "Gaia_G"), "BP": ("BPmag", "e_BPmag", "Gaia_BP"), "RP": ("RPmag", "e_RPmag", "Gaia_RP")},
}
SURVEY_LABEL = {"tmass": "2MASS PSC", "vision": "VISION VISTA (Meingast+2016)", "ukidss_gcs": "UKIDSS DR9 GCS",
                "vhs": "VISTA VHS DR5", "ps1": "Pan-STARRS1 DR1", "gaia": "Gaia DR3"}
# VISION magnitudes behave as 2MASS-system magnitudes (no colour slope against 2MASS in the nebula, no offset in
# the control tiles; both tests are written to the audit), so the VISION anchors use the 2MASS passbands above.
# The VISTA natural-system alternative is reported with every VISION comparison.
SURVEY_NATURAL = {"vision": {"J": "VISTA_J", "H": "VISTA_H", "Ks": "VISTA_Ks"}}
# (survey, Roman band, anchor band, colour index, locus library, primary anchor for the band summary?)
CONTROL_RECIPES = [
    ("ps1", "F062", "r", ("r", "i"), "optical", True), ("ps1", "F062", "i", ("r", "i"), "optical", False),
    ("gaia", "F062", "G", ("BP", "RP"), "optical", True),
    ("ukidss_gcs", "F106", "Y", ("Y", "J"), "nir", True), ("ps1", "F106", "y", ("i", "z"), "nir", True),
    ("ps1", "F106", "z", ("i", "z"), "nir", False), ("vision", "F106", "J", ("J", "Ks"), "nir", False),
    ("ukidss_gcs", "F106", "J", ("J", "K"), "nir", False), ("vhs", "F106", "J", ("J", "Ks"), "nir", False),
    ("tmass", "F106", "J", ("J", "Ks"), "nir", False),
    ("vision", "F146", "J", ("J", "H"), "nir", True), ("ukidss_gcs", "F146", "J", ("J", "H"), "nir", True),
    ("vision", "F146", "H", ("J", "H"), "nir", False), ("tmass", "F146", "J", ("J", "H"), "nir", False),
    ("vision", "F158", "H", ("J", "H"), "nir", True), ("ukidss_gcs", "F158", "H", ("J", "H"), "nir", True),
    ("tmass", "F158", "H", ("J", "H"), "nir", True),
    ("vision", "F213", "Ks", ("J", "Ks"), "nir", True), ("ukidss_gcs", "F213", "K", ("J", "K"), "nir", True),
    ("vhs", "F213", "Ks", ("J", "Ks"), "nir", True), ("tmass", "F213", "Ks", ("J", "Ks"), "nir", True),
]
CONTROL_BINS = [14.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.5]


def read_vizier_tsv(path: Path) -> pd.DataFrame:
    """First table of a VizieR ASU-TSV response (header line, units line, dashes line, rows)."""
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if (line and not line.startswith("#") and i + 2 < len(lines) and lines[i + 2].strip()
                and set(lines[i + 2].replace("\t", "").replace(" ", "")) <= {"-"}):
            j = i + 3
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("#"):
                j += 1
            seen, cols = {}, []
            for c_ in (x.strip() for x in line.split("\t")):
                seen[c_] = seen.get(c_, -1) + 1
                cols.append(c_ if seen[c_] == 0 else f"{c_}_{seen[c_]}")
            return pd.read_csv(io.StringIO("\n".join(lines[i + 3:j])), sep="\t", names=cols, dtype=str, on_bad_lines="skip")
    return pd.DataFrame()


def load_control_external(key: str) -> pd.DataFrame:
    """One external catalogue over all control tiles: ra, dec (at the Roman epoch for Gaia) and
    quality-filtered m_<band>, e_<band> columns (NaN where the measurement should not be used)."""
    frames = [read_vizier_tsv(p_) for p_ in sorted((PB_DIR / "control_external").glob(f"{key}__*.tsv"))]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["_RAJ2000", "_DEJ2000"]).reset_index(drop=True)
    num = lambda col: pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    txt = lambda col: d[col].fillna("").astype(str).str.strip()
    out = pd.DataFrame({"ra": num("_RAJ2000"), "dec": num("_DEJ2000")})
    if key == "gaia":       # epoch-2016 positions moved to the Roman epoch with the DR3 proper motions
        dt = ORION_EPOCH_YR - GAIA_DR3_EPOCH_YR
        ra0, de0 = num("RA_ICRS"), num("DE_ICRS")
        pmra, pmde = np.nan_to_num(num("pmRA")), np.nan_to_num(num("pmDE"))
        out["ra"] = ra0 + pmra * dt / 3.6e6 / np.cos(np.radians(de0))
        out["dec"] = de0 + pmde * dt / 3.6e6
    for band, (mcol, ecol, _) in SURVEY_BANDS[key].items():
        m_, e_ = num(mcol), num(ecol)
        good = np.isfinite(m_) & (m_ > 5.0) & (m_ < 26.0) & np.isfinite(e_) & (e_ > 0)
        if key == "tmass":
            good &= txt("Qflg").str["JHKs".replace("Ks", "K").index(band[0])].isin(list("ABC")).to_numpy()
        elif key == "vision":
            good &= (txt(f"{band}origin") == "VISION").to_numpy()
        elif key == "ukidss_gcs":
            good &= txt("cl").isin(["-1", "-2"]).to_numpy()
        elif key == "vhs":
            good &= txt("Mclass").isin(["-1", "-2"]).to_numpy()
        elif key == "ps1":
            good &= (num("Nd") >= 3)
        out[f"m_{band}"] = np.where(good, m_, np.nan)
        out[f"e_{band}"] = np.where(good, e_, np.nan)
    return out[np.isfinite(out["ra"]) & np.isfinite(out["dec"])].reset_index(drop=True)


class Locus:
    """Colour term as a function of a colour index along a library sequence (binned medians)."""

    def __init__(self, colour, term, bin_width: float):
        colour, term = np.asarray(colour, dtype=float), np.asarray(term, dtype=float)
        ok = np.isfinite(colour) & np.isfinite(term)
        colour, term = colour[ok], term[ok]
        self.n = int(ok.sum())
        self.x, self.y = np.array([]), np.array([])
        if self.n >= 3:
            edges = np.arange(colour.min(), colour.max() + bin_width, bin_width)
            which = np.digitize(colour, edges)
            xs, ys = [], []
            for b in np.unique(which):
                k = which == b
                xs.append(np.median(colour[k])); ys.append(np.median(term[k]))
            order = np.argsort(xs)
            self.x, self.y = np.array(xs)[order], np.array(ys)[order]

    def __call__(self, c):
        c = np.asarray(c, dtype=float)
        if len(self.x) < 2:
            return np.full(c.shape, np.nan)
        return np.where((c >= self.x[0] - 0.05) & (c <= self.x[-1] + 0.05), np.interp(c, self.x, self.y), np.nan)


def control_libraries(ctx: Context) -> dict:
    """Catalogue-system magnitudes of the stellar-locus libraries used for the control-field terms."""
    teffs = [t for t in ctx.bt.teffs if t >= 2600]
    bt = np.array([ctx.bt.spectrum(t, 4.5 if t > 4500 else 5.0) for t in teffs])
    pk = ctx.pickles
    pk_dw = np.array(pk.loc[(pk["lum"] == "V") & (pk["metal"] == ""), "flam"].tolist())
    sx = ctx.spex
    sx_m = np.array(sx.loc[(sx["sample"] == "field") & sx["spt_code"].between(60.0, 69.5), "flam"].tolist())
    return {
        "BT-Settl dwarfs": (ctx.cat(bt), 0.03),
        "BT-Settl dwarfs, A_V = 1 (G23 R_V 3.1)": (ctx.cat(redden(bt, ext_curve("G23", 3.1), 1.0)), 0.03),
        "Pickles 1998 dwarfs": (ctx.cat(pk_dw), 0.10),
        "SpeX field M dwarfs": (ctx.cat(sx_m), 0.05),
    }


def clip_mask(x, nsig: float = 4.0, iters: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    keep = np.isfinite(x)
    for _ in range(iters):
        if keep.sum() < 8:
            break
        med, sd = np.median(x[keep]), max(robust_sd(x[keep]), 0.02)
        keep = np.isfinite(x) & (np.abs(x - med) <= nsig * sd)
    return keep


def control_ee(ctrl: pd.DataFrame) -> dict:
    """Aperture-correction scales: the science-field global scale carried by the control catalogue, the control
    tiles' own calibration against L4 psf_flux (median over tiles) and, where available, the encircled energy of
    the empirical PSF (independent of psf_flux)."""
    reports = json.loads(CONTROL_REPORTS.read_text())
    epsf = epsf_encircled_energy()
    out = {}
    for b in ROMAN:
        ratio = (ctrl[f"flux_{b}"] / ctrl[f"flux3_raw_{b}"]).replace([np.inf, -np.inf], np.nan)
        scale_sci = float(np.nanmedian(ratio[ctrl[f"flux3_raw_{b}"] > 0]))
        scale_ctl = float(np.median([r["calib"][b]["scale"] for r in reports if r["calib"][b].get("n_calib", 0) > 0]))
        ee_ctl = float(np.median([r["calib"][b]["ee_emp"] for r in reports if r["calib"][b].get("n_calib", 0) > 0]))
        ee_tiles = [r["calib"][b]["ee_emp"] for r in reports if r["calib"][b].get("n_calib", 0) > 0]
        out[b] = {"ee_control_psf_calibration": rnd(ee_ctl), "ee_control_tile_min_max": [rnd(min(ee_tiles)), rnd(max(ee_tiles))],
                  "ee_science_global": rnd(ee_ctl * scale_ctl / scale_sci),
                  "native_too_faint_by_mag": rnd(2.5 * np.log10(scale_ctl / scale_sci))}
        if b in epsf:
            ee_e = epsf[b]["ee3_over_flux_within_outer_radius"]
            out[b]["empirical_psf"] = {**epsf[b], "mag_shift_if_empirical_psf_ee_replaced_control_ee": rnd(2.5 * np.log10(ee_e / ee_ctl), 3)}
    return out


def audit_control(ctx: Context, ctrl: pd.DataFrame, locus: dict) -> dict:
    """Roman minus external photometry in the off-cloud control tiles, one (survey, anchor band) recipe at a time,
    with stellar-locus colour terms. Fiducial sample: clean, isolated, stellar-profile stars."""
    ee = control_ee(ctrl)
    dm = {b: ee[b]["native_too_faint_by_mag"] for b in ROMAN}
    libs = control_libraries(ctx)
    sc = SkyCoord(ctrl["ra"].to_numpy() * u.deg, ctrl["dec"].to_numpy() * u.deg)
    tiles = ctrl["tile"].astype(str).to_numpy()
    out = {
        "catalogue": str(CONTROL_CATALOG.relative_to(ARCHIVE_BASE)), "n_sources": int(len(ctrl)), "n_clean_stars": int(ctrl["is_clean_star"].sum()),
        "tiles": sorted(set(tiles)),
        "aperture_scale": {"note": "native = science-field global aperture scales; rescaled = flux x EE_science/EE_control, "
                                   "i.e. the control tiles' own calibration against L4 psf_flux", **ee},
        "selection": "is_clean_star, band SNR > 20, unsaturated, no core hole, nearest catalogue neighbour > 2 arcsec, stellar "
                     "profile in the band (c35 within the stellar window, aperture re-centred); external anchor error < 0.10 mag, "
                     "colour error < 0.15 mag; match radius 0.6 arcsec (0.2 arcsec for Gaia at the Roman epoch); iterative "
                     "4-sigma clip. offset_native_all_clean_stars drops only the stellar-profile requirement.",
        "c35_stellar_locus": {b: rnd(locus.get(b, np.nan)) for b in ROMAN},
        "external": {}, "comparisons": [],
    }
    ext, matched = {}, {}
    for key in CONTROL_EXTERNAL:
        e = load_control_external(key)
        if e.empty:
            out["external"][key] = {"label": SURVEY_LABEL[key], "n_rows": 0}
            continue
        idx, sep, _ = sc.match_to_catalog_sky(SkyCoord(e["ra"].to_numpy() * u.deg, e["dec"].to_numpy() * u.deg))
        rad = 0.2 if key == "gaia" else 0.6
        ok = sep.arcsec < rad
        ext[key], matched[key] = e, (idx, ok)
        out["external"][key] = {"label": SURVEY_LABEL[key], "vizier": CONTROL_EXTERNAL[key], "n_rows": int(len(e)),
                                "n_matched_any_roman_source": int(ok.sum()),
                                "median_match_sep_arcsec": rnd(np.median(sep.arcsec[ok]), 3) if ok.any() else None,
                                "n_usable_by_band": {b: int(np.isfinite(e[f"m_{b}"]).sum()) for b in SURVEY_BANDS[key]}}

    for key, band, anchor, colour, libkind, primary in CONTROL_RECIPES:
        if key not in ext:
            continue
        e = ext[key]
        idx, ok = matched[key]
        pbk = {b: SURVEY_BANDS[key][b][2] for b in SURVEY_BANDS[key]}
        base = (ok & ctrl["is_clean_star"].to_numpy() & (ctrl[f"snr_{band}"].to_numpy() > 20) & (~ctrl[f"sat_{band}"].to_numpy())
                & (~ctrl[f"core_hole_{band}"].to_numpy()) & (ctrl["nn_arcsec"].to_numpy() > 2.0) & np.isfinite(ctrl[f"mag_{band}"].to_numpy()))
        stel = stellar_profile(ctrl, band, locus)
        pris = stellar_profile(ctrl, band, locus, C35_PRISTINE)
        rows = e.iloc[idx]
        m_anchor, e_anchor = rows[f"m_{anchor}"].to_numpy(), rows[f"e_{anchor}"].to_numpy()
        ca, cb = colour
        col = rows[f"m_{ca}"].to_numpy() - rows[f"m_{cb}"].to_numpy()
        ecol = np.hypot(rows[f"e_{ca}"].to_numpy(), rows[f"e_{cb}"].to_numpy())
        use_all = base & np.isfinite(m_anchor) & (e_anchor < 0.10) & np.isfinite(col) & (ecol < 0.15)
        use = use_all & stel
        if use.sum() < 8:
            out["comparisons"].append({"survey": key, "band": band, "anchor_band": anchor, "anchor": pbk[anchor], "n": int(use.sum()),
                                       "note": "too few stars"})
            continue
        fid = "Pickles 1998 dwarfs" if libkind == "optical" else "BT-Settl dwarfs"
        alts = (["BT-Settl dwarfs"] if libkind == "optical" else ["SpeX field M dwarfs"]) + ["BT-Settl dwarfs, A_V = 1 (G23 R_V 3.1)"]
        mag = ctrl[f"mag_{band}"].to_numpy()

        def offsets(libname, pb=pbk):
            tab, bw = libs[libname]
            loc = Locus(tab[pb[ca]] - tab[pb[cb]], tab[band] - tab[pb[anchor]], bw)
            return mag - (m_anchor + loc(col)), loc

        d, loc = offsets(fid)
        sel = use & np.isfinite(d)
        keep = sel.copy()
        keep[sel] = clip_mask(d[sel])
        med, se = boot_median(d[keep])
        sel_all = use_all & np.isfinite(d)
        keep_all = sel_all.copy()
        keep_all[sel_all] = clip_mask(d[sel_all])
        med_all, se_all = boot_median(d[keep_all])
        rec = {
            "survey": key, "survey_label": SURVEY_LABEL[key], "band": band, "anchor_band": anchor, "anchor": pbk[anchor],
            "anchor_system": FILTER_SYSTEM[pbk[anchor]], "colour_index": f"{pbk[ca]}-{pbk[cb]}", "locus_library": fid,
            "primary": primary, "n_candidates_all_clean": int(use_all.sum()), "frac_stellar_profile": rnd(np.mean(stel[use_all]), 3),
            "n_in_locus_range": int(sel.sum()), "n": int(keep.sum()),
            "offset_native": rnd(med, 3), "se_boot": rnd(se, 3), "robust_sd": rnd(robust_sd(d[keep]), 3),
            "offset_rescaled_to_control_ee": rnd(med - dm[band], 3),
            "offset_native_all_clean_stars": {"n": int(keep_all.sum()), "median": rnd(med_all, 3), "se_boot": rnd(se_all, 3)},
            "offset_native_pristine_profile": {"n": int((keep & pris).sum()), "median": rnd(boot_median(d[keep & pris])[0], 3),
                                               "se_boot": rnd(boot_median(d[keep & pris])[1], 3)},
            "roman_mag_range": [rnd(np.min(mag[keep]), 2), rnd(np.max(mag[keep]), 2)],
            "colour_index_median": rnd(np.median(col[keep]), 3), "colour_term_median": rnd(np.median(loc(col[keep])), 3),
            "by_magnitude": bin_stats(mag[keep], d[keep], CONTROL_BINS),
        }
        if keep.sum() >= 20:
            x = mag[keep] - np.median(mag[keep])
            slope = float(np.polyfit(x, d[keep], 1)[0])
            rng = np.random.default_rng(11)
            bs = []
            for _ in range(300):
                j = rng.integers(0, keep.sum(), keep.sum())
                bs.append(np.polyfit(x[j], d[keep][j], 1)[0])
            rec["slope_mag_per_mag"] = rnd(slope, 4)
            rec["slope_se"] = rnd(np.std(bs), 4)
        for fld in ("east", "west"):
            k = keep & (ctrl["field"].to_numpy() == fld)
            if k.sum() >= 8:
                mf, sf = boot_median(d[k])
                rec[f"offset_native_{fld}"] = {"n": int(k.sum()), "median": rnd(mf, 3), "se_boot": rnd(sf, 3)}
        by_tile = {}
        for t in sorted(set(tiles)):
            k = keep & (tiles == t)
            if k.sum() >= 5:
                mt, st_ = boot_median(d[k])
                by_tile[t] = {"n": int(k.sum()), "median": rnd(mt, 3), "se_boot": rnd(st_, 3)}
        rec["by_tile"] = by_tile
        alt = {}
        for name in alts:
            da, _ = offsets(name)
            k = keep & np.isfinite(da)
            if k.sum() >= 8:
                alt[name] = {"n": int(k.sum()), "offset_native": rnd(np.median(da[k]), 3),
                             "fiducial_on_same_stars": rnd(np.median(d[k]), 3)}
        rec["alternative_locus"] = alt
        if key in SURVEY_NATURAL:
            pbn = {**pbk, **SURVEY_NATURAL[key]}
            dn, _ = offsets(fid, pbn)
            k = keep & np.isfinite(dn)
            if k.sum() >= 8:
                rec["offset_native_if_natural_system"] = {"passbands": pbn[anchor], "n": int(k.sum()), "median": rnd(np.median(dn[k]), 3),
                                                          "fiducial_on_same_stars": rnd(np.median(d[k]), 3)}
        if pbk[anchor] in TWOMASS_ANCHOR or pbk[anchor].startswith("2MASS"):
            a2 = TWOMASS_ANCHOR.get(pbk[anchor], pbk[anchor])
            rec["offset_native_if_calspec_vega_zero_points"] = rnd(med - (ctx.abv_calspec[a2] - ABV_CATALOGUE[a2]), 3)
        out["comparisons"].append(rec)

    # per-band synthesis of the primary anchors
    summ = {}
    for band in ROMAN:
        recs = [r for r in out["comparisons"] if r.get("band") == band and r.get("primary") and r.get("n", 0) >= 15 and r.get("se_boot")]
        if not recs:
            continue
        v = np.array([r["offset_native"] for r in recs])
        w = 1.0 / np.maximum(np.array([r["se_boot"] for r in recs]), 0.005) ** 2
        mean = float(np.sum(w * v) / np.sum(w))
        va = np.array([r["offset_native_all_clean_stars"]["median"] for r in recs])
        vp = np.array([r["offset_native_pristine_profile"]["median"] for r in recs], dtype=float)
        tile_mean = {}
        for t in sorted(set(tiles)):
            tv = [(r["by_tile"][t]["median"], max(r["by_tile"][t]["se_boot"] or 0.03, 0.01)) for r in recs if t in r["by_tile"]]
            if tv:
                tw = np.array([1.0 / s_ ** 2 for _, s_ in tv])
                tile_mean[t] = rnd(float(np.sum(tw * np.array([x for x, _ in tv])) / np.sum(tw)), 3)
        tvals = np.array(list(tile_mean.values()), dtype=float)
        summ[band] = {
            "anchors": [f"{r['survey']}:{r['anchor_band']}" for r in recs],
            "offsets_native": [rnd(x, 3) for x in v], "n_by_anchor": [r["n"] for r in recs],
            "weighted_mean_native": rnd(mean, 3), "statistical_se": rnd(1.0 / np.sqrt(np.sum(w)), 3),
            "spread_between_anchors_sd": rnd(np.std(v), 3) if len(v) > 1 else None,
            "min_max_native": [rnd(v.min(), 3), rnd(v.max(), 3)],
            "weighted_mean_native_all_clean_stars": rnd(float(np.sum(w * va) / np.sum(w)), 3),
            "weighted_mean_native_pristine_profile": rnd(float(np.nansum(w * vp) / np.sum(w[np.isfinite(vp)])), 3) if np.isfinite(vp).any() else None,
            "aperture_scale_shift": dm[band], "weighted_mean_rescaled_to_control_ee": rnd(mean - dm[band], 3),
            "by_tile_weighted_mean_native": tile_mean,
            "tile_spread_sd": rnd(np.std(tvals), 3) if len(tvals) > 1 else None,
            "tile_min_max_native": [rnd(tvals.min(), 3), rnd(tvals.max(), 3)] if len(tvals) else None,
        }
    out["summary_by_band"] = summ

    # cross-checks of the external systems against 2MASS in the same fields (tests the synthetic terms)
    xc = {}
    if "tmass" in ext:
        t2 = ext["tmass"]
        sc2 = SkyCoord(t2["ra"].to_numpy() * u.deg, t2["dec"].to_numpy() * u.deg)
        tab = libs["BT-Settl dwarfs"][0]
        for key, pairs in (("vision", (("J", "J"), ("H", "H"), ("Ks", "Ks"))), ("ukidss_gcs", (("J", "J"), ("H", "H"), ("K", "Ks"))),
                           ("vhs", (("J", "J"), ("Ks", "Ks")))):
            if key not in ext:
                continue
            e = ext[key]
            i2, s2, _ = SkyCoord(e["ra"].to_numpy() * u.deg, e["dec"].to_numpy() * u.deg).match_to_catalog_sky(sc2)
            okm = s2.arcsec < 0.6
            jk = (t2["m_J"] - t2["m_Ks"]).to_numpy()[i2]
            rec = {}
            for be, b2 in pairs:
                dd = e[f"m_{be}"].to_numpy() - t2[f"m_{b2}"].to_numpy()[i2]
                k = okm & np.isfinite(dd) & np.isfinite(jk) & (e[f"e_{be}"].to_numpy() < 0.05) & (t2[f"e_{b2}"].to_numpy()[i2] < 0.08) \
                    & (e[f"m_{be}"].to_numpy() > 12.5)
                if k.sum() < 8:
                    continue
                k[k] = clip_mask(dd[k])
                pbe = SURVEY_NATURAL.get(key, {}).get(be) or SURVEY_BANDS[key][be][2]
                loc = Locus(tab["2MASS_J"] - tab["2MASS_Ks"], tab[pbe] - tab[f"2MASS_{b2}"], 0.03)
                pred = loc(jk[k])
                med, se = boot_median(dd[k])
                rec[be] = {"n": int(k.sum()), "observed_median_survey_minus_2MASS": rnd(med, 3), "se_boot": rnd(se, 3),
                           "synthetic_natural_system_prediction": rnd(np.nanmedian(pred), 3), "natural_passband": pbe,
                           "median_J_minus_Ks_2MASS": rnd(np.median(jk[k]), 3)}
            xc[key] = rec
    out["external_system_checks_vs_2MASS"] = xc
    out["concentration_trends"] = concentration_trends(ctrl, "control field", locus)
    return out


def stage_d(ctx: Context) -> dict:
    tab = colour_term_table(ctx)
    tab.to_csv(TABLE_DIR / "phase10_colour_terms.csv", index=False, float_format="%.4f")
    print("  [d] colour terms ->", TABLE_DIR / "phase10_colour_terms.csv", f"({len(tab)} rows x {tab.shape[1]} columns)")

    df_all = pd.read_parquet(DERIVED_DIR / "orion_m42_master_5band.parquet")
    ctrl = pd.read_parquet(CONTROL_CATALOG) if CONTROL_CATALOG.exists() else None
    locus_sci = {b: stellar_c35_locus(df_all, b) for b in ROMAN}
    locus_ctl = {b: stellar_c35_locus(ctrl, b) for b in ROMAN} if ctrl is not None else {}
    locus = {b: (locus_ctl[b] if np.isfinite(locus_ctl.get(b, np.nan)) else locus_sci[b]) for b in ROMAN}
    c = science_audit_sample(df_all)
    tm = load_science_tmass()
    sci = {
        "sample": "is_clean_star, no core hole or saturation and SNR > 20 in F106/F158/F213, F213 = 16-20.5 AB, 0.20 arcsec "
                  "match (the script-06 sample); r = 3 px aperture magnitudes on the catalogue's native scale",
        "method": "Each star's J-H and H-Ks are fitted on a (Teff, A_V) grid of BT-Settl PMS photospheres (log g 3.5/4.0, "
                  "G23 R_V = 5.5, A_V 0-40); the synthetic Roman(AB) - catalogue(Vega) terms are marginalised over that grid "
                  "and added to J (F106), H (F146, F158) and Ks (F213). The passbands that represent each catalogue "
                  "(instrument natural system or 2MASS) follow the photometric-system test against 2MASS.",
        "tile_groups": {k: list(v) for k, v in TILE_GROUPS.items()},
        "stellar_profile_definition": f"c35 = flux(r=3 px)/flux(r=5 px) within [{C35_WINDOW[0]:+.2f}, {C35_WINDOW[1]:+.2f}] of the "
                                      "stellar locus of the band, and aperture re-centred; pristine_profile narrows the window to "
                                      f"[{C35_PRISTINE[0]:+.2f}, {C35_PRISTINE[1]:+.2f}]",
        "c35_stellar_locus": {"control_field": {b: rnd(v) for b, v in locus_ctl.items()},
                              "science_field": {b: rnd(v) for b, v in locus_sci.items()},
                              "used": {b: rnd(v) for b, v in locus.items()},
                              "note": "the control-field (nebula-free, uncrowded) locus is used for both fields when available"},
    }
    sci["vlt_hawki_drass16"] = audit_jhk_survey(ctx, c, pd.read_parquet(LIT_DIR / "drass16_hawki__table_1.parquet"),
                                                "HAWKI", (0.91, 1.37, 1.84), "vlt_hawki_drass16", locus, tm)
    sci["vision_vista16"] = audit_jhk_survey(ctx, c, pd.read_parquet(LIT_DIR / "vision16_vista__table_1.parquet"),
                                             "VISTA", (0.916, 1.366, 1.827), "vision_vista16", locus, tm,
                                             {"J": "Jorigin", "H": "Horigin", "Ks": "Ksorigin"})
    h, v = sci["vlt_hawki_drass16"], sci["vision_vista16"]
    hp, vp = h["colour_term_corrected"][h["preferred"]], v["colour_term_corrected"][v["preferred"]]
    sci["tmass_direct"] = (audit_science_tmass(ctx, df_all, tm, locus) if tm is not None
                           else {"skipped": "no 2MASS catalogue of the science field", "comparisons": {}})
    hawki_bands = JHK_SYSTEMS["2MASS"] if h["preferred"] == "2MASS_system" else JHK_SYSTEMS["HAWKI"]
    sci["jwst_nircam_luhman24_t2"] = audit_nircam(ctx, df_all, locus, hawki_bands)
    sci["concentration_trends"] = concentration_trends(df_all, "science field", locus)

    pair = lambda x: [x["median"], x["se_boot"]]
    other = lambda a: a["colour_term_corrected"]["natural_system" if a["preferred"] == "2MASS_system" else "2MASS_system"]

    def col_check(a, blk):
        east = blk["by_tile_group"]["science_east_x39"]
        west = blk["by_tile_group"]["science_other_four"]
        return {"catalogue_treated_as": a["preferred"], "dCol_158_213": pair(blk["dCol_158_213"]),
                "faint_dCol_158_213": pair(blk["faint_18.5_20.5"]["all_clean"]["dCol_158_213"]),
                "difference_of_band_medians": blk["dCol_158_213"]["difference_of_band_medians"],
                "stellar_profile_dCol_158_213": pair(blk["stellar_profile"]["dCol_158_213"]),
                "pristine_profile_dCol_158_213": pair(blk["pristine_profile"]["dCol_158_213"]),
                "faint_stellar_profile_dCol_158_213": pair(blk["faint_18.5_20.5"]["stellar_profile"]["dCol_158_213"]),
                "east_tiles_stellar_profile_dCol_158_213": pair(east["stellar_profile"]["dCol_158_213"]),
                "other_four_tiles_stellar_profile_dCol_158_213": pair(west["stellar_profile"]["dCol_158_213"]),
                "other_system_dCol_158_213": pair(other(a)["dCol_158_213"])}

    sci["reviewer_summary_check"] = {
        "manuscript_values": {"hawki_dCol_158_213": 0.108, "hawki_faint_dCol_158_213": 0.061, "vision_dCol_158_213": 0.228,
                              "hawki_difference_of_band_medians": 0.227},
        "log_lambda_reproduced": {"hawki_dCol_158_213": h["log_lambda_reproduction"]["dCol_158_213"],
                                  "hawki_faint_dCol_158_213": h["log_lambda_reproduction"]["faint_dCol_158_213"],
                                  "vision_dCol_158_213": v["log_lambda_reproduction"]["dCol_158_213"],
                                  "hawki_difference_of_band_medians": rnd(h["log_lambda_reproduction"]["dZP_F158"] - h["log_lambda_reproduction"]["dZP_F213"], 3)},
        "colour_term_corrected": {"hawki": col_check(h, hp), "vision": col_check(v, vp)},
    }

    ctl = audit_control(ctx, ctrl, locus) if ctrl is not None else {"skipped": "control catalogue not found"}
    out = {
        "conventions": {
            "offset_sign": "Roman catalogue magnitude minus colour-term-predicted Roman AB magnitude (positive = Roman fainter)",
            "vega_zero_points": "2MASS: Cohen+2003 zero-magnitude flux densities; HAWK-I, VISTA, UKIDSS: CALSPEC Vega colours "
                                "relative to the anchoring 2MASS band; Gaia: Riello+2021; NIRCam: CALSPEC Vega = 0; PS1 and Roman: AB",
            "calspec_vega_convention_shift": {k: rnd(ctx.abv_calspec[k] - ABV_CATALOGUE[k], 3) for k in ("2MASS_J", "2MASS_H", "2MASS_Ks")},
            "magnitude_scale": "native = catalogue magnitudes (r = 3 px aperture, science-field global aperture scale)",
        },
        "science_field": sci, "control_field": ctl,
    }

    # every comparison, stratified: control field / eastern science tiles / the other four science tiles
    cell = lambda x: None if not x or not x.get("n") else {"n": x["n"], "median": x["median"], "se_boot": x["se_boot"]}
    nc = sci["jwst_nircam_luhman24_t2"]["colour_term_corrected"]
    t2c = sci["tmass_direct"].get("comparisons", {})
    strat = {}
    for b in AUDIT_BANDS:
        rec = {}
        cf = ctl.get("summary_by_band", {}).get(b)
        if cf:
            rec["control_field"] = {
                "weighted_mean_native": cf["weighted_mean_native"], "statistical_se": cf["statistical_se"],
                "spread_between_anchors_sd": cf["spread_between_anchors_sd"], "tile_spread_sd": cf["tile_spread_sd"],
                "tile_min_max_native": cf["tile_min_max_native"], "rescaled_to_control_ee": cf["weighted_mean_rescaled_to_control_ee"],
                "weighted_mean_native_pristine_profile": cf["weighted_mean_native_pristine_profile"],
                "anchors": {a: {"offset_native": o, "n": n_} for a, o, n_ in zip(cf["anchors"], cf["offsets_native"], cf["n_by_anchor"])}}
        for gname in TILE_GROUPS:
            g = {}
            for name, blk in (("hawki_drass16", hp), ("vision_meingast16", vp)):
                s_ = blk["by_tile_group"][gname]
                g[name] = {"all_clean": cell(s_["all_clean"][f"dZP_{b}"]), "stellar_profile": cell(s_["stellar_profile"][f"dZP_{b}"]),
                           "pristine_profile": cell(s_["pristine_profile"][f"dZP_{b}"]), "frac_stellar_profile": s_["frac_stellar_profile"][b]}
            if b in t2c and "by_tile_group" in t2c[b]:
                s_ = t2c[b]["by_tile_group"][gname]
                g["tmass_direct"] = {"all_clean": cell(s_["all_clean"]), "stellar_profile": cell(s_["stellar_profile"]),
                                     "pristine_profile": cell(s_["pristine_profile"]), "frac_stellar_profile": s_["frac_stellar_profile"]}
            if b in ("F106", "F158", "F213"):
                s_ = nc["by_tile_group"][gname]
                g["nircam_luhman24"] = {"all_clean": cell(s_["all_clean"][f"dZP_{b}"]), "stellar_profile": cell(s_["stellar_profile"][f"dZP_{b}"]),
                                        "pristine_profile": cell(s_["pristine_profile"][f"dZP_{b}"]),
                                        "frac_stellar_profile": s_["frac_stellar_profile"][b]}
            rec[gname] = g
        strat[b] = rec
    out["stratified_by_tile_group"] = {
        "note": "native-scale offsets (Roman - predicted, mag). stellar_profile / pristine_profile = stars whose r3/r5 concentration "
                f"is within [{C35_WINDOW[0]:+.2f}, {C35_WINDOW[1]:+.2f}] / [{C35_PRISTINE[0]:+.2f}, {C35_PRISTINE[1]:+.2f}] of the stellar "
                "locus in that band; HAWK-I and VISION use the photometric system preferred by the 2MASS test.", **strat}

    # how the manuscript's offsets decompose
    sub = lambda x, y: rnd(x - y, 3) if x is not None and y is not None else None
    dec = {}
    for b in ("F106", "F158", "F213"):
        cf = ctl.get("summary_by_band", {}).get(b, {})
        ctl_nat = cf.get("weighted_mean_native")
        rec = {"aperture_scale_bias": ctl.get("aperture_scale", {}).get(b, {}).get("native_too_faint_by_mag"),
               "control_field_native": ctl_nat, "control_field_after_aperture_rescale": cf.get("weighted_mean_rescaled_to_control_ee"),
               "control_field_anchor_spread_sd": cf.get("spread_between_anchors_sd"), "control_field_tile_spread_sd": cf.get("tile_spread_sd")}
        for name, key, a, blk in (("hawki_drass16", "vlt_hawki_drass16", h, hp), ("vision_meingast16", "vision_vista16", v, vp)):
            claimed = MANUSCRIPT_ZP[key][f"dZP_{b}"]
            allc, stel = blk[f"dZP_{b}"]["median"], blk["stellar_profile"][f"dZP_{b}"]["median"]
            pris = blk["pristine_profile"][f"dZP_{b}"]["median"]
            east, west = blk["by_tile_group"]["science_east_x39"], blk["by_tile_group"]["science_other_four"]
            e_all, e_st = east["all_clean"][f"dZP_{b}"]["median"], east["stellar_profile"][f"dZP_{b}"]["median"]
            w_all, w_st = west["all_clean"][f"dZP_{b}"]["median"], west["stellar_profile"][f"dZP_{b}"]["median"]
            rec[name] = {
                "manuscript_log_lambda_all_tiles": claimed,
                "log_lambda_by_tile_group": {g: a["log_lambda_reproduction_by_tile_group"][g][f"dZP_{b}"] for g in TILE_GROUPS},
                "colour_term_corrected_all_tiles_all_clean": allc, "colour_term_corrected_all_tiles_stellar_profile": stel,
                "colour_term_corrected_all_tiles_pristine_profile": pris,
                "east_all_clean": e_all, "east_stellar_profile": e_st, "other_four_all_clean": w_all, "other_four_stellar_profile": w_st,
                "east_pristine_profile": east["pristine_profile"][f"dZP_{b}"]["median"],
                "other_four_pristine_profile": west["pristine_profile"][f"dZP_{b}"]["median"],
                "pristine_minus_control_native": sub(pris, ctl_nat),
                "due_to_log_lambda_transformation": sub(claimed, allc), "due_to_non_stellar_profiles": sub(allc, stel),
                "east_stellar_minus_control_native": sub(e_st, ctl_nat), "other_four_stellar_minus_control_native": sub(w_st, ctl_nat),
                "other_four_minus_east_all_clean": sub(w_all, e_all), "other_four_minus_east_stellar_profile": sub(w_st, e_st),
            }
        dec[b] = rec
    out["decomposition_of_manuscript_offsets"] = dec
    write_json(TABLE_DIR / "phase10_zeropoint_audit.json", out)
    print("  [d] zero-point audit ->", TABLE_DIR / "phase10_zeropoint_audit.json")
    for b in AUDIT_BANDS:
        s_ = strat[b]
        cfb = s_.get("control_field", {})
        e_, w_ = s_["science_east_x39"]["hawki_drass16"]["stellar_profile"], s_["science_other_four"]["hawki_drass16"]["stellar_profile"]
        print(f"      {b}: control {cfb.get('weighted_mean_native')} (rescaled {cfb.get('rescaled_to_control_ee')}); HAWK-I stellar "
              f"profiles east {e_ and e_['median']} (n={e_ and e_['n']}), other four {w_ and w_['median']} (n={w_ and w_['n']})")
    return out


# --------------------------------------------------------------------------------------------
# Verification and summary
# --------------------------------------------------------------------------------------------
def verification(ctx: Context) -> dict:
    """Checks of the synthetic-photometry engine that do not involve the Roman catalogue."""
    piv = {k: (p.pivot() - p.svo_pivot) / p.svo_pivot for k, p in ctx.pb.items() if np.isfinite(p.svo_pivot)}
    zp = {k: ctx.abv_calspec[k] + 2.5 * np.log10(p.svo_vega_zp_jy / 3631.0) for k, p in ctx.pb.items() if np.isfinite(p.svo_vega_zp_jy)}
    fixed = [k for k in zp if k in ABV_CATALOGUE]
    sun = ctx.ab(ctx.bt.spectrum(5772.0, 4.44)).iloc[0] - 5.0 * np.log10(RSUN_CM / (10.0 * PC_CM))
    cat = {k: float(sun[k] - (ctx.abv[k] if FILTER_SYSTEM[k] == "Vega" else 0.0))
           for k in ("2MASS_J", "2MASS_H", "2MASS_Ks", "Gaia_G", "Gaia_BP", "Gaia_RP", "PS1_g", "PS1_r", "PS1_i", "F062", "F106", "F158", "F213")}
    vega = ctx.ab(ctx.vega).iloc[0]
    return {
        "pivot_vs_svo_max_abs_fractional_difference": rnd(max(abs(x) for x in piv.values()), 6),
        "ab_minus_vega_calspec_minus_svo_vega_zero_point": {
            "max_abs_excluding_catalogue_defined": rnd(max(abs(x) for k, x in zp.items() if k not in fixed), 4),
            "catalogue_defined_filters": {k: rnd(zp[k], 4) for k in fixed},
            "roman": {k: rnd(zp[k], 4) for k in ROMAN if k in zp}},
        "vega_colours_calspec_convention": {"note": "Vega = 0 in every band by construction; AB colours of Vega listed for reference",
                                            "F106-F158_AB": rnd(vega["F106"] - vega["F158"], 3), "F158-F213_AB": rnd(vega["F158"] - vega["F213"], 3)},
        "sun_btsettl_5772K_logg4.44_absolute_magnitudes": {
            **{k: rnd(x, 3) for k, x in cat.items()},
            "J-H_2MASS": rnd(cat["2MASS_J"] - cat["2MASS_H"], 3), "H-Ks_2MASS": rnd(cat["2MASS_H"] - cat["2MASS_Ks"], 3),
            "BP-RP": rnd(cat["Gaia_BP"] - cat["Gaia_RP"], 3),
            "systems": "2MASS and Gaia Vega, PS1 and Roman AB",
            "reference": "Willmer (2018): M_J = 3.67, M_H = 3.32, M_Ks = 3.27 (2MASS, Vega)"},
    }


PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#dddddd"
AGE_RAMP = {1.0: "#84b9f3", 3.0: "#257de0", 10.0: "#0f4a96"}       # one hue, light to dark, for the ordered ages
FIGURE_INPUTS = ["phase10_synthetic_colour_loci.csv", "phase10_extinction_coefficients.csv", "phase10_colour_terms.csv",
                 "phase10_isochrones_roman.csv", "phase10_zeropoint_audit.json"]


def digest_a(a: dict) -> dict:
    f = a["filters"]
    keys = ("pivot_um", "half_max_blue_um", "half_max_red_um", "effective_width_um", "ab_minus_vega_calspec", "config_tophat_edges_um",
            "config_tophat_pivot_um", "config_filter_wave_um", "tophat_minus_real_pivot_um", "config_wave_minus_real_pivot_um")
    return {"roman": {k: {x: f[k].get(x) for x in keys} for k in ROMAN},
            "ab_minus_vega": {k: {"calspec": f[k]["ab_minus_vega_calspec"], "adopted": f[k]["ab_minus_vega_adopted"],
                                  "pivot_um": f[k]["pivot_um"], "system": f[k]["catalogue_system"]} for k in f if k not in ROMAN},
            "zero_point_convention_shift_mag": a["zero_point_convention_shift_mag"]}


def digest_d(d: dict) -> dict:
    sci, ctl = d["science_field"], d["control_field"]
    out = {"conventions": d["conventions"], "stratified_by_tile_group": d["stratified_by_tile_group"],
           "decomposition_of_manuscript_offsets": d.get("decomposition_of_manuscript_offsets"),
           "reviewer_summary_check": sci["reviewer_summary_check"]}
    for key in ("vlt_hawki_drass16", "vision_vista16"):
        a = sci[key]
        blk = a["colour_term_corrected"][a["preferred"]]
        out[key] = {"n": a["n"], "catalogue_treated_as": a["preferred"], "log_lambda_reproduction": a["log_lambda_reproduction"],
                    "photometric_system_test_vs_2MASS": a["photometric_system_test_vs_2MASS"],
                    "all_clean": {k: blk[k] for k in blk if k.startswith("dZP_") or k.startswith("dCol_")},
                    "stellar_profile": blk["stellar_profile"], "pristine_profile": blk["pristine_profile"],
                    "by_ir_excess_flag": blk.get("by_ir_excess_flag"),
                    "by_concentration": blk.get("by_concentration")}
    nc = sci["jwst_nircam_luhman24_t2"]
    out["jwst_nircam_luhman24_t2"] = {"photometric_system_check": nc.get("photometric_system_check"),
                                      "manuscript_reproduction": nc["manuscript_reproduction"],
                                      **{k: nc["colour_term_corrected"][k] for k in ("n", "dZP_F158_vs_F162M", "dZP_F106_vs_F115W",
                                                                                     "dZP_F213_vs_F182M", "stellar_profile")}}
    out["tmass_direct"] = {b: {k: r.get(k) for k in ("n", "roman_mag_range", "all_clean", "stellar_profile", "template_sd_median")}
                           for b, r in sci["tmass_direct"].get("comparisons", {}).items()}
    if "summary_by_band" in ctl:
        out["control_field"] = {"aperture_scale": ctl["aperture_scale"], "summary_by_band": ctl["summary_by_band"],
                                "external_system_checks_vs_2MASS": ctl["external_system_checks_vs_2MASS"]}
    conc = {}
    for label, tr in (("science_field", sci["concentration_trends"]), ("control_field", ctl.get("concentration_trends", {}))):
        conc[label] = {b: {k: tr[b].get(k) for k in ("n", "c35_stellar_locus_used", "c35_locus_stored_in_catalogue",
                                                     "catalogue_point_source_floor_c35", "frac_below_stellar_window", "gaia_matched_fraction")}
                       for b in ROMAN if b in tr}
    out["concentration"] = conc
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="download,a,b,c,d,e", help="Comma-separated stages to run")
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = sorted(set(stages) - {"download", "a", "b", "c", "d", "e"})
    if unknown:
        ap.error(f"unknown stage(s): {', '.join(unknown)}")
    ensure_dirs()
    path = TABLE_DIR / "phase10_summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    if "download" in stages:
        summary["sources"] = {"download_status": stage_download(), **SOURCE_NOTES}
    ctx = Context()
    if "a" in stages:
        summary["a_passbands"] = digest_a(stage_a(ctx))
    if "b" in stages:
        summary["b_extinction"] = stage_b(ctx)
    if "c" in stages:
        summary["c_colour_loci"] = stage_c(ctx)
    if "d" in stages:
        summary["d_zero_points"] = digest_d(stage_d(ctx))
    if "e" in stages:
        summary["e_isochrones"] = stage_e(ctx)
    summary["verification"] = verification(ctx)
    summary["stages_run_last"] = stages
    summary["outputs"] = {
        "tables": ["phase10_passbands.json", "phase10_extinction_coefficients.csv", "phase10_synthetic_colour_loci.csv",
                   "phase10_colour_terms.csv", "phase10_zeropoint_audit.json", "phase10_isochrones_roman.csv", "phase10_summary.json"],
        "cache": str(PB_DIR.relative_to(ARCHIVE_BASE))}
    order = ["sources", "verification", "a_passbands", "b_extinction", "c_colour_loci", "d_zero_points", "e_isochrones",
             "stages_run_last", "outputs"]
    write_json(path, {k: summary[k] for k in order if k in summary})
    print("  summary ->", path)


if __name__ == "__main__":
    main()
