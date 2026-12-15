#!/usr/bin/env python3
"""Phase 13: reddening-slope / R_V re-measurement, full-covariance NICER, independent validation.

Review items addressed: Valency W5/C5 (map is not a sightline upper bound), W7/C7 (reddening slope),
W9/C9 (NICER construction and validation); internal review CR4 (R_V).

Stages (run all by default, or pick with ``--stages``):

  fetch      real Roman WFI passbands (SVO), cool-star model SEDs (STScI reference atlas), literature
             spectral types / extinctions for ONC members (VizieR), and the independent extinction maps
             of Scandariato+2011 (OMC-1 behind the ONC; Orion Nebula in front of the cluster) and
             Lombardi+2014 (Herschel-Planck 850 um optical depth)
  vectors    filter-integrated reddening vectors for G23 / F99 / F19 over the R_V range of each law
  slope      colour-excess ratios E(F062-F106)/E(F106-F158) (no F213 photometry) and E(F062-F106)/E(F106-F213)
             (the published ratio): classical estimators, a full-covariance errors-in-variables likelihood with
             magnitude-matched intrinsic colours and F062 non-detections kept as flux measurements, a forward
             simulation that calibrates every estimator against a known input slope, and a Teff-controlled
             ratio for spectroscopic members; each for all skycells, the eastern skycells, and the sources whose
             coadd zones are verified (script 11)
  nicer      full-covariance NICER A_V per source from F106-F158 and F158-F213 for the intrinsic colours of young
             stars and of field stars, averaged with the expected share of cluster members at its magnitude;
             rebuilt map with bootstrap sampling variance
  validate   comparison with independent extinctions, single stars versus the map, external total columns

The Phase 1-8 master catalogue, the control-field catalogue and the published NICER map are read
only; every product of this script is written under ``config.REANALYSIS_DIR / "extinction"`` (plus the
passband cache) and to the small JSON tables in ``outputs/tables``.

Populations. A reddening slope read off a colour-colour diagram needs the intrinsic colours of the
reddened sources. Two reference populations are used and named in every result:
  field   lightly reddened field stars of the off-cloud control field (same pipeline, same bands);
          appropriate for sources seen through the cloud;
  member  low-extinction ONC members with literature spectral types, dereddened with their literature
          A_V; appropriate for 1 Myr pre-main-sequence stars, which are 1-2 mag redder in F062-F106
          than field stars of the same F106-F213.
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from config import ARCHIVE_BASE, DERIVED_DIR, FILTERS, LANDMARKS, REANALYSIS_DIR, TABLE_DIR, ensure_dirs

warnings.filterwarnings("ignore", category=RuntimeWarning)

STUDY_DIR = Path(__file__).resolve().parent
EXT_DIR = REANALYSIS_DIR / "extinction"
PASSBAND_DIR = REANALYSIS_DIR / "passbands" / "svo"
SED_DIR = EXT_DIR / "sed_models"
EXTERNAL_DIR = EXT_DIR / "external"
LIT_AV_DIR = EXT_DIR / "literature_av"
MASTER_PATH = DERIVED_DIR / "orion_m42_master_5band.parquet"
CONTROL_PATH = REANALYSIS_DIR / "control" / "control_catalog.parquet"
PAPER_MAP_PATH = DERIVED_DIR / "orion_m42_nicer_av_map.npz"
LIT_DIR = DERIVED_DIR / "literature"

SVO_DATA_URL = "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Roman/WFI.{band}"
SVO_META_URL = "https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Roman/WFI.{band}"
PHOENIX_URL = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/phoenix/phoenixm00/phoenixm00_{teff}.fits"
PHOENIX_TEFF = (3000, 3500, 4000, 5000)

# The CDS archive tree is served by several mirrors; the first one that answers is used.
CDS_FTP_BASES = (
    "https://cdsarc.cds.unistra.fr/ftp",
    "https://cdsarc.u-strasbg.fr/ftp",
    "http://vizier.china-vo.org/ftp/cats",
)
EXTERNAL_FILES = {
    "scandariato2011/omc_map.fits.gz": "J/A+A/533/A38/maps/omc_map.fits.gz",
    "scandariato2011/omc_errmap.fits.gz": "J/A+A/533/A38/maps/omc_errmap.fits.gz",
    "scandariato2011/on_map.fits.gz": "J/A+A/533/A38/maps/on_map.fits.gz",
    "scandariato2011/on_errmap.fits.gz": "J/A+A/533/A38/maps/on_errmap.fits.gz",
    "lombardi2014/planck_herschel.fits.gz": "J/A+A/566/A45/planck_herschel.fits.gz",
}
# Spectral types, effective temperatures and extinctions of ONC members (same cone as Phase 5a).
VIZIER_TSV = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
LIT_AV_CATALOGS = {
    "hillenbrand1997": "J/AJ/113/1733",
    "dario2010": "J/ApJ/722/1092",
    "dario2012": "J/ApJ/748/14",
    "hillenbrand2013": "J/AJ/146/85",
    "fang2021": "J/ApJ/908/49",
}
CONE = "-c=83.8135+-5.4100&-c.rm=10.5&-out.all=1&-out.add=_RAJ2000,_DEJ2000&-out.max=50000"

ZP_AB = 31.40            # m_AB = ZP_AB - 2.5 log10(flux / nJy), as in the master catalogue
SEED = 13
TRAP_RA, TRAP_DEC = LANDMARKS["Trapezium (θ¹ Ori C)"]
# Lombardi+2014 (A&A 566, A45, Sect. 3.4): A_K = gamma * tau_850 + delta for Orion A.
L14_GAMMA_ORION_A = 2640.0
L14_DELTA_ORION_A = 0.012
AK_OVER_AV_RL85 = 0.112  # Rieke & Lebofsky (1985), the conversion used with the 2MASS NICER maps
NH_PER_AV = 2.0e21       # cm^-2 mag^-1; used only to put COUP X-ray columns on a rough A_V scale
F213_AB_MINUS_KS_VEGA = 1.90   # Phase 10 synthetic photometry (BT-Settl, 2500-4500 K): 1.89-1.91
LIT_GUARD_MAG = 1.2            # tolerance of the literature-match brightness guard (mag)
MEMBER_CAL_F213_MAX = 16.5     # member-locus calibrators: brighter than this (fainter literature entries
                               # have photometric temperatures and F062-F106 colours 1.5-2 mag bluer
                               # than any 1 Myr object of their luminosity)


# --------------------------------------------------------------------------------------------
# Downloads (curl, .part, exact-length check, atomic rename)
# --------------------------------------------------------------------------------------------
def _run_curl(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["curl", "-fSL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30", *args],
                          capture_output=True, text=True)


def remote_length(url: str) -> int | None:
    p = subprocess.run(["curl", "-fsSIL", "--retry", "3", "--connect-timeout", "30", "--max-time", "90", url],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    m = re.findall(r"(?im)^content-length:\s*(\d+)", p.stdout)
    return int(m[-1]) if m else None


def fetch_small(url: str, dest: Path, min_bytes: int = 200, verify_length: bool = False) -> bool:
    """Single-stream download of a small file. Returns True when ``dest`` is in place.
    ``verify_length`` compares against the server Content-Length (static files only; the SVO and
    VizieR endpoints are generated on request and advertise no stable length)."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    p = _run_curl(["-C", "-", "--max-time", "900", "-o", str(part), url])
    if p.returncode != 0 or not part.exists() or part.stat().st_size < min_bytes:
        part.unlink(missing_ok=True)
        return False
    if verify_length:
        expected = remote_length(url)
        if expected is None or part.stat().st_size != expected:
            part.unlink(missing_ok=True)
            return False
    part.rename(dest)
    return True


def fetch_segmented(url: str, dest: Path, expected: int, n_seg: int = 8) -> bool:
    """Ranged download of a large file from a slow mirror: ``n_seg`` resumable byte ranges are
    fetched side by side, concatenated into ``dest.part``, checked against the exact
    Content-Length and renamed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    edges = np.linspace(0, expected, n_seg + 1).astype(np.int64)
    segs = [(int(a), int(b) - 1, dest.with_name(f"{dest.name}.seg{k:02d}.part"))
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]

    def pull(seg) -> bool:
        a, b, path = seg
        want = b - a + 1
        for _ in range(8):
            have = path.stat().st_size if path.exists() else 0
            if have == want:
                return True
            if have > want:
                path.unlink()
                have = 0
            tmp = path.with_name(path.name + ".tmp")
            p = _run_curl(["--speed-limit", "2048", "--speed-time", "90", "-r", f"{a + have}-{b}", "-o", str(tmp), url])
            if tmp.exists():
                with open(path, "ab") as out, open(tmp, "rb") as src:
                    shutil.copyfileobj(src, out)
                tmp.unlink()
            if p.returncode != 0:
                time.sleep(3)
        return path.exists() and path.stat().st_size == want

    with ThreadPoolExecutor(max_workers=n_seg) as ex:
        ok = list(ex.map(pull, segs))
    if not all(ok):
        return False
    with open(part, "wb") as out:
        for _, _, path in segs:
            with open(path, "rb") as src:
                shutil.copyfileobj(src, out)
    if part.stat().st_size != expected:
        part.unlink()
        return False
    part.rename(dest)
    for _, _, path in segs:
        path.unlink(missing_ok=True)
    return True


def stage_fetch() -> dict:
    """Fetch passbands, model SEDs, literature tables and the external extinction maps.
    Returns (and stores) a provenance record; URLs of files already in place are kept."""
    prov_path = EXT_DIR / "fetch_provenance.json"
    old = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov: dict = {"passbands": {}, "sed_models": {}, "literature_av": {}, "external_maps": {}}
    for band in FILTERS:
        ok_d = fetch_small(SVO_DATA_URL.format(band=band), PASSBAND_DIR / f"Roman_WFI.{band}.dat")
        ok_m = fetch_small(SVO_META_URL.format(band=band), PASSBAND_DIR / f"Roman_WFI.{band}.xml")
        prov["passbands"][band] = {"curve": bool(ok_d), "metadata": bool(ok_m), "url": SVO_DATA_URL.format(band=band)}
    for teff in PHOENIX_TEFF:
        url = PHOENIX_URL.format(teff=teff)
        ok = fetch_small(url, SED_DIR / f"phoenixm00_{teff}.fits", min_bytes=10000, verify_length=True)
        prov["sed_models"][str(teff)] = {"ok": bool(ok), "url": url}
    for key, source in LIT_AV_CATALOGS.items():
        url = f"{VIZIER_TSV}?-source={source.replace('+', '%2B')}&{CONE}"
        ok = fetch_small(url, LIT_AV_DIR / f"{key}.tsv", min_bytes=2000)
        prov["literature_av"][key] = {"ok": bool(ok), "vizier_id": source, "url": url}
        print(f"[fetch] literature {key} ({source}): {'ok' if ok else 'NOT AVAILABLE'}", flush=True)
    for rel, cds_path in EXTERNAL_FILES.items():
        dest = EXTERNAL_DIR / rel
        rec = old.get("external_maps", {}).get(rel, {"ok": False, "url": None, "bytes": 0})
        if dest.exists():
            rec = {"ok": True, "url": rec.get("url"), "bytes": dest.stat().st_size}
        else:
            rec = {"ok": False, "url": None, "bytes": 0}
            for base in CDS_FTP_BASES:
                url = f"{base}/{cds_path}"
                size = remote_length(url)
                if not size or size < 1_000_000:
                    continue
                print(f"[fetch] {rel}: {size / 1e6:.1f} MB from {base}", flush=True)
                if fetch_segmented(url, dest, size):
                    rec = {"ok": True, "url": url, "bytes": size}
                    break
        prov["external_maps"][rel] = rec
        print(f"[fetch] {rel}: {'ok' if rec['ok'] else 'NOT AVAILABLE'}", flush=True)
    prov_path.write_text(json.dumps(prov, indent=2))
    return prov


# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------
def _load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, STUDY_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.fillna(default).astype(bool)


def band_ok(df: pd.DataFrame, band: str, snr: float | None = None) -> pd.Series:
    """Unsaturated, intact aperture core, optionally above an S/N threshold."""
    m = (~_bool(df[f"sat_{band}"])) & (df[f"core_nan_{band}"].fillna(9) == 0) & (~_bool(df[f"core_hole_{band}"], True))
    if snr is not None:
        m &= df[f"snr_{band}"] >= snr
    return m


def add_colours(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["x"] = df["mag_F106"] - df["mag_F213"]      # NIR baseline
    df["y"] = df["mag_F062"] - df["mag_F106"]      # optical - NIR
    df["h"] = df["mag_F106"] - df["mag_F158"]
    df["k"] = df["mag_F158"] - df["mag_F213"]
    return df


def read_master() -> pd.DataFrame:
    return add_colours(pd.read_parquet(MASTER_PATH))


def read_control() -> pd.DataFrame | None:
    return add_colours(pd.read_parquet(CONTROL_PATH)) if CONTROL_PATH.exists() else None


def mad_sd(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else float("nan")


def pct(v, q) -> list:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(t) for t in np.percentile(v, q)] if len(v) else [float("nan")] * len(q)


def jround(obj, nd: int = 4):
    """Round floats (recursively) so the committed JSON tables stay small and diff-friendly."""
    if isinstance(obj, dict):
        return {str(k): jround(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jround(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return jround(obj.tolist(), nd)
    return obj


def sky_match(ra: np.ndarray, dec: np.ndarray, ra2: np.ndarray, dec2: np.ndarray, radius_arcsec: float,
              fix_offset: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbour in catalogue 2 for every (ra, dec). ``fix_offset`` first removes the median
    positional offset of catalogue 2 (pre-2MASS astrometry of Hillenbrand 1997)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c1 = SkyCoord(ra * u.deg, dec * u.deg)
    ok2 = np.isfinite(ra2) & np.isfinite(dec2)
    ra2 = np.where(ok2, ra2, 0.0)
    dec2 = np.where(ok2, dec2, 89.0)
    c2 = SkyCoord(ra2 * u.deg, dec2 * u.deg)
    idx, sep, _ = c1.match_to_catalog_sky(c2)
    if fix_offset:
        near = sep.arcsec < 1.2
        if near.sum() >= 20:
            dra = np.median((ra2[idx] - ra)[near])
            dde = np.median((dec2[idx] - dec)[near])
            c2 = SkyCoord((ra2 - dra) * u.deg, (dec2 - dde) * u.deg)
            idx, sep, _ = c1.match_to_catalog_sky(c2)
    return idx, sep.arcsec < radius_arcsec


def _num(t: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(t[col], errors="coerce").to_numpy(float) if col in t.columns else np.full(len(t), np.nan)


def attach_literature(df: pd.DataFrame) -> pd.DataFrame:
    """Add literature Teff / A_V / membership columns (keyed by position) to a copy of ``df``."""
    lit5a = _load_module("05a_fetch_literature_catalogs.py", "phase05a")
    df = df.copy()
    ra, dec = df["ra"].to_numpy(float), df["dec"].to_numpy(float)

    def load(key: str) -> pd.DataFrame | None:
        p = LIT_AV_DIR / f"{key}.tsv"
        if not p.exists():
            return None
        tabs = lit5a.parse_vizier_asu_tsv(p.read_text(errors="replace"))
        return next(iter(tabs.values())) if tabs else None

    def put(key: str, cols: dict, radius: float = 0.8, fix_offset: bool = False) -> None:
        t = load(key)
        for out in cols:
            df[out] = np.nan
        if t is None or "ra_deg" not in t.columns:
            return
        idx, hit = sky_match(ra, dec, t["ra_deg"].to_numpy(float), t["dec_deg"].to_numpy(float), radius, fix_offset)
        for out, src in cols.items():
            df[out] = np.where(hit, _num(t, src)[idx], np.nan)

    put("dario2012", {"logT_d12": "logT", "av_d12": "Av", "logL_d12": "logL"})
    put("dario2010", {"logT_d10": "logT", "av_d10": "AV", "logL_d10": "logL"})
    put("hillenbrand1997", {"logT_h97": "logT", "av_h97": "AV", "logL_h97": "log(L)"}, fix_offset=True)
    put("fang2021", {"av_f21": "AV-1", "logL_f21": "logL*-1"})
    # Brightness guard. Most positional matches to these (optically bright) stars land on a much
    # fainter catalogue entry, because the star itself is saturated in the Roman mosaic. A match is
    # kept only if the Roman F213 magnitude agrees within LIT_GUARD_MAG with the one implied by the
    # literature luminosity: K_Vega = 4.74 - 2.5 logL - BC_K + DM + A_K, BC_K = 3.0 (K7-M6), A_K = 0.11 A_V.
    # The zero point of that prediction (bolometric correction, distance, aperture scale) is taken
    # from the median of the unsaturated, clean matches of each catalogue.
    from config import DIST_MOD
    m213 = df["mag_F213"].to_numpy(float)
    good_phot = (clean_stars(df) & band_ok(df, "F106", 10) & band_ok(df, "F213", 10)).to_numpy()
    df["lit_match_rejected"] = False
    guard: dict = {}
    for tag in ("d12", "d10", "h97", "f21"):
        logl = df[f"logL_{tag}"].to_numpy(float)
        av = np.nan_to_num(df[f"av_{tag}"].to_numpy(float), nan=0.0)
        pred = 4.74 - 2.5 * logl - 3.0 + DIST_MOD + F213_AB_MINUS_KS_VEGA + 0.11 * np.clip(av, 0.0, None)
        core = good_phot & np.isfinite(m213 - pred) & (np.abs(m213 - pred) < 2.0)
        zero = float(np.median((m213 - pred)[core])) if core.sum() >= 10 else 0.0
        pred = pred + zero
        df[f"dm213_{tag}"] = m213 - pred
        guard[tag] = {"zero_point_mag": zero, "n_positional": int(np.isfinite(logl).sum()),
                      "n_kept": int((np.isfinite(logl) & (np.abs(m213 - pred) < LIT_GUARD_MAG)).sum())}
        bad = np.isfinite(logl) & ~(np.abs(m213 - pred) < LIT_GUARD_MAG)
        nolum = ~np.isfinite(logl) & (df[f"av_{tag}"].notna().to_numpy() | (df[f"logT_{tag}"].notna().to_numpy() if f"logT_{tag}" in df else False))
        bad |= nolum & ~(m213 < 16.6)      # no luminosity listed: fall back to a plain brightness limit
        for col in (f"logT_{tag}", f"av_{tag}"):
            if col in df:
                df.loc[bad, col] = np.nan
        df["lit_match_rejected"] |= bad
    df["logT_lit"] = df["logT_d12"].fillna(df["logT_d10"]).fillna(df["logT_h97"])
    df["av_lit"] = df["av_d12"].fillna(df["av_f21"]).fillna(df["av_d10"]).fillna(df["av_h97"])
    df.attrs["lit_guard"] = guard

    def put_parquet(fname: str, cols: dict, radius: float) -> None:
        for out in cols:
            df[out] = np.nan
        p = LIT_DIR / fname
        if not p.exists():
            return
        t = pd.read_parquet(p)
        idx, hit = sky_match(ra, dec, t["ra_deg"].to_numpy(float), t["dec_deg"].to_numpy(float), radius)
        for out, src in cols.items():
            df[out] = np.where(hit, _num(t, src)[idx] if src else 1.0, np.nan)

    put_parquet("coup05_xray__table_1.parquet", {"coup_hit": None, "coup_lognh": "logNH"}, 0.8)
    put_parquet("megeath12_spitzer__table_1.parquet", {"aks_m12": "AKs"}, 0.8)
    put_parquet("luhman24_nirspec__table_1.parquet", {"ak_l24": "AK"}, 0.6)
    df["is_coup"] = df["coup_hit"].notna()
    df["has_spec"] = df["logT_lit"].notna() | df["av_lit"].notna()
    df["is_member"] = df["is_coup"] | _bool(df["gaia_onc_member"]) | df["has_spec"]
    return df


def sample_fits_maps(path: Path, coord_sets: dict, plane: int | None = None, galactic: bool = False) -> dict:
    """Bilinear samples of one FITS image at several coordinate sets {name: (ra_deg, dec_deg)}.
    The file is opened once (the maps are 0.2 GB each) and released on return."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    out = {}
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        wcs = WCS(hdul[0].header).celestial
    if plane is not None:
        data = data[plane]
    bad = ~np.isfinite(data)
    filled = np.where(bad, 0.0, data)
    for name, (ra, dec) in coord_sets.items():
        ra = np.asarray(ra, float)
        dec = np.asarray(dec, float)
        if galactic:
            c = SkyCoord(ra.ravel() * u.deg, dec.ravel() * u.deg).galactic
            px, py = wcs.all_world2pix(c.l.deg, c.b.deg, 0)
        else:
            px, py = wcs.all_world2pix(ra.ravel(), dec.ravel(), 0)
        val = map_coordinates(filled, [py, px], order=1, mode="constant", cval=np.nan)
        wgt = map_coordinates((~bad).astype(np.float32), [py, px], order=1, mode="constant", cval=0.0)
        val = np.where(wgt > 0.999, val, np.nan)
        out[name] = val.reshape(ra.shape)
    return out


# --------------------------------------------------------------------------------------------
# Stage: filter-integrated reddening vectors
# --------------------------------------------------------------------------------------------
LAW_RANGES = {"G23": (2.3, 5.6), "F99": (2.0, 6.0), "F19": (2.0, 6.0)}
AV_GRID = (0.5, 2.0, 5.0, 10.0, 20.0)
NOMINAL_SED, NOMINAL_AV = "PHX3500", 5.0


class Vectors:
    """Band extinctions A_band(A_V) through the real Roman passbands (SVO effective areas; the WFI
    detectors count photons, so the weight is F_lambda * T * lambda) for a model SED."""

    def __init__(self) -> None:
        from astropy.io import fits
        self.bands = list(FILTERS)
        self.grid = {}
        for b in self.bands:
            a = np.loadtxt(PASSBAND_DIR / f"Roman_WFI.{b}.dat")
            wg = np.linspace(a[:, 0].min(), a[:, 0].max(), 2000)
            self.grid[b] = (wg, np.interp(wg, a[:, 0], a[:, 1]))
        self.seds = {}
        for teff in PHOENIX_TEFF:
            p = SED_DIR / f"phoenixm00_{teff}.fits"
            if p.exists():
                with fits.open(p) as h:
                    d = h[1].data
                    self.seds[f"PHX{teff}"] = (np.asarray(d["WAVELENGTH"], float), np.asarray(d["g40"], float))
        w = np.linspace(4000.0, 26000.0, 6000)
        self.seds["BB3500"] = (w, 1.0 / (w ** 5 * np.expm1(1.43877688e8 / (w * 3500.0))))
        self._alam: dict = {}
        self._cache: dict = {}

    def _law_curve(self, law: str, rv: float, band: str) -> np.ndarray:
        key = (law, round(rv, 3), band)
        if key not in self._alam:
            import astropy.units as u
            from dust_extinction.parameter_averages import F19, F99, G23
            model = {"G23": G23, "F99": F99, "F19": F19}[law](Rv=rv)
            self._alam[key] = np.asarray(model(self.grid[band][0] * 1e-4 * u.micron), float)
        return self._alam[key]

    def a_band(self, law: str, rv: float, sed: str = NOMINAL_SED, av: float = NOMINAL_AV) -> dict:
        key = (law, round(rv, 3), sed, av)
        if key not in self._cache:
            ws, fs = self.seds[sed]
            out = {}
            for b in self.bands:
                wg, tg = self.grid[b]
                base = np.interp(wg, ws, fs) * tg * wg
                num = np.trapezoid(base * 10 ** (-0.4 * av * self._law_curve(law, rv, b)), wg)
                out[b] = float(-2.5 * np.log10(num / np.trapezoid(base, wg)))
            self._cache[key] = out
        return self._cache[key]

    def k(self, law: str, rv: float, sed: str = NOMINAL_SED, av: float = NOMINAL_AV) -> dict:
        return {b: v / av for b, v in self.a_band(law, rv, sed, av).items()}

    def slopes(self, law: str, rv: float, sed: str = NOMINAL_SED, av: float = NOMINAL_AV) -> dict:
        a = self.a_band(law, rv, sed, av)
        return {
            "opt_nir": (a["F062"] - a["F106"]) / (a["F106"] - a["F213"]),      # E(F062-F106)/E(F106-F213)
            "nir": (a["F106"] - a["F158"]) / (a["F158"] - a["F213"]),          # E(F106-F158)/E(F158-F213)
            "opt_h": (a["F062"] - a["F106"]) / (a["F106"] - a["F158"]),        # E(F062-F106)/E(F106-F158)
        }

    def ak_over_av(self, law: str, rv: float) -> float:
        """Monochromatic A(2.159 um)/A_V (2MASS Ks)."""
        import astropy.units as u
        from dust_extinction.parameter_averages import F19, F99, G23
        return float({"G23": G23, "F99": F99, "F19": F19}[law](Rv=rv)(np.array([2.159]) * u.micron)[0])

    def rv_grid(self, law: str) -> np.ndarray:
        lo, hi = LAW_RANGES[law]
        return np.round(np.arange(lo, hi + 1e-9, 0.1), 2)

    def slope_band(self, law: str, which: str) -> dict:
        """Slope versus R_V: nominal (3500 K photosphere, A_V = 5) with the envelope over the model
        SEDs and A_V = 2-10, i.e. the part of the prediction that is not R_V."""
        rvs = self.rv_grid(law)
        seds = [s for s in self.seds if s.startswith("PHX")]
        nom = np.array([self.slopes(law, rv)[which] for rv in rvs])
        allv = np.array([[self.slopes(law, rv, s, av)[which] for s in seds for av in (2.0, 5.0, 10.0)] for rv in rvs])
        return {"rv": rvs, "nominal": nom, "lo": allv.min(axis=1), "hi": allv.max(axis=1)}


def stage_vectors() -> dict:
    vec = Vectors()
    rows = []
    for law in LAW_RANGES:
        for rv in vec.rv_grid(law):
            for sed in vec.seds:
                for av in AV_GRID:
                    kk = vec.k(law, rv, sed, av)
                    sl = vec.slopes(law, rv, sed, av)
                    rows.append({"law": law, "rv": rv, "sed": sed, "av": av,
                                 **{f"A_{b}_over_AV": kk[b] for b in vec.bands},
                                 "slope_optnir": sl["opt_nir"], "slope_nir": sl["nir"], "slope_opt_h": sl["opt_h"]})
    table = pd.DataFrame(rows)
    table.to_csv(EXT_DIR / "reddening_vectors_real_passbands.csv", index=False, float_format="%.5f")

    out: dict = {"nominal": {"sed": NOMINAL_SED, "av": NOMINAL_AV,
                             "weighting": "photon-counting: integral of F_lambda * T(lambda) * lambda"},
                 "full_table": str((EXT_DIR / "reddening_vectors_real_passbands.csv").relative_to(ARCHIVE_BASE)), "laws": {}}
    for law in LAW_RANGES:
        rec = {"rv_range": list(LAW_RANGES[law])}
        for which in ("opt_nir", "nir", "opt_h"):
            sb = vec.slope_band(law, which)
            rec[f"slope_{which}"] = {"rv": sb["rv"], "nominal": sb["nominal"], "envelope_lo": sb["lo"], "envelope_hi": sb["hi"]}
        rec["coefficients"] = {}
        for rv in (3.1, 4.0, 5.5):
            rec["coefficients"][f"Rv{rv}"] = {
                "A_band_over_AV": vec.k(law, rv),
                "A_Ks_over_AV_monochromatic": vec.ak_over_av(law, rv),
                "curvature_slope_optnir_at_AV": {str(av): vec.slopes(law, rv, NOMINAL_SED, av)["opt_nir"] for av in AV_GRID},
                "sed_dependence_slope_optnir_at_AV5": {s: vec.slopes(law, rv, s, 5.0)["opt_nir"] for s in vec.seds},
            }
        out["laws"][law] = rec

    # Continuity with the published top-hat / blackbody vectors
    p3 = TABLE_DIR / "phase3_extinction_rv_summary.json"
    if p3.exists():
        ref = json.loads(p3.read_text())["rv_grain_growth_test"]["model_ref"]
        out["paper_tophat_blackbody"] = ref
        out["real_minus_paper_slope_optnir"] = {
            "G23_Rv3.1": vec.slopes("G23", 3.1)["opt_nir"] - ref["G23_Rv31_opt_nir"],
            "G23_Rv5.5": vec.slopes("G23", 5.5)["opt_nir"] - ref["G23_Rv55_opt_nir"],
            "F99_Rv3.1": vec.slopes("F99", 3.1)["opt_nir"] - ref["F99_Rv31_opt_nir"],
            "F99_Rv5.5": vec.slopes("F99", 5.5)["opt_nir"] - ref["F99_Rv55_opt_nir"],
        }

    # Cross-check against the Phase 10 coefficient table when it exists at run time
    p10 = TABLE_DIR / "phase10_extinction_coefficients.csv"
    if p10.exists():
        t10 = pd.read_csv(p10)
        need = {"law", "rv", "sed", "teff_k", "av", "A_F062_over_AV", "A_F213_over_AV", "slope_optnir", "slope_nir"}
        if need <= set(t10.columns):
            cmp_rows = []
            for _, r in t10.iterrows():
                sed = f"PHX{int(r['teff_k'])}" if "blackbody" not in str(r["sed"]).lower() else ("BB3500" if int(r["teff_k"]) == 3500 else None)
                if sed not in vec.seds or r["law"] not in LAW_RANGES or r["av"] <= 0:
                    continue
                kk = vec.k(r["law"], float(r["rv"]), sed, float(r["av"]))
                sl = vec.slopes(r["law"], float(r["rv"]), sed, float(r["av"]))
                cmp_rows.append({"sed_kind": "blackbody" if sed == "BB3500" else "photosphere",
                                 **{f"d_{b}": kk[b] - r[f"A_{b}_over_AV"] for b in vec.bands},
                                 "d_slope_optnir": sl["opt_nir"] - r["slope_optnir"], "d_slope_nir": sl["nir"] - r["slope_nir"]})
            c = pd.DataFrame(cmp_rows)
            chk = {"present": True, "n_rows_compared": int(len(c)),
                   "note": "this script minus Phase 10; Phase 10 photospheres are BT-Settl CIFIST, here PHOENIX (STScI atlas), so only the blackbody rows are a like-for-like check"}
            for kind, g in c.groupby("sed_kind"):
                chk[kind] = {"n": int(len(g)), "max_abs_dA_over_AV": float(g[[f"d_{b}" for b in vec.bands]].abs().to_numpy().max()),
                             "max_abs_dslope_optnir": float(g["d_slope_optnir"].abs().max()),
                             "max_abs_dslope_nir": float(g["d_slope_nir"].abs().max())}
            out["phase10_crosscheck"] = chk
        else:
            out["phase10_crosscheck"] = {"present": True, "note": "schema not recognised", "columns": list(t10.columns)[:20]}
    else:
        out["phase10_crosscheck"] = {"present": False, "note": "phase10_extinction_coefficients.csv absent at run time"}
    print(f"[vectors] G23 opt-NIR slope: Rv3.1 {vec.slopes('G23', 3.1)['opt_nir']:.3f}, Rv5.5 {vec.slopes('G23', 5.5)['opt_nir']:.3f} | "
          f"F99: Rv3.1 {vec.slopes('F99', 3.1)['opt_nir']:.3f}, Rv5.5 {vec.slopes('F99', 5.5)['opt_nir']:.3f} | "
          f"phase10 check: {out['phase10_crosscheck']}", flush=True)
    return out


# --------------------------------------------------------------------------------------------
# Tiles and coadd-integrity strata
# --------------------------------------------------------------------------------------------
EAST_TILES = ("083m06x39y56", "083m06x39y57")
WEST_TILES = ("083m06x41y56", "083m06x41y57")
VALIDITY_PATH = REANALYSIS_DIR / "registration" / "validity_science.npz"   # Phase 11 product (read only)
ZONE_BLOCK = 20     # px; zone status per 20 px block: 1 good, 0 mixed, -1 bad, -2 unverified, -3 no coverage
STRATA = ("all", "east", "zone_good")
STRATA_DEF = {
    "all": "all six science skycells pooled",
    "east": "the two eastern skycells 083m06x39y56 + 083m06x39y57 only (F213 coadds internally consistent)",
    "zone_good": "sources whose Phase 11 coadd-integrity zone is GOOD in every band the quantity uses "
                 "(falls back to 'not in the two western skycells' for F213 when the validity maps are absent)",
}


def attach_zone_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``zone_<band>``: the Phase 11 coadd-integrity status of every source in every band
    (1 good, 0 mixed, -1 bad, -2 unverified, -3 no coverage; -9 when the validity maps do not exist)."""
    df = df.copy()
    for b in FILTERS:
        df[f"zone_{b}"] = np.int8(-9)
    if VALIDITY_PATH.exists() and {"x_gaia", "y_gaia", "tile"} <= set(df.columns):
        z = np.load(VALIDITY_PATH)
        for tile, g in df.groupby("tile"):
            for b in FILTERS:
                key = f"{tile}:{b}"
                if key not in z.files:
                    continue
                st = z[key]
                bx = np.clip((np.nan_to_num(g["x_gaia"].to_numpy(float), nan=-1.0) // ZONE_BLOCK).astype(int), 0, st.shape[1] - 1)
                by = np.clip((np.nan_to_num(g["y_gaia"].to_numpy(float), nan=-1.0) // ZONE_BLOCK).astype(int), 0, st.shape[0] - 1)
                df.loc[g.index, f"zone_{b}"] = st[by, bx]
    return df


def has_zone_maps(df: pd.DataFrame) -> bool:
    return bool("zone_F106" in df.columns and (df["zone_F106"] != -9).any())


def zone_good(df: pd.DataFrame, bands) -> pd.Series:
    """Every band verified GOOD at the source position."""
    if has_zone_maps(df):
        m = pd.Series(True, index=df.index)
        for b in bands:
            m &= df[f"zone_{b}"] == 1
        return m
    return ~df["tile"].isin(WEST_TILES) if "F213" in bands else pd.Series(True, index=df.index)


def zone_not_bad(df: pd.DataFrame, bands) -> pd.Series:
    """No band proven misaligned at the source position (mixed and unverified zones are kept)."""
    if has_zone_maps(df):
        m = pd.Series(True, index=df.index)
        for b in bands:
            m &= df[f"zone_{b}"] != -1
        return m
    return ~df["tile"].isin(WEST_TILES) if "F213" in bands else pd.Series(True, index=df.index)


def integrity_summary(df: pd.DataFrame) -> dict:
    """Per skycell: zone status of the clean stars and a catalogue-level F213 health proxy (the
    F158-F213 colour predicted from F106-F158 for unreddened-to-reddened stars; a flux loss in F213
    drives it negative)."""
    out: dict = {"validity_maps_present": has_zone_maps(df), "tiles": {}}
    cl = clean_stars(df)
    q = cl & band_ok(df, "F106", 20) & band_ok(df, "F158", 20) & band_ok(df, "F213", 20)
    for tile, g in df.groupby("tile"):
        rec = {"n_sources": int(len(g)), "n_clean": int(cl[g.index].sum())}
        gq = g[q[g.index]]
        proxy = (gq["k"] - (gq["h"] - 0.3) / 2.3).to_numpy(float)
        rec["f213_proxy_n"] = int(len(gq))
        rec["f213_proxy_median"] = float(np.median(proxy)) if len(gq) else np.nan
        rec["f213_proxy_robust_sd"] = mad_sd(proxy)
        if has_zone_maps(df):
            gc = g[cl[g.index]]
            rec["clean_fraction_zone_good"] = {b: float((gc[f"zone_{b}"] == 1).mean()) for b in ("F062", "F106", "F158", "F213")}
            rec["clean_fraction_zone_bad"] = {b: float((gc[f"zone_{b}"] == -1).mean()) for b in ("F062", "F106", "F158", "F213")}
        out["tiles"][str(tile)] = rec
    out["f213_proxy"] = "median of (F158-F213) - (F106-F158 - 0.3)/2.3 for clean stars with S/N >= 20 in F106/F158/F213; about -0.2 in the control field"
    return out


# --------------------------------------------------------------------------------------------
# Intrinsic-colour reference populations
# --------------------------------------------------------------------------------------------
BAND_OF = {"x": ("F106", "F213"), "y": ("F062", "F106"), "h": ("F106", "F158"), "k": ("F158", "F213")}
CAL_WINDOW = {"x": (-0.6, 1.6), "y": (0.3, 5.0), "h": (-0.3, 1.3), "k": (-0.7, 0.9)}   # member calibrators
MEMBER_CAL_MAX = {"F213": MEMBER_CAL_F213_MAX, "F158": MEMBER_CAL_F213_MAX - 0.1}


def bands_of(cols) -> tuple:
    return tuple(b for b in ("F062", "F106", "F158", "F213") if any(b in BAND_OF[c] for c in cols))


def meas_cov(errs: dict, cols) -> np.ndarray:
    """Measurement covariance of the colours ``cols`` from the per-band magnitude errors: colours
    that share a band have correlated errors (negative when the band enters with opposite signs)."""
    n = len(next(iter(errs.values())))
    c = np.zeros((n, len(cols), len(cols)))
    for i, ci in enumerate(cols):
        for j, cj in enumerate(cols):
            for b, e in errs.items():
                si = int(BAND_OF[ci][0] == b) - int(BAND_OF[ci][1] == b)
                sj = int(BAND_OF[cj][0] == b) - int(BAND_OF[cj][1] == b)
                if si and sj:
                    c[:, i, j] += si * sj * np.asarray(e, float) ** 2
    return c


def colour_vector(kk: dict, cols) -> np.ndarray:
    """E(colour) / A_V for each colour from band coefficients A_band / A_V."""
    return np.array([kk[BAND_OF[c][0]] - kk[BAND_OF[c][1]] for c in cols])


def mean_k(vec: Vectors) -> dict:
    """Mean of the G23 R_V = 3.1 and 5.5 band coefficients (used where the choice barely matters:
    dereddening low-extinction calibrators and matching magnitudes)."""
    k1, k2 = vec.k("G23", 3.1), vec.k("G23", 5.5)
    return {b: 0.5 * (k1[b] + k2[b]) for b in k1}


def match_ratio(vec: Vectors, mband: str, col: str) -> float:
    """A_mband / E(col): turns a colour excess into the dimming of the matching magnitude."""
    kk = mean_k(vec)
    return float(kk[mband] / (kk[BAND_OF[col][0]] - kk[BAND_OF[col][1]]))


def _psd(cov: np.ndarray, floor: float = 0.02 ** 2) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (cov + cov.T))
    return (v * np.clip(w, floor, None)) @ v.T


class Reference:
    """Intrinsic colours ``cols`` of a reference population as a function of the dereddened
    magnitude in ``mband``: running robust mean vector and covariance with the mean measurement
    covariance of the reference stars removed. ``draw`` resamples real reference stars of similar
    magnitude (used by the forward simulation, so the mocks keep the non-Gaussian locus shape)."""

    def __init__(self, name: str, mband: str, cols, m: np.ndarray, colours: np.ndarray, mcov: np.ndarray, description: str) -> None:
        order = np.argsort(m)
        self.name, self.mband, self.cols, self.description = name, mband, tuple(cols), description
        self.nc = len(self.cols)
        self.m = np.asarray(m, float)[order]
        self.c = np.asarray(colours, float)[order]
        self.n = len(self.m)
        nb = int(np.clip(self.n // 60, 1, 6))
        edges = np.linspace(0, self.n, nb + 1).astype(int)
        self.centres, self.mu, self.cov = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            cc, mc = self.c[a:b], mcov[order][a:b]
            keep = np.ones(len(cc), bool)
            for _ in range(4):
                med = np.median(cc[keep], axis=0)
                sd = np.array([max(mad_sd(cc[keep][:, j]), 1e-3) for j in range(self.nc)])
                keep = np.all(np.abs(cc - med) < 4.0 * sd, axis=1)
            self.centres.append(float(np.median(self.m[a:b])))
            self.mu.append(np.median(cc[keep], axis=0))
            self.cov.append(_psd(np.cov(cc[keep].T) - mc[keep].mean(axis=0)))
        self.centres, self.mu, self.cov = np.array(self.centres), np.array(self.mu), np.array(self.cov)

    def stats(self, m0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m0 = np.asarray(m0, float)
        if len(self.centres) == 1:
            return np.repeat(self.mu, len(m0), axis=0), np.repeat(self.cov, len(m0), axis=0)
        mu = np.column_stack([np.interp(m0, self.centres, self.mu[:, j]) for j in range(self.nc)])
        cov = np.empty((len(m0), self.nc, self.nc))
        for i in range(self.nc):
            for j in range(self.nc):
                cov[:, i, j] = np.interp(m0, self.centres, self.cov[:, i, j])
        return mu, cov

    def matched(self, m: np.ndarray, colour: np.ndarray, col: str, ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference statistics at the dereddened magnitude implied by the star's own colour excess
        in ``col`` (``ratio`` = A_mband / E(col))."""
        j = self.cols.index(col)
        m = np.asarray(m, float)
        mu, _ = self.stats(m)
        m0 = m
        for _ in range(4):
            m0 = m - ratio * np.clip(colour - mu[:, j], 0.0, None)
            mu, _ = self.stats(m0)
        mu, cov = self.stats(m0)
        return mu, cov, m0

    def draw(self, m0: np.ndarray, rng: np.random.Generator, k_near: int = 40) -> np.ndarray:
        pos = np.searchsorted(self.m, m0)
        half = min(k_near, self.n) // 2
        j = np.clip(pos + rng.integers(-half, half + 1, size=len(m0)), 0, self.n - 1)
        return self.c[j]

    def summary(self) -> dict:
        out = {"description": self.description, "n": int(self.n), "matching_band": self.mband, "colours": list(self.cols),
               "magnitude_range": [float(self.m.min()), float(self.m.max())],
               "median_colours": dict(zip(self.cols, np.median(self.c, axis=0))),
               "robust_sd_colours": {c: mad_sd(self.c[:, i]) for i, c in enumerate(self.cols)},
               "magnitude_bins": self.centres}
        for i, c in enumerate(self.cols):
            out[f"bin_mean_{c}"] = self.mu[:, i]
            out[f"bin_intrinsic_sd_{c}"] = np.sqrt(np.clip(self.cov[:, i, i], 0, None))
        if self.nc >= 2:
            out["bin_intrinsic_corr_first_two"] = self.cov[:, 0, 1] / np.sqrt(self.cov[:, 0, 0] * self.cov[:, 1, 1])
        return out


class IsoReference(Reference):
    """Member reference whose mean colours follow a pre-main-sequence isochrone in the dereddened
    matching magnitude (the colour of a member depends on its luminosity, so a magnitude-limited
    reddened sample is intrinsically bluer than an unreddened one). The isochrone supplies the shape
    only: a constant offset per colour and the residual covariance are measured on the
    low-extinction spectroscopic members."""

    def __init__(self, name: str, mband: str, cols, m: np.ndarray, colours: np.ndarray, mcov: np.ndarray, description: str,
                 iso_m: np.ndarray, iso_c: np.ndarray, iso_label: str) -> None:
        self.name, self.mband, self.cols, self.description, self.iso_label = name, mband, tuple(cols), description, iso_label
        self.nc = len(self.cols)
        self.iso_m, self.iso_c = np.asarray(iso_m, float), np.asarray(iso_c, float)
        resid = np.asarray(colours, float) - self._iso(m)
        keep = np.ones(len(resid), bool)
        for _ in range(5):
            med = np.median(resid[keep], axis=0)
            sd = np.array([max(mad_sd(resid[keep][:, j]), 1e-3) for j in range(self.nc)])
            keep = np.all(np.abs(resid - med) < 3.0 * sd, axis=1)
        self.offset = np.median(resid[keep], axis=0)
        self.rcov = _psd(np.atleast_2d(np.cov(resid[keep].T)) - mcov[keep].mean(axis=0))
        self.resid = resid[keep] - self.offset
        self.m, self.c, self.n = np.asarray(m, float)[keep], np.asarray(colours, float)[keep], int(keep.sum())
        self.offset_err = np.array([mad_sd(resid[keep][:, j]) for j in range(self.nc)]) / np.sqrt(max(self.n, 1))

    def _iso(self, m0: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(m0, self.iso_m, self.iso_c[:, j]) for j in range(self.nc)])

    def stats(self, m0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m0 = np.asarray(m0, float)
        return self._iso(m0) + self.offset, np.repeat(self.rcov[None, :, :], len(m0), axis=0)

    def draw(self, m0: np.ndarray, rng: np.random.Generator, k_near: int = 40) -> np.ndarray:
        return self._iso(m0) + self.offset + self.resid[rng.integers(0, len(self.resid), size=len(m0))]

    def summary(self) -> dict:
        grid = np.array([12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 17.0])
        mu, _ = self.stats(grid)
        out = {"description": self.description, "isochrone": self.iso_label, "n": self.n, "matching_band": self.mband,
               "colours": list(self.cols), "magnitude_range_of_calibrators": [float(self.m.min()), float(self.m.max())],
               "offset_data_minus_isochrone": dict(zip(self.cols, self.offset)),
               "offset_standard_error": dict(zip(self.cols, self.offset_err)),
               "residual_sd": {c: float(np.sqrt(max(self.rcov[i, i], 0.0))) for i, c in enumerate(self.cols)},
               "median_colours": dict(zip(self.cols, np.median(self.c, axis=0))), "dereddened_magnitude_grid": grid}
        for i, c in enumerate(self.cols):
            out[f"mean_{c}"] = mu[:, i]
        return out


def clean_stars(df: pd.DataFrame) -> pd.Series:
    """The clean-point-source definition of the published slope fit (no S/N or colour condition)."""
    return _bool(df["is_clean_star"]) & (~_bool(df["is_ir_excess_yso"])) & (df["ridge_med_det"].fillna(0) < 0.10)


def build_field_reference(ctl: pd.DataFrame, vec: Vectors, ak_ctl: np.ndarray | None, mband: str, cols) -> tuple[Reference, dict]:
    """Field stars of the off-cloud control field, dereddened by the (small) Herschel-Planck column
    at each star with a diffuse-ISM (G23, R_V = 3.1) vector. F062 is only required at S/N >= 10 so
    that red field M dwarfs are not removed from the locus."""
    bands = bands_of(cols)
    sel = clean_stars(ctl) & (ctl["mag_F106"] < 21.5)
    for b in bands:
        sel &= band_ok(ctl, b, 10 if b == "F062" else 20)
    d = ctl[sel]
    kk = vec.k("G23", 3.1, "PHX4000", 0.5)
    kks = vec.ak_over_av("G23", 3.1)
    if ak_ctl is not None and np.isfinite(ak_ctl[sel.to_numpy()]).all():
        av = np.clip(ak_ctl[sel.to_numpy()], 0.0, None) / kks
        how = "Lombardi+2014 column at each star, A_V = A_K / %.3f (G23 R_V 3.1)" % kks
    else:
        av = np.full(len(d), 0.45)
        how = "constant A_V = 0.45 (E(B-V) ~ 0.11-0.20)"
    c = d[list(cols)].to_numpy(float) - av[:, None] * colour_vector(kk, cols)[None, :]
    m = d[f"mag_{mband}"].to_numpy(float) - av * kk[mband]
    mc = meas_cov({b: d[f"mag_err_{b}"].to_numpy(float) for b in bands}, cols)
    ref = Reference("field", mband, cols, m, c, mc,
                    "control-field stars (field dwarfs/giants and compact galaxies as selected by the same pipeline)")
    return ref, {"n": int(len(d)), "foreground_dereddening": how, "av_foreground_median": float(np.median(av)),
                 "av_foreground_p16_p84": pct(av, [16, 84])}


def load_isochrone(age_myr: float, mband: str, cols) -> tuple[np.ndarray, np.ndarray, str] | None:
    """BHAC15 / BT-Settl isochrone in the Roman bands from the Phase 10 table (apparent dereddened
    magnitude at the adopted distance, and the colours), lightly smoothed in mass."""
    from config import DIST_MOD
    path = TABLE_DIR / "phase10_isochrones_roman.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path)
    t = t[(t["model"] == "BHAC15") & (np.abs(t["age_myr"] - age_myr) < 1e-6)].sort_values(f"M_{mband}_AB")
    if len(t) < 8:
        return None
    c = np.column_stack([t[f"M_{BAND_OF[q][0]}_AB"] - t[f"M_{BAND_OF[q][1]}_AB"] for q in cols]).astype(float)
    sm = c.copy()
    for j in range(c.shape[1]):   # 3-point running median, then 3-point mean: removes grid-interpolation zigzags
        v = np.pad(c[:, j], 1, mode="edge")
        med = np.median(np.column_stack([v[:-2], v[1:-1], v[2:]]), axis=1)
        v = np.pad(med, 1, mode="edge")
        sm[:, j] = (v[:-2] + v[1:-1] + v[2:]) / 3.0
    return (t[f"M_{mband}_AB"].to_numpy(float) + DIST_MOD, sm,
            f"BHAC15 {age_myr:g} Myr (Phase 10 synthetic photometry, DM {DIST_MOD:.2f})")


def isochrone_age_check(df: pd.DataFrame, vec: Vectors, mband: str, ages=(1.0, 2.0, 3.0, 5.0)) -> dict:
    """Which isochrone age reproduces the luminosities of the members with literature Teff? The
    member locus is used as colour versus dereddened magnitude, so what matters is Teff(M). Returns
    the median and scatter of log Teff(literature) - log Teff(isochrone at the dereddened magnitude)."""
    from config import DIST_MOD
    path = TABLE_DIR / "phase10_isochrones_roman.csv"
    if not path.exists():
        return {"available": False}
    t = pd.read_csv(path)
    sel = (clean_stars(df) & band_ok(df, mband, 20) & df["logT_lit"].notna() & df["av_lit"].notna()
           & (df[f"mag_{mband}"] < MEMBER_CAL_MAX[mband]) & zone_not_bad(df, (mband,)))
    d = df[sel]
    m0 = d[f"mag_{mband}"].to_numpy(float) - mean_k(vec)[mband] * np.clip(d["av_lit"].to_numpy(float), 0.0, None)
    out: dict = {"available": True, "n": int(len(d)), "ages": {}}
    for age in ages:
        b = t[(t["model"] == "BHAC15") & (np.abs(t["age_myr"] - age) < 1e-6)].sort_values(f"M_{mband}_AB")
        if len(b) < 8 or len(d) < 5:
            continue
        dlt = d["logT_lit"].to_numpy(float) - np.interp(m0, b[f"M_{mband}_AB"].to_numpy(float) + DIST_MOD, np.log10(b["teff"].to_numpy(float)))
        out["ages"][f"{age:g}"] = {"median_dlogT": float(np.median(dlt)), "robust_sd_dlogT": mad_sd(dlt)}
    if out["ages"]:
        best = min(out["ages"], key=lambda a: abs(out["ages"][a]["median_dlogT"]))
        out["best_age_myr"] = float(best)
    return out


def build_member_reference(df: pd.DataFrame, vec: Vectors, age_myr: float, mband: str, cols) -> tuple[Reference | None, dict]:
    """ONC members with literature Teff and A_V <= 1.5, dereddened with the literature A_V (mean of the
    G23 R_V 3.1 and 5.5 vectors; the correction is <= 0.6 mag in F062-F106 and uncertain by < 0.1).
    They calibrate the zero point and scatter of an isochrone-shaped locus (``IsoReference``). Only
    stars outside zones with a proven coadd misalignment in the bands used are calibrators."""
    bands = bands_of(cols)
    av = df["av_lit"].to_numpy(float)
    sel = (clean_stars(df) & df["logT_lit"].notna() & (av >= -1.0) & (av <= 1.5)
           & (df[f"mag_{mband}"] < MEMBER_CAL_MAX[mband]) & zone_not_bad(df, bands))
    for b in bands:
        sel &= band_ok(df, b, 10 if b == "F062" else 20)
    for c in cols:
        sel &= (df[c] > CAL_WINDOW[c][0]) & (df[c] < CAL_WINDOW[c][1])
    d = df[sel]
    if len(d) < 12:
        return None, {"n": int(len(d)), "note": "too few low-extinction spectroscopic members for a member reference"}
    a = np.clip(d["av_lit"].to_numpy(float), 0.0, None)
    kk = mean_k(vec)
    c = d[list(cols)].to_numpy(float) - a[:, None] * colour_vector(kk, cols)[None, :]
    m = d[f"mag_{mband}"].to_numpy(float) - a * kk[mband]
    mc = meas_cov({b: d[f"mag_err_{b}"].to_numpy(float) for b in bands}, cols)
    desc = "ONC members with literature Teff and A_V <= 1.5, dereddened with the literature A_V"
    iso = load_isochrone(age_myr, mband, cols)
    meta = {"n_selected": int(len(d)), "logT_range": [float(d["logT_lit"].min()), float(d["logT_lit"].max())],
            "av_lit_median": float(np.median(a)), "calibrators_per_tile": {str(k): int(v) for k, v in d["tile"].value_counts().items()},
            "calibrator_source_ids": [int(v) for v in d["source_id"]]}
    if iso is None:
        ref = Reference("member", mband, cols, m, c, mc, desc + " (no isochrone table: single magnitude bin)")
        meta["isochrone"] = None
    else:
        ref = IsoReference("member", mband, cols, m, c, mc, desc, iso[0], iso[1], iso[2])
        meta["isochrone"] = iso[2]
    meta["n"] = int(ref.n)
    return ref, meta


def build_refs(df: pd.DataFrame, ctl: pd.DataFrame | None, vec: Vectors, ak_ctl: np.ndarray | None, mband: str, cols,
               match_col: str) -> dict:
    """Field and member references for one set of colours, plus member references of other ages."""
    out: dict = {"ratio": match_ratio(vec, mband, match_col), "field": None, "member": None, "meta": {}, "alt": {}}
    if ctl is not None:
        out["field"], out["meta"]["field"] = build_field_reference(ctl, vec, ak_ctl, mband, cols)
    age = isochrone_age_check(df, vec, mband)
    best = float(age.get("best_age_myr", 1.0)) if age.get("available") else 1.0
    best = min(max(best, 1.0), 3.0)
    out["member"], out["meta"]["member"] = build_member_reference(df, vec, best, mband, cols)
    out["meta"]["member"]["isochrone_age_check"] = age
    out["meta"]["member"]["adopted_age_myr"] = best
    out["best_age"] = best
    for a in (1.0, 2.0, 3.0):
        if abs(a - best) > 1e-6:
            r_alt, _ = build_member_reference(df, vec, a, mband, cols)
            if isinstance(r_alt, IsoReference):
                out["alt"][a] = r_alt
    if out["field"] is None:
        # No control catalogue: the member reference is the only measured locus (stated in the output).
        out["field"] = out["member"]
        out["meta"]["field"] = {"note": "control catalogue absent; member reference used for every source"}
    return out


def class_stats(refs: dict, member: np.ndarray, m: np.ndarray, colour: np.ndarray, col: str, mode: str = "class") -> tuple[np.ndarray, np.ndarray]:
    """Mean vector and covariance of the intrinsic colours for every star. ``mode``: 'class' uses the
    member reference for known members and the field reference otherwise; 'field' / 'member' force one."""
    n, nc = len(colour), refs["field"].nc
    mu = np.empty((n, nc))
    cov = np.empty((n, nc, nc))
    has_mem = refs.get("member") is not None
    if mode == "class" and has_mem:
        use_mem = member.astype(bool)
    elif mode == "member" and has_mem:
        use_mem = np.ones(n, bool)
    else:
        use_mem = np.zeros(n, bool)
    for flag, key in ((True, "member"), (False, "field")):
        mk = use_mem == flag
        if mk.any():
            mu[mk], cov[mk], _ = refs[key].matched(m[mk], colour[mk], col, refs["ratio"])
    return mu, cov


def load_inputs() -> dict:
    """Master catalogue with literature and coadd-integrity columns, the control catalogue, and the
    Herschel-Planck column at the control stars."""
    df = attach_zone_status(attach_literature(read_master()))
    ctl = read_control()
    ak_ctl = None
    if ctl is not None:
        l14 = EXTERNAL_DIR / "lombardi2014" / "planck_herschel.fits.gz"
        if l14.exists():
            tau = sample_fits_maps(l14, {"ctl": (ctl["ra"].to_numpy(float), ctl["dec"].to_numpy(float))}, plane=0, galactic=True)["ctl"]
            ak_ctl = L14_GAMMA_ORION_A * tau + L14_DELTA_ORION_A
    return {"df": df, "ctl": ctl, "ak_ctl": ak_ctl}


# --------------------------------------------------------------------------------------------
# Slope estimators
# --------------------------------------------------------------------------------------------
GH_T, GH_W = np.polynomial.hermite.hermgauss(24)
Y_WINDOW = (-1.0, 8.0)     # outlier component: top-band flux unrelated to the reddened photosphere
DET_SNR = 5.0              # above this the top band enters as a magnitude, below as a flux

# A colour pair is (x, y) = (shared - far, top - shared); the slope is E(y)/E(x).
PAIRS = {
    "kfree": {"top": "F062", "shared": "F106", "far": "F158", "xcol": "h", "ycol": "y", "law": "opt_h",
              "window": (-0.3, 3.6), "ywin": (0.0, 6.5), "grid": (0.4, 4.2), "starts": (1.3, 1.9, 2.5),
              "sim_true": (1.0, 1.4, 1.8, 2.2, 2.6, 3.0), "xcut": 1.2, "label": "E(F062-F106)/E(F106-F158)"},
    "f213": {"top": "F062", "shared": "F106", "far": "F213", "xcol": "x", "ycol": "y", "law": "opt_nir",
             "window": (-0.3, 4.5), "ywin": (0.0, 6.5), "grid": (0.2, 3.0), "starts": (0.8, 1.3, 1.8),
             "sim_true": (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0), "xcut": 2.0, "label": "E(F062-F106)/E(F106-F213)"},
    "nir": {"top": "F106", "shared": "F158", "far": "F213", "xcol": "k", "ycol": "h", "law": "nir",
            "window": (-0.4, 2.5), "ywin": (-0.3, 4.0), "grid": (0.8, 4.2), "starts": (1.6, 2.2, 2.8),
            "sim_true": (1.4, 1.8, 2.2, 2.6, 3.0), "xcut": 0.8, "label": "E(F106-F158)/E(F158-F213)"},
}


def pair_bands(pair: str) -> tuple:
    P = PAIRS[pair]
    return (P["top"], P["shared"], P["far"])


def classical_slopes(x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 8:
        return {"n": int(len(x)), "ols": np.nan, "inverse_ols": np.nan, "rma": np.nan, "pearson_r": np.nan}
    c = np.cov(x, y)
    return {"n": int(len(x)), "ols": float(c[0, 1] / c[0, 0]), "inverse_ols": float(c[1, 1] / c[0, 1]),
            "rma": float(np.sign(c[0, 1]) * np.sqrt(c[1, 1] / c[0, 0])), "pearson_r": float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))}


def prep_like(xcol: np.ndarray, m_shared: np.ndarray, e_shared: np.ndarray, e_far: np.ndarray,
              f_top: np.ndarray, sf_top: np.ndarray, mu_x: np.ndarray, mu_y: np.ndarray,
              sxx: np.ndarray, sxy: np.ndarray, syy: np.ndarray, use_nondet: bool = True, det_snr: float = DET_SNR) -> dict:
    """Arrays for the slope likelihood of a colour pair (x, y) = (shared - far, top - shared).
    Intrinsic colours enter through their mean (mu_x, mu_y) and covariance (sxx, sxy, syy)."""
    snr = f_top / sf_top
    det = snr >= det_snr
    keep = np.isfinite(xcol) & np.isfinite(f_top) & (sf_top > 0) & np.isfinite(mu_x + mu_y + sxx + sxy + syy)
    if not use_nondet:
        keep &= det
    D = {"x": xcol[keep], "m": m_shared[keep], "es": e_shared[keep], "ef": e_far[keep], "f": f_top[keep], "sf": sf_top[keep],
         "mu_x": mu_x[keep], "mu_y": mu_y[keep], "sxx": np.clip(sxx[keep], 1e-4, None), "sxy": sxy[keep],
         "syy": np.clip(syy[keep], 1e-4, None), "det": det[keep], "keep": keep}
    d = D["det"]
    D["y"] = np.full(len(d), np.nan)
    D["y"][d] = ZP_AB - 2.5 * np.log10(D["f"][d]) - D["m"][d]
    D["et"] = np.where(d, 1.0857 * D["sf"] / np.where(d, D["f"], 1.0), np.nan)
    width = Y_WINDOW[1] - Y_WINDOW[0]
    ln_out = np.full(len(d), -np.log(width))
    nd = ~d
    if nd.any():
        yy = np.linspace(Y_WINDOW[0], Y_WINDOW[1], 91)
        fp = 10 ** (-0.4 * (D["m"][nd, None] + yy[None, :] - ZP_AB))
        dens = np.exp(-0.5 * ((D["f"][nd, None] - fp) / D["sf"][nd, None]) ** 2) / (np.sqrt(2 * np.pi) * D["sf"][nd, None])
        ln_out[nd] = np.log(np.clip(dens.mean(axis=1), 1e-300, None))
    D["ln_out"] = ln_out
    D["n"], D["n_det"] = int(len(d)), int(d.sum())
    return D


def slope_nll(theta: np.ndarray, D: dict, anchored: bool) -> float:
    """-ln L of slope s, zero-point offset a, outlier fraction p and extra scatter. For every star the
    intrinsic colour and the reddening are integrated out: with a flat prior on the colour excess the
    residual z = (y - mu_y) - s (x - mu_x) is Gaussian with variance
    Syy - 2 s Sxy + s^2 Sxx (intrinsic) + (1 + s)^2 e_shared^2 + s^2 e_far^2 (shared-band covariance)."""
    from scipy.special import logsumexp
    s, a, lp, ls = theta
    if anchored:
        a = 0.0
    p = 1.0 / (1.0 + np.exp(-lp))
    v = (D["syy"] - 2 * s * D["sxy"] + s * s * D["sxx"] + (1 + s) ** 2 * D["es"] ** 2 + s * s * D["ef"] ** 2 + np.exp(2 * ls))
    v = np.clip(v, 1e-5, None)
    mu = D["mu_y"] + a + s * (D["x"] - D["mu_x"])
    d = D["det"]
    ll_in = np.empty(len(d))
    var = v[d] + D["et"][d] ** 2
    ll_in[d] = -0.5 * ((D["y"][d] - mu[d]) ** 2 / var + np.log(2 * np.pi * var))
    nd = ~d
    if nd.any():
        eps = np.sqrt(2.0 * v[nd])[:, None] * GH_T[None, :]
        fp = 10 ** (-0.4 * (D["m"][nd, None] + mu[nd, None] + eps - ZP_AB))
        lnn = -0.5 * (((D["f"][nd, None] - fp) / D["sf"][nd, None]) ** 2 + np.log(2 * np.pi * D["sf"][nd, None] ** 2))
        ll_in[nd] = logsumexp(lnn + np.log(GH_W)[None, :], axis=1) - 0.5 * np.log(np.pi)
    ll = np.logaddexp(np.log1p(-p) + ll_in, np.log(p) + D["ln_out"])
    return float(-np.sum(ll))


SLOPE_BOUNDS = [(0.1, 4.5), (-2.5, 2.5), (-7.0, 1.4), (np.log(0.01), np.log(1.5))]


def fit_slope(D: dict, anchored: bool, starts=(0.8, 1.3, 1.8), s_fixed: float | None = None, x0=None) -> dict:
    from scipy.optimize import minimize
    if D["n"] < 12:
        return {"slope": np.nan, "n": D["n"], "n_det": D["n_det"], "nll": np.nan}
    best = None
    bounds = list(SLOPE_BOUNDS)
    if s_fixed is not None:
        bounds[0] = (s_fixed, s_fixed)
        starts = (s_fixed,)
    for s0 in starts:
        t0 = np.array([s0, 0.0, -3.0, np.log(0.2)]) if x0 is None else np.array([s0, *x0])
        r = minimize(slope_nll, t0, args=(D, anchored), method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    s, a, lp, ls = best.x
    return {"slope": float(s), "intercept_offset": 0.0 if anchored else float(a), "outlier_fraction": float(1 / (1 + np.exp(-lp))),
            "extra_scatter_mag": float(np.exp(ls)), "nll": float(best.fun), "n": D["n"], "n_det": D["n_det"],
            "_nuis": [float(a), float(lp), float(ls)]}


def profile_slope(D: dict, anchored: bool, best: dict, grid: np.ndarray) -> dict:
    """Profile-likelihood intervals (2 Delta lnL = 1 and 3.84) on the slope."""
    if not np.isfinite(best.get("slope", np.nan)):
        return {}
    nll = np.array([fit_slope(D, anchored, s_fixed=float(s), x0=best["_nuis"])["nll"] for s in grid])
    d2 = 2.0 * (nll - min(best["nll"], nll.min()))

    def interval(level: float) -> tuple[float, float]:
        inside = np.where(d2 <= level)[0]
        if len(inside) == 0:
            return float("nan"), float("nan")
        lo, hi = inside[0], inside[-1]
        a = grid[lo] if lo == 0 else np.interp(level, [d2[lo], d2[lo - 1]], [grid[lo], grid[lo - 1]])
        b = grid[hi] if hi == len(grid) - 1 else np.interp(level, [d2[hi], d2[hi + 1]], [grid[hi], grid[hi + 1]])
        return float(a), float(b)

    lo68, hi68 = interval(1.0)
    lo95, hi95 = interval(3.84)
    return {"lo68": lo68, "hi68": hi68, "lo95": lo95, "hi95": hi95,
            "open_ended_95": bool(d2[0] <= 3.84 or d2[-1] <= 3.84), "profile_grid": grid, "profile_2dlnL": d2}


def run_like(S: dict, refs: dict, pair: str, mode: str, anchored: bool, use_nondet: bool,
             det_snr: float = DET_SNR, profile: bool = True, starts=None) -> dict:
    """One likelihood fit of the slope of ``pair`` on the per-star arrays ``S``."""
    P = PAIRS[pair]
    mu, cov = class_stats(refs, S["member"], S["m_far"], S["xc"], P["xcol"], mode)
    D = prep_like(S["xc"], S["m_sh"], S["e_sh"], S["e_far"], S["f_top"], S["sf_top"],
                  mu[:, 0], mu[:, 1], cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1], use_nondet, det_snr)
    best = fit_slope(D, anchored, starts or P["starts"])
    out = {k: v for k, v in best.items() if not k.startswith("_")}
    if profile and np.isfinite(best.get("slope", np.nan)):
        pr = profile_slope(D, anchored, best, np.arange(P["grid"][0], P["grid"][1] + 1e-9, 0.05))
        out.update({k: v for k, v in pr.items() if not k.startswith("profile")})
        out["_profile"] = (pr.get("profile_grid"), pr.get("profile_2dlnL"))
    return out


def spec_excess_ratio(d: pd.DataFrame, xn: str, yn: str, rng: np.random.Generator, deg: int = 2, n_boot: int = 1000) -> dict:
    """Colour-excess ratio at fixed spectral type for spectroscopic members. Both colours are
    regressed on poly(log Teff) plus a reddening term:
      iv        ratio of the two coefficients on the literature A_V (instrumental variable; noise in
                A_V,lit attenuates both coefficients equally, so the ratio is unaffected to first order)
      ols       coefficient of y on x at fixed Teff (attenuated by any scatter of x at fixed Teff)
      inverse   1 / coefficient of x on y at fixed Teff (inflated by any scatter of y at fixed Teff)."""
    T = d["logT_lit"].to_numpy(float) - 3.55
    A = d["av_lit"].to_numpy(float)
    xv, yv = d[xn].to_numpy(float), d[yn].to_numpy(float)
    ok = np.isfinite(T + A + xv + yv)
    T, A, xv, yv = T[ok], A[ok], xv[ok], yv[ok]
    if len(T) < 20:
        return {"n": int(len(T))}
    P = np.column_stack([T ** j for j in range(deg + 1)])

    def rfit(X: np.ndarray, t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        keep = w.copy()
        for _ in range(5):
            c, *_ = np.linalg.lstsq(X[keep], t[keep], rcond=None)
            r = t - X @ c
            sd = max(mad_sd(r[keep]), 1e-3)
            keep = w & (np.abs(r - np.median(r[keep])) < 3.0 * sd)
        return c, keep, sd

    def one(idx: np.ndarray) -> tuple[float, float, float, float, float, int, float, float]:
        Pi, Ai, xi, yi = P[idx], A[idx], xv[idx], yv[idx]
        w = np.ones(len(idx), bool)
        cx, kx, sdx = rfit(np.column_stack([Pi, Ai]), xi, w)
        cy, ky, sdy = rfit(np.column_stack([Pi, Ai]), yi, w)
        both = kx & ky
        cx, _, _ = rfit(np.column_stack([Pi, Ai]), xi, both)
        cy, _, _ = rfit(np.column_stack([Pi, Ai]), yi, both)
        co, _, _ = rfit(np.column_stack([Pi, xi]), yi, both)
        ci, _, _ = rfit(np.column_stack([Pi, yi]), xi, both)
        return cy[-1] / cx[-1], co[-1], 1.0 / ci[-1], cx[-1], cy[-1], int(both.sum()), sdx, sdy

    full = one(np.arange(len(T)))
    boots = np.array([one(rng.integers(0, len(T), len(T)))[:3] for _ in range(n_boot)])
    out = {"n": int(len(T)), "n_used": full[5], "poly_degree_logT": deg,
           "coef_x_per_AVlit": float(full[3]), "coef_y_per_AVlit": float(full[4]),
           "resid_sd_x": float(full[6]), "resid_sd_y": float(full[7])}
    for j, name in enumerate(("iv", "ols", "inverse")):
        b = boots[:, j][np.isfinite(boots[:, j])]
        out[name] = {"slope": float(full[j]), "p16": float(np.percentile(b, 16)), "p84": float(np.percentile(b, 84)),
                     "p2.5": float(np.percentile(b, 2.5)), "p97.5": float(np.percentile(b, 97.5))}
    return out


def slope_to_rv(vec: Vectors, law: str, which: str, s: float, lo68: float, hi68: float, lo95: float, hi95: float) -> dict:
    """Translate a slope and its intervals to R_V. The model prediction is a band (envelope over
    photospheres 3000-5000 K and A_V 2-10), so an R_V is allowed when the band overlaps the interval."""
    sb = vec.slope_band(law, which)
    rv, nom, blo, bhi = sb["rv"], sb["nominal"], sb["lo"], sb["hi"]

    def allowed(lo: float, hi: float) -> list:
        ok = (bhi >= lo) & (blo <= hi) if np.isfinite(lo + hi) else np.zeros(len(rv), bool)
        return [float(rv[ok].min()), float(rv[ok].max())] if ok.any() else []

    order = np.argsort(nom)
    inside = (s >= nom.min()) and (s <= nom.max()) if np.isfinite(s) else False
    monotonic = bool(np.all(np.diff(nom) < 0) or np.all(np.diff(nom) > 0))
    point = float(np.interp(s, nom[order], rv[order])) if inside and monotonic else None
    a68, a95 = allowed(lo68, hi68), allowed(lo95, hi95)
    i31, i55 = int(np.argmin(np.abs(rv - 3.1))), int(np.argmin(np.abs(rv - 5.5)))

    def ok_at(i: int, lo: float, hi: float) -> bool:
        return bool(np.isfinite(lo + hi) and bhi[i] >= lo and blo[i] <= hi)

    return {"law": law, "rv_range_of_law": [float(rv.min()), float(rv.max())],
            "model_slope_range_nominal": [float(nom.min()), float(nom.max())],
            "model_slope_range_envelope": [float(blo.min()), float(bhi.max())],
            "model_slope_Rv3.1": float(nom[i31]), "model_slope_Rv5.5": float(nom[i55]),
            "model_band_Rv3.1": [float(blo[i31]), float(bhi[i31])], "model_band_Rv5.5": [float(blo[i55]), float(bhi[i55])],
            "rv_point": point,
            "rv_point_note": None if point is not None else ("slope outside the range the law can produce" if not inside else "slope not monotonic in R_V"),
            "rv_allowed_68": a68, "rv_allowed_95": a95,
            "allowed_68_touches_edge_of_law": bool(a68 and (a68[0] <= rv.min() + 1e-6 or a68[1] >= rv.max() - 1e-6)),
            "allowed_95_touches_edge_of_law": bool(a95 and (a95[0] <= rv.min() + 1e-6 or a95[1] >= rv.max() - 1e-6)),
            "Rv3.1_inside_95": ok_at(i31, lo95, hi95), "Rv5.5_inside_95": ok_at(i55, lo95, hi95),
            "Rv3.1_inside_68": ok_at(i31, lo68, hi68), "Rv5.5_inside_68": ok_at(i55, lo68, hi68)}


# --------------------------------------------------------------------------------------------
# Stage: reddening slope
# --------------------------------------------------------------------------------------------
def _arrays(df: pd.DataFrame, sel: pd.Series, pair: str) -> dict:
    P = PAIRS[pair]
    d = df[sel]
    n = len(d)
    S = {"index": d.index.to_numpy(),
         "member": d["is_member"].to_numpy(bool) if "is_member" in d else np.zeros(n, bool),
         "has_spec": d["has_spec"].to_numpy(bool) if "has_spec" in d else np.zeros(n, bool),
         "r_pc": d["r_trap_pc"].to_numpy(float) if "r_trap_pc" in d else np.full(n, np.nan),
         "bkg_top": d[f"bkg_{P['top']}"].to_numpy(float) if f"bkg_{P['top']}" in d else np.full(n, np.nan),
         "tile": d["tile"].to_numpy().astype(str),
         "east": d["tile"].isin(EAST_TILES).to_numpy(),
         "zgood": zone_good(d, pair_bands(pair)).to_numpy() if "zone_F106" in d else np.ones(n, bool)}
    for role, key in (("top", "top"), ("sh", "shared"), ("far", "far")):
        b = P[key]
        S[f"m_{role}"] = d[f"mag_{b}"].to_numpy(float)
        S[f"e_{role}"] = d[f"mag_err_{b}"].to_numpy(float)
        S[f"f_{role}"] = d[f"flux_{b}"].to_numpy(float)
        S[f"sf_{role}"] = d[f"flux_err_{b}"].to_numpy(float)
    S["xc"] = S["m_sh"] - S["m_far"]
    S["yc"] = S["m_top"] - S["m_sh"]
    return S


def subset(S: dict, m: np.ndarray) -> dict:
    return {k: v[m] for k, v in S.items()}


def stratum_mask(S: dict, st: str) -> np.ndarray:
    n = len(S["xc"])
    return {"all": np.ones(n, bool), "east": S["east"], "zone_good": S["zgood"],
            "not_east": ~S["east"], "zone_not_good": ~S["zgood"]}[st]


def top_band_usable(df: pd.DataFrame, band: str) -> pd.Series:
    """Position-based quality of the band that may be undetected (no cut on its flux)."""
    return (_bool(df[f"cov_{band}"]) & np.isfinite(df[f"flux_{band}"]) & (df[f"flux_err_{band}"] > 0)
            & (df[f"core_nan_{band}"].fillna(9) == 0) & (~_bool(df[f"core_hole_{band}"], True)) & (~_bool(df[f"sat_{band}"])))


def pair_sample(df: pd.DataFrame, pair: str) -> dict:
    """Selection on the two redder bands only: clean sources with S/N >= 10 in the shared and far
    bands inside the colour window of the independent variable; the top band is not selected on."""
    P = PAIRS[pair]
    sel = (clean_stars(df) & band_ok(df, P["shared"], 10) & band_ok(df, P["far"], 10) & top_band_usable(df, P["top"])
           & (df[P["xcol"]] >= P["window"][0]) & (df[P["xcol"]] <= P["window"][1]))
    return _arrays(df, sel, pair)


def paper_mask(S: dict, pair: str) -> np.ndarray:
    """The published kind of selection inside the sample: top band S/N >= 10 and a window on the
    dependent colour (this is the truncation the censored likelihood avoids)."""
    lo, hi = PAIRS[pair]["ywin"]
    return (S["f_top"] / S["sf_top"] >= 10) & np.isfinite(S["yc"]) & (S["yc"] >= lo) & (S["yc"] <= hi)


def poisson_term(df: pd.DataFrame, band: str) -> float:
    bright = (df[f"snr_{band}"] > 50) & (~_bool(df[f"sat_{band}"]))
    return float(np.nanmedian(df.loc[bright, f"flux_err_{band}"] ** 2 / df.loc[bright, f"flux_{band}"]))


def make_mock(S: dict, refs: dict, pair: str, s_true: float, rng: np.random.Generator, g_top: float,
              frac_nonmember_as_member: float = 0.0, contam_frac: float = 0.0) -> dict:
    """Mock catalogue conditional on the real sample. Every star keeps its observed shared-band
    magnitude, its (shared - far) colour, class flag and per-band noise; its intrinsic colours are
    resampled from the reference population it is assumed to belong to, the top band follows from
    the input slope, and all three bands receive a new noise realisation before the real cuts are
    re-applied."""
    P = PAIRS[pair]
    n = len(S["xc"])
    truth_member = S["member"].copy()
    if refs.get("member") is None:
        truth_member[:] = False
    elif frac_nonmember_as_member > 0:
        truth_member |= rng.random(n) < frac_nonmember_as_member
    x0 = np.empty(n)
    y0 = np.empty(n)
    for flag, key in ((True, "member"), (False, "field")):
        m = truth_member == flag
        if m.any():
            _, _, m0 = refs[key].matched(S["m_far"][m], S["xc"][m], P["xcol"], refs["ratio"])
            c = refs[key].draw(m0, rng)
            x0[m], y0[m] = c[:, 0], c[:, 1]
    E = S["xc"] - x0
    E = np.where(E > 0, E, rng.uniform(0.0, 0.1, n))
    x_true = x0 + E
    y_true = y0 + s_true * E
    F_sh = 10 ** (-0.4 * (S["m_sh"] - ZP_AB))
    F_far = 10 ** (-0.4 * (S["m_sh"] - x_true - ZP_AB))
    F_top = 10 ** (-0.4 * (S["m_sh"] + y_true - ZP_AB))
    if contam_frac > 0:   # top-band flux that is not photospheric (nebular emission inside the aperture)
        hit = rng.random(n) < contam_frac
        F_top = np.where(hit, F_top + 10 ** (-0.4 * (S["m_sh"] + rng.uniform(0.5, 3.5, n) - ZP_AB)), F_top)
    sf_top = np.sqrt(np.clip(S["sf_top"] ** 2 + g_top * (F_top - np.clip(S["f_top"], 0, None)), (0.5 * S["sf_top"]) ** 2, None))
    f_sh = F_sh + rng.normal(0, 1, n) * S["sf_sh"]
    f_far = F_far + rng.normal(0, 1, n) * S["sf_far"]
    f_top = F_top + rng.normal(0, 1, n) * sf_top
    with np.errstate(invalid="ignore", divide="ignore"):
        m_sh = ZP_AB - 2.5 * np.log10(f_sh)
        m_far = ZP_AB - 2.5 * np.log10(f_far)
        m_top = ZP_AB - 2.5 * np.log10(f_top)
    M = dict(S)
    M.update({"m_sh": m_sh, "m_far": m_far, "m_top": m_top, "xc": m_sh - m_far, "yc": m_top - m_sh,
              "e_sh": 1.0857 * S["sf_sh"] / f_sh, "e_far": 1.0857 * S["sf_far"] / f_far,
              "f_top": f_top, "sf_top": sf_top, "f_sh": f_sh, "f_far": f_far})
    keep = (f_sh / S["sf_sh"] >= 10) & (f_far / S["sf_far"] >= 10) & (M["xc"] >= P["window"][0]) & (M["xc"] <= P["window"][1])
    return subset(M, keep)


# name -> (subsample, reference mode, anchored zero point, keep top-band non-detections)
EST_SPECS = {
    "members_censored_free": ("members", "member", False, True),
    "members_censored_anchored": ("members", "member", True, True),
    "members_detections_free": ("members", "member", False, False),
    "members_detections_anchored": ("members", "member", True, False),
    "all_classref_censored_free": ("all", "class", False, True),
    "all_classref_censored_anchored": ("all", "class", True, True),
    "nonmembers_fieldref_censored_free": ("nonmembers", "field", False, True),
    "nonmembers_fieldref_censored_anchored": ("nonmembers", "field", True, True),
    "paper_selection_classref_eiv_free": ("paper", "class", False, False),
}
MEMBER_EST = tuple(n for n in EST_SPECS if n.startswith("members_"))
PRIMARY = "members_censored_free"
CLASSICAL = ("ols", "inverse_ols", "rma", "paper_clipped_rma")


def pick(S: dict, which: str, pair: str) -> dict:
    if which == "members":
        return subset(S, S["member"])
    if which == "nonmembers":
        return subset(S, ~S["member"])
    if which == "paper":
        return subset(S, paper_mask(S, pair))
    return S


def pair_estimators(S: dict, refs: dict, pair: str, m03, quick: bool, names=None) -> dict:
    """Every estimator of the slope of ``pair`` on one (real or mock) sample. ``quick`` returns
    point estimates only (used on mocks)."""
    out: dict = {}
    Pp = pick(S, "paper", pair)
    cl = classical_slopes(Pp["xc"], Pp["yc"])
    paper = m03.robust_linear_slope_bootstrap(Pp["xc"], Pp["yc"], n_boot=2 if quick else 300)
    out["ols"], out["inverse_ols"], out["rma"] = cl["ols"], cl["inverse_ols"], cl["rma"]
    out["paper_clipped_rma"] = paper["slope"]
    for name, (which, mode, anchored, nondet) in EST_SPECS.items():
        if names is not None and name not in names:
            continue
        r = run_like(pick(S, which, pair), refs, pair, mode, anchored, nondet, profile=not quick,
                     starts=PAIRS[pair]["starts"][::2] if quick else None, det_snr=10.0 if which == "paper" else DET_SNR)
        out[name] = r["slope"] if quick else r
    if not quick:
        out["_classical"] = cl
        out["_paper"] = paper
    return out


def run_simulation(S: dict, refs: dict, truth_refs: dict, pair: str, m03, rng: np.random.Generator, g_top: float,
                   n_rep: int, names=None, **mock_kw) -> dict:
    """Mock catalogues at each input slope -> mean and scatter of every estimator, and the linear
    calibration est = alpha + beta * true used to debias the real-data value."""
    sim_true = PAIRS[pair]["sim_true"]
    est_names = list(CLASSICAL) + [n for n in EST_SPECS if names is None or n in names]
    raw = {n: [] for n in est_names}
    truths = []
    for s_true in sim_true:
        for _ in range(n_rep):
            mock = make_mock(S, truth_refs, pair, s_true, rng, g_top, **mock_kw)
            est = pair_estimators(mock, refs, pair, m03, quick=True, names=names)
            truths.append(s_true)
            for n in est_names:
                raw[n].append(est.get(n, np.nan))
    truths = np.array(truths)
    out = {"s_true": list(sim_true), "n_rep": int(n_rep), "estimators": {}}
    for n in est_names:
        v = np.array(raw[n], float)
        ok = np.isfinite(v)
        mean = [float(np.mean(v[ok & (truths == t)])) if (ok & (truths == t)).any() else np.nan for t in sim_true]
        sd = [float(np.std(v[ok & (truths == t)])) if (ok & (truths == t)).any() else np.nan for t in sim_true]
        if ok.sum() >= 6:
            beta, alpha = np.polyfit(truths[ok], v[ok], 1)
            resid = float(np.std(v[ok] - (alpha + beta * truths[ok])))
        else:
            beta = alpha = resid = np.nan
        out["estimators"][n] = {"mean": mean, "sd": sd, "alpha": float(alpha), "beta": float(beta), "scatter": resid}
    return out


def debias(value: float, cal: dict) -> dict:
    """Invert the calibration line; the mock scatter divided by the calibration slope is the
    statistical error of the debiased value. A flat calibration (beta ~ 0) means the estimator
    carries no information on the slope."""
    a, b, sc = cal["alpha"], cal["beta"], cal["scatter"]
    if not np.isfinite(value + a + b) or abs(b) < 0.15:
        return {"debiased": None, "stat": None, "note": "calibration slope < 0.15: estimator is insensitive to the true slope"}
    return {"debiased": float((value - a) / b), "stat": float(sc / abs(b)), "bias_at_value": float(value - (value - a) / b)}


def _fmt(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def rv_block(vec: Vectors, which: str, final: dict) -> dict:
    if final.get("debiased") is None:
        return {}
    out = {}
    for law in LAW_RANGES:
        r = slope_to_rv(vec, law, which, final["debiased"], final["lo68"], final["hi68"], final["lo95"], final["hi95"])
        r["pull_Rv3.1_sigma"] = (r["model_slope_Rv3.1"] - final["debiased"]) / final["total_hi"]
        r["pull_Rv5.5_sigma"] = (r["model_slope_Rv5.5"] - final["debiased"]) / (final["total_hi"] if r["model_slope_Rv5.5"] > final["debiased"] else final["total_lo"])
        out[law] = r
    return out


def fit_stratum(pair: str, st: str, S: dict, R: dict, vec: Vectors, m03, rng: np.random.Generator, g_top: float,
                n_rep: int, nir_slope: float | None = None) -> tuple[dict, dict]:
    """All estimators, the forward-simulation calibration, the debiased slope and its R_V reading
    for one colour pair in one stratum. Returns (JSON record, diagnostics for the figure)."""
    P = PAIRS[pair]
    refs = {"field": R["field"], "member": R["member"], "ratio": R["ratio"]}
    full = st == "all"
    mem = S["member"]
    snr = S["f_top"] / S["sf_top"]
    o: dict = {"n": int(len(mem)), "members": int(mem.sum()), "nonmembers": int((~mem).sum()),
               "members_top_band_snr_ge_5": int((mem & (snr >= DET_SNR)).sum()),
               "top_band_snr_ge_5": int((snr >= DET_SNR).sum()), "top_band_snr_ge_10": int((snr >= 10).sum()),
               "top_band_flux_le_0": int((S["f_top"] <= 0).sum()),
               "published_like_selection": {"n": int(paper_mask(S, pair).sum()), "members": int((paper_mask(S, pair) & mem).sum())},
               "per_tile": {t: int((S["tile"] == t).sum()) for t in sorted(set(S["tile"]))}}
    diag: dict = {}
    if o["members"] < 12 or R["member"] is None:
        o["note"] = "fewer than 12 known members in this stratum (or no member reference): no member-based fit"
        return o, diag
    names = None if full else MEMBER_EST
    real = pair_estimators(S, refs, pair, m03, quick=False, names=names)
    paper = real.pop("_paper")
    cl = real.pop("_classical")
    Pm = pick(S, "paper", pair)
    o["classical_published_like_selection"] = {
        **cl, "paper_clipped_rma": paper["slope"], "paper_clipped_rma_err": paper.get("slope_err"),
        "paper_clipped_ols": paper.get("slope_ols"), "paper_clipped_n": paper["n"],
        "members_only": classical_slopes(Pm["xc"][Pm["member"]], Pm["yc"][Pm["member"]]),
        "nonmembers_only": classical_slopes(Pm["xc"][~Pm["member"]], Pm["yc"][~Pm["member"]]),
    }
    like = {n: real[n] for n in real if n not in CLASSICAL}
    prof = like[PRIMARY].get("_profile")
    like = {n: _fmt(v) for n, v in like.items()}
    M = pick(S, "members", pair)
    xcut = P["xcut"]
    variants = {f"members_{P['xcol']}_lt_{xcut:g}_censored_free": (subset(M, M["xc"] < xcut), "member", False, True)}
    if full:
        N = pick(S, "nonmembers", pair)
        bk = np.nanmedian(M["bkg_top"]) if np.isfinite(M["bkg_top"]).any() else np.nan
        variants.update({
            f"members_{P['xcol']}_lt_{xcut:g}_censored_anchored": (subset(M, M["xc"] < xcut), "member", True, True),
            "members_low_top_band_background_free": (subset(M, M["bkg_top"] < bk), "member", False, True),
            "members_high_top_band_background_free": (subset(M, M["bkg_top"] >= bk), "member", False, True),
            "members_inner_lt_0p3pc_free": (subset(M, M["r_pc"] < 0.30), "member", False, True),
            "members_outer_ge_0p3pc_free": (subset(M, M["r_pc"] >= 0.30), "member", False, True),
            "members_inner_lt_0p3pc_anchored": (subset(M, M["r_pc"] < 0.30), "member", True, True),
            "members_outer_ge_0p3pc_anchored": (subset(M, M["r_pc"] >= 0.30), "member", True, True),
            "members_with_spectra_censored_free": (subset(M, M["has_spec"]), "member", False, True),
            "members_without_spectra_censored_free": (subset(M, ~M["has_spec"]), "member", False, True),
            "nonmembers_memberref_censored_free": (N, "member", False, True),
            "all_fieldref_censored_free": (S, "field", False, True),
            "all_memberref_censored_free": (S, "member", False, True),
        })
    for name, (smp, mode, anch, nd) in variants.items():
        like[name] = _fmt(run_like(smp, refs, pair, mode, anch, nd))
    # isochrone-age sensitivity of the member locus (the adopted age is the one whose Teff(M)
    # matches the members with literature Teff; the other ages are kept as a systematic)
    age_refs = {}
    for age, r_age in R["alt"].items():
        age_refs[age] = {"field": R["field"], "member": r_age, "ratio": R["ratio"]}
        like[f"members_censored_free_isochrone_{age:g}Myr"] = _fmt(run_like(M, age_refs[age], pair, "member", False, True))
        like[f"members_censored_anchored_isochrone_{age:g}Myr"] = _fmt(run_like(M, age_refs[age], pair, "member", True, True))
    o["likelihood_estimators"] = like
    r = like[PRIMARY]
    print(f"[slope] {pair}/{st}: primary {r['slope']:.3f} [{r.get('lo68', np.nan):.2f}, {r.get('hi68', np.nan):.2f}] "
          f"n={r['n']} det={r['n_det']} | anchored {like['members_censored_anchored']['slope']:.3f} | "
          f"clipped RMA {paper['slope']:.3f} (n={paper['n']})", flush=True)
    if full:
        def stable(q: dict) -> bool:
            return bool(q.get("n_det", 0) >= 40 and np.isfinite(q.get("lo68", np.nan)) and (q["hi68"] - q["lo68"]) < 0.25 * q["slope"])
        ri, ro = like["members_inner_lt_0p3pc_free"], like["members_outer_ge_0p3pc_free"]
        o["inner_outer_split_members"] = {
            "inner_lt_0p3pc": {"slope": ri["slope"], "lo68": ri.get("lo68"), "hi68": ri.get("hi68"), "n": ri["n"], "n_det": ri["n_det"], "stable": stable(ri)},
            "outer_ge_0p3pc": {"slope": ro["slope"], "lo68": ro.get("lo68"), "hi68": ro.get("hi68"), "n": ro["n"], "n_det": ro["n_det"], "stable": stable(ro)},
            "difference_inner_minus_outer": ri["slope"] - ro["slope"],
            "difference_sigma": (ri["slope"] - ro["slope"]) / max(np.hypot(0.5 * (ri.get("hi68", np.nan) - ri.get("lo68", np.nan)),
                                                                           0.5 * (ro.get("hi68", np.nan) - ro.get("lo68", np.nan))), 1e-9),
            "stability_rule": ">= 40 top-band detections and a 68% interval narrower than 25% of the slope",
        }

    # ---- forward simulation ---------------------------------------------------------------------
    pout = float(like[PRIMARY].get("outlier_fraction", 0.1))
    scenarios = {
        "nominal": (refs, {"contam_frac": pout}, "members drawn from the member locus, non-members from the field locus, top-band contamination at the fitted outlier fraction"),
        "no_contamination": (refs, {"contam_frac": 0.0}, "as nominal without contaminated top-band fluxes"),
    }
    if full:
        scenarios["nonmembers_30pct_members"] = (refs, {"contam_frac": pout, "frac_nonmember_as_member": 0.30},
                                                 "30% of the non-members are unrecognised members (member-locus colours) while the estimators treat them as field")
    for age, rr in age_refs.items():
        scenarios[f"member_locus_{age:g}Myr_truth"] = (rr, {"contam_frac": pout},
                                                       f"members follow the {age:g} Myr isochrone shape while the estimators assume {R['best_age']:g} Myr")
    sim: dict = {"s_true": list(P["sim_true"]), "n_rep": int(n_rep), "scenarios": {}}
    for name, (truth_refs, kw, desc) in scenarios.items():
        t1 = time.time()
        res = run_simulation(S, refs, truth_refs, pair, m03, rng, g_top, n_rep, names=names, **kw)
        res["description"] = desc
        sim["scenarios"][name] = res
        e = res["estimators"]
        print(f"[slope] {pair}/{st} simulation '{name}' ({time.time() - t1:.0f}s): primary beta={e[PRIMARY]['beta']:.2f} "
              f"alpha={e[PRIMARY]['alpha']:+.2f} scatter={e[PRIMARY]['scatter']:.3f} | clipped RMA mean {np.round(e['paper_clipped_rma']['mean'], 2).tolist()}", flush=True)
    est_names = list(sim["scenarios"]["nominal"]["estimators"])
    real_values = {n: (real[n] if n in CLASSICAL else like[n]["slope"]) for n in est_names}
    sim["real_data_values"] = real_values
    sim["debiased"] = {sc: {n: debias(real_values[n], sim["scenarios"][sc]["estimators"][n]) for n in est_names} for sc in sim["scenarios"]}
    o["forward_simulation"] = sim

    # ---- final slope --------------------------------------------------------------------------
    nom = sim["debiased"]["nominal"]
    prim = nom[PRIMARY]
    comp: dict = {}
    if prim["debiased"] is not None and np.isfinite(like[PRIMARY].get("lo68", np.nan)):
        anch = nom["members_censored_anchored"]["debiased"]
        comp["anchored_vs_free"] = abs(anch - prim["debiased"]) / 2 if anch is not None else None
        sc_vals = [sim["debiased"][sc][PRIMARY]["debiased"] for sc in sim["debiased"]
                   if sim["debiased"][sc][PRIMARY]["debiased"] is not None and not sc.startswith("member_locus_")]
        comp["calibration_scenarios"] = float(max(abs(v - prim["debiased"]) for v in sc_vals)) if sc_vals else None
        ages = [like[k]["slope"] for k in like if k.startswith("members_censored_free_isochrone_") and np.isfinite(like[k]["slope"])]
        comp["member_locus_age_1_to_3_Myr"] = float(max(abs(a - like[PRIMARY]["slope"]) for a in ages)) if ages else None
        cut = like[f"members_{P['xcol']}_lt_{xcut:g}_censored_free"]
        comp["colour_range"] = abs(cut["slope"] - like[PRIMARY]["slope"]) / 2 if np.isfinite(cut.get("slope", np.nan)) else None
        beta = max(sim["scenarios"]["nominal"]["estimators"][PRIMARY]["beta"], 0.15)
        stat = float(max(prim["stat"], 0.5 * (like[PRIMARY]["hi68"] - like[PRIMARY]["lo68"]) / beta))
        sys = float(np.sqrt(sum(v ** 2 for v in comp.values() if v is not None)))
        up = 0.0
        if P["far"] == "F213" and P["top"] == "F062" and nir_slope is not None and np.isfinite(nir_slope):
            # The members' NIR slope E(F106-F158)/E(F158-F213) falls below every extinction law when the
            # F213 fluxes are too bright with reddening (K-band excess) or lose flux for bright stars
            # (the coadd misalignment). Either inflates E(F106-F213) by S_law (S_obs + 1) / (S_obs (S_law + 1))
            # and lowers this slope by the same factor: a one-sided (upward) systematic.
            s_law = min(vec.slopes(law, rv)["nir"] for law in LAW_RANGES for rv in (3.1, 5.5))
            if 0 < nir_slope < s_law:
                up = float(prim["debiased"] * (s_law * (nir_slope + 1.0) / (nir_slope * (s_law + 1.0)) - 1.0))
                comp["f213_excess_or_flux_loss_one_sided_upward"] = up
        tot_lo, tot_hi = float(np.hypot(stat, sys)), float(np.sqrt(stat ** 2 + sys ** 2 + up ** 2))
        final = {"estimator": PRIMARY, "population": "known ONC members (member reference locus)",
                 "raw": like[PRIMARY]["slope"], "raw_lo68": like[PRIMARY]["lo68"], "raw_hi68": like[PRIMARY]["hi68"],
                 "debiased": prim["debiased"], "stat": stat, "sys": sys, "total_lo": tot_lo, "total_hi": tot_hi,
                 "sys_components": comp, "lo68": prim["debiased"] - tot_lo, "hi68": prim["debiased"] + tot_hi,
                 "lo95": prim["debiased"] - 1.96 * tot_lo, "hi95": prim["debiased"] + 1.96 * tot_hi,
                 "calibration": {k: sim["scenarios"]["nominal"]["estimators"][PRIMARY][k] for k in ("alpha", "beta", "scatter")},
                 "interval_note": "stat = larger of mock scatter and profile-likelihood half-width, both divided by the calibration slope; "
                                  "sys = quadrature sum of the symmetric components; a one-sided component widens the upper side only; 95% = 1.96 x total"}
    else:
        final = {"estimator": PRIMARY, "debiased": None, "raw": like[PRIMARY].get("slope"), "note": prim.get("note", "no finite profile interval")}
    o["final"] = final
    o["rv"] = rv_block(vec, P["law"], final)
    if final.get("debiased") is not None:
        print(f"[slope] {pair}/{st} FINAL {final['debiased']:.3f} -{final['total_lo']:.3f} +{final['total_hi']:.3f} "
              f"(stat {final['stat']:.3f}, sys {final['sys']:.3f}) | G23 R_V 68%: {o['rv']['G23']['rv_allowed_68']} "
              f"3.1 in 95%: {o['rv']['G23']['Rv3.1_inside_95']} 5.5 in 95%: {o['rv']['G23']['Rv5.5_inside_95']}", flush=True)
    if prof is not None and prof[0] is not None:
        diag[f"profile_grid_{pair}_{st}"], diag[f"profile_2dlnL_{pair}_{st}"] = prof
    cal = sim["scenarios"]["nominal"]["estimators"]
    diag[f"sim_true_{pair}_{st}"] = np.array(P["sim_true"], float)
    for n in (PRIMARY, "members_detections_free", "paper_clipped_rma", "ols", "rma"):
        if n in cal:
            diag[f"sim_mean_{n}_{pair}_{st}"] = np.array(cal[n]["mean"], float)
            diag[f"sim_sd_{n}_{pair}_{st}"] = np.array(cal[n]["sd"], float)
    return o, diag


def slope_for_pair(pair: str, I: dict, vec: Vectors, m03, rng: np.random.Generator, n_rep: int, nir: dict | None) -> tuple[dict, dict]:
    P = PAIRS[pair]
    df, ctl = I["df"], I["ctl"]
    R = build_refs(df, ctl, vec, I["ak_ctl"], P["far"], (P["xcol"], P["ycol"]), P["xcol"])
    S = pair_sample(df, pair)
    g_top = poisson_term(df, P["top"])
    res: dict = {
        "label": P["label"], "bands": {"top": P["top"], "shared": P["shared"], "far": P["far"]},
        "selection": f"clean point sources, S/N >= 10 in {P['shared']} and {P['far']}, {P['shared']}-{P['far']} in "
                     f"[{P['window'][0]}, {P['window'][1]}]; {P['top']} only needs coverage and an intact aperture core",
        "reference_populations": {
            "matching": f"intrinsic colours taken at the dereddened {P['far']} magnitude, A_{P['far']}/E({P['shared']}-{P['far']}) = {R['ratio']:.3f}",
            "field": {**R["meta"].get("field", {}), **(R["field"].summary() if R["field"] is not None else {})},
            "member": {**R["meta"].get("member", {}), **(R["member"].summary() if R["member"] is not None else {})}},
        "noise_model": {f"{P['top']}_poisson_term_nJy": g_top},
        "strata": {},
    }
    diag: dict = {}
    for st in STRATA:
        nir_slope = None
        if nir is not None:
            nir_slope = nir["strata"].get(st, {}).get("likelihood_estimators", {}).get(PRIMARY, {}).get("slope")
        rec, dg = fit_stratum(pair, st, subset(S, stratum_mask(S, st)), R, vec, m03, rng, g_top, n_rep, nir_slope)
        res["strata"][st] = rec
        diag.update(dg)
    # complements, raw fits only: is the slope in the eastern skycells different from the rest?
    refs = {"field": R["field"], "member": R["member"], "ratio": R["ratio"]}
    comp = {}
    if R["member"] is not None:
        for a, b in (("east", "not_east"), ("zone_good", "zone_not_good")):
            ra = res["strata"][a].get("likelihood_estimators", {}).get(PRIMARY)
            Sb = pick(subset(S, stratum_mask(S, b)), "members", pair)
            rb = _fmt(run_like(Sb, refs, pair, "member", False, True)) if len(Sb["xc"]) >= 12 else {"slope": np.nan, "n": int(len(Sb["xc"]))}
            rec = {b: rb}
            if ra is not None and np.isfinite(ra.get("lo68", np.nan)) and np.isfinite(rb.get("lo68", np.nan)):
                sig = np.hypot(0.5 * (ra["hi68"] - ra["lo68"]), 0.5 * (rb["hi68"] - rb["lo68"]))
                rec.update({"difference": ra["slope"] - rb["slope"], "difference_sigma": (ra["slope"] - rb["slope"]) / max(sig, 1e-9)})
            comp[f"{a}_vs_{b}"] = rec
    res["complement_tests_raw_primary"] = comp
    # diagnostics for the figure
    snr = S["f_top"] / S["sf_top"]
    diag.update({f"xc_{pair}": S["xc"], f"yc_{pair}": S["yc"], f"member_{pair}": S["member"], f"snr_top_{pair}": snr,
                 f"ylim3_{pair}": ZP_AB - 2.5 * np.log10(3.0 * S["sf_top"]) - S["m_sh"], f"east_{pair}": S["east"],
                 f"zgood_{pair}": S["zgood"], f"tile_{pair}": S["tile"],
                 f"field_x_{pair}": R["field"].c[:, 0] if R["field"] is not None else np.array([]),
                 f"field_y_{pair}": R["field"].c[:, 1] if R["field"] is not None else np.array([])})
    if R["member"] is not None:
        diag[f"member_ref_x_{pair}"], diag[f"member_ref_y_{pair}"] = R["member"].c[:, 0], R["member"].c[:, 1]
        if isinstance(R["member"], IsoReference):
            mg = np.linspace(12.5, 17.5, 50)
            mu, _ = R["member"].stats(mg)
            diag[f"iso_x_{pair}"], diag[f"iso_y_{pair}"] = mu[:, 0], mu[:, 1]
    return res, diag


def spectroscopic_ratios(df: pd.DataFrame, vec: Vectors, rng: np.random.Generator) -> dict:
    """Teff-controlled colour-excess ratios of the spectroscopic members, per colour pair and stratum."""
    out: dict = {"method": "both colours regressed on a quadratic in log Teff plus the literature A_V; the ratio of the two A_V "
                           "coefficients is the colour-excess ratio (instrumental-variable estimate), bootstrap intervals"}
    for pair, P in PAIRS.items():
        sel = (clean_stars(df) & band_ok(df, P["top"], 10) & band_ok(df, P["shared"], 10) & band_ok(df, P["far"], 10)
               & df["logT_lit"].notna() & df["av_lit"].notna() & (df["mag_F158"] < MEMBER_CAL_MAX["F158"])
               & (df[P["xcol"]] >= P["window"][0]) & (df[P["xcol"]] <= P["window"][1]))
        rec: dict = {"label": P["label"]}
        for st, m in (("all", pd.Series(True, index=df.index)), ("east", df["tile"].isin(EAST_TILES)), ("zone_good", zone_good(df, pair_bands(pair)))):
            sp = df[sel & m]
            r: dict = {"n": int(len(sp))}
            if len(sp) >= 20:
                r = spec_excess_ratio(sp, P["xcol"], P["ycol"], rng, deg=2, n_boot=800)
                r["av_lit_p5_p50_p95"] = pct(sp["av_lit"], [5, 50, 95])
                for deg in (1, 3):
                    q = spec_excess_ratio(sp, P["xcol"], P["ycol"], rng, deg=deg, n_boot=200)
                    r[f"iv_deg{deg}"] = q.get("iv", {}).get("slope")
                if "iv" in r:
                    iv = r["iv"]
                    r["rv"] = {law: slope_to_rv(vec, law, P["law"], iv["slope"], iv["p16"], iv["p84"], iv["p2.5"], iv["p97.5"]) for law in LAW_RANGES}
            else:
                r["note"] = "fewer than 20 spectroscopic members: no fit"
            rec[st] = r
        out[pair] = rec
        a = rec["all"]
        if "iv" in a:
            print(f"[slope] spectroscopic IV {pair}: {a['iv']['slope']:.3f} [{a['iv']['p16']:.2f}, {a['iv']['p84']:.2f}] (N={a['n']}); "
                  f"east N={rec['east']['n']}, zone_good N={rec['zone_good']['n']}", flush=True)
    return out


def control_null_test(ctl: pd.DataFrame, m03, rng: np.random.Generator) -> dict:
    """What the estimators return in a field with no reddening sequence. Reference = east control
    tiles, test sample = west control tiles (neither dereddened: both carry the same small column)."""
    out: dict = {}
    for pair in ("kfree", "f213"):
        P = PAIRS[pair]
        rec: dict = {"label": P["label"]}
        sel = (clean_stars(ctl) & band_ok(ctl, P["top"], 10) & band_ok(ctl, P["shared"], 10) & band_ok(ctl, P["far"], 10)
               & (ctl[P["xcol"]] >= P["window"][0]) & (ctl[P["xcol"]] <= P["window"][1])
               & (ctl[P["ycol"]] >= P["ywin"][0]) & (ctl[P["ycol"]] <= P["ywin"][1]))
        d = ctl[sel]
        cl = classical_slopes(d[P["xcol"]].to_numpy(float), d[P["ycol"]].to_numpy(float))
        paper = m03.robust_linear_slope_bootstrap(d[P["xcol"]].to_numpy(float), d[P["ycol"]].to_numpy(float))
        rec["published_selection_on_control_field"] = {**cl, "paper_clipped_rma": paper["slope"], "paper_clipped_rma_err": paper.get("slope_err"),
                                                       "note": "slopes of the intrinsic field-star locus; there is no reddening sequence in this field"}
        bright = d[d["mag_F106"] < 21.5]
        rec["published_selection_on_control_field_F106_lt_21p5"] = classical_slopes(bright[P["xcol"]].to_numpy(float), bright[P["ycol"]].to_numpy(float))
        if "field" in ctl.columns:
            east, west = ctl[ctl["field"] == "east"], ctl[ctl["field"] == "west"]
            cols = (P["xcol"], P["ycol"])
            s2 = clean_stars(east) & (east["mag_F106"] < 21.5)
            for b in pair_bands(pair):
                s2 &= band_ok(east, b, 10 if b == "F062" else 20)
            q = east[s2]
            mc = meas_cov({b: q[f"mag_err_{b}"].to_numpy(float) for b in bands_of(cols)}, cols)
            ref_e = Reference("field_raw", P["far"], cols, q[f"mag_{P['far']}"].to_numpy(float), q[list(cols)].to_numpy(float), mc,
                              "east control tiles, not dereddened")
            W = pair_sample(west[west["mag_F106"] < 21.5], pair)
            refs_e = {"field": ref_e, "member": None, "ratio": 1.0}
            mu, cov, _ = ref_e.matched(W["m_far"], W["xc"], P["xcol"], 1.0)
            dx = W["xc"] - mu[:, 0]
            vmeas = cov[:, 0, 0] + W["e_sh"] ** 2 + W["e_far"] ** 2
            excess = float(np.var(dx) - np.mean(vmeas))
            boots = []
            for _ in range(300):
                j = rng.integers(0, len(dx), len(dx))
                boots.append(np.var(dx[j]) - np.mean(vmeas[j]))
            free = run_like(W, refs_e, pair, "field", False, True)
            rec["east_reference_west_test"] = {
                "n_reference": int(ref_e.n), "n_test": int(len(dx)),
                "mean_colour_excess_x": float(np.mean(dx)), "mean_colour_excess_y": float(np.nanmean(W["yc"] - mu[:, 1])),
                "reddening_variance_x_mag2": excess, "reddening_variance_x_boot_sd": float(np.std(boots)),
                "reddening_variance_significance": float(excess / max(np.std(boots), 1e-9)),
                "free_intercept_likelihood_slope": _fmt(free),
                "note": "a reddening sequence needs positive reddening variance; without one the slope of the likelihood fit is the slope of the residual intrinsic locus and has no dust meaning",
            }
        out[pair] = rec
    return out


def rv_conclusion(pairs: dict, spec: dict, vec: Vectors) -> dict:
    """Plain statements about R_V derived from the numbers above."""
    out: dict = {"model_slopes": {}}
    for pair in ("kfree", "f213", "nir"):
        which = PAIRS[pair]["law"]
        out["model_slopes"][pair] = {law: {"Rv3.1": vec.slopes(law, 3.1)[which], "Rv5.5": vec.slopes(law, 5.5)[which],
                                           "band_Rv3.1": [float(vec.slope_band(law, which)["lo"][np.argmin(np.abs(vec.rv_grid(law) - 3.1))]),
                                                          float(vec.slope_band(law, which)["hi"][np.argmin(np.abs(vec.rv_grid(law) - 3.1))])],
                                           "band_Rv5.5": [float(vec.slope_band(law, which)["lo"][np.argmin(np.abs(vec.rv_grid(law) - 5.5))]),
                                                          float(vec.slope_band(law, which)["hi"][np.argmin(np.abs(vec.rv_grid(law) - 5.5))])]}
                                     for law in LAW_RANGES}
    table = {}
    for pair in ("kfree", "f213", "nir"):
        for st in STRATA:
            rec = pairs[pair]["strata"].get(st, {})
            fin = rec.get("final", {})
            if fin.get("debiased") is None:
                table[f"{pair}/{st}"] = {"debiased": None, "members": rec.get("members"), "note": rec.get("note") or fin.get("note")}
                continue
            row = {"debiased": fin["debiased"], "lo68": fin["lo68"], "hi68": fin["hi68"], "lo95": fin["lo95"], "hi95": fin["hi95"],
                   "members": rec.get("members"), "members_top_band_snr_ge_5": rec.get("members_top_band_snr_ge_5")}
            for law in LAW_RANGES:
                r = rec["rv"][law]
                row[law] = {"rv_allowed_68": r["rv_allowed_68"], "rv_allowed_95": r["rv_allowed_95"],
                            "Rv3.1_inside_95": r["Rv3.1_inside_95"], "Rv5.5_inside_95": r["Rv5.5_inside_95"],
                            "distinguishes_3.1_from_5.5_at_95": bool(r["Rv3.1_inside_95"] != r["Rv5.5_inside_95"]),
                            "no_solution_95": bool(not r["rv_allowed_95"]), "touches_edge_95": r["allowed_95_touches_edge_of_law"]}
            table[f"{pair}/{st}"] = row
    out["photometric_members"] = table
    stab = {}
    for pair in ("kfree", "f213", "nir"):
        f_all = pairs[pair]["strata"]["all"].get("final", {})
        for st in ("east", "zone_good"):
            f_st = pairs[pair]["strata"][st].get("final", {})
            if f_all.get("debiased") is not None and f_st.get("debiased") is not None:
                d = f_st["debiased"] - f_all["debiased"]
                stab[f"{pair}/{st}_minus_all"] = {"difference": d, "sigma_of_stratum": f_st["total_hi"] if d < 0 else f_st["total_lo"],
                                                  "difference_in_sigma_of_stratum": d / max(f_st["total_hi"] if d < 0 else f_st["total_lo"], 1e-9)}
            else:
                stab[f"{pair}/{st}_minus_all"] = {"difference": None, "note": "no debiased slope in the stratum (too few members)"}
    out["strata_consistency"] = stab
    out["spectroscopic_members"] = {f"{pair}/{st}": ({"iv": spec[pair][st]["iv"], "n": spec[pair][st]["n"],
                                                       **{law: {k: spec[pair][st]["rv"][law][k] for k in ("rv_allowed_68", "rv_allowed_95", "Rv3.1_inside_95", "Rv5.5_inside_95")}
                                                          for law in LAW_RANGES}} if "iv" in spec[pair][st] else {"n": spec[pair][st]["n"]})
                                    for pair in ("kfree", "f213", "nir") for st in STRATA}
    return out


def stage_slope(n_rep: int = 16, vectors: dict | None = None) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    vec = Vectors()
    I = load_inputs()
    df, ctl = I["df"], I["ctl"]
    m03 = _load_module("03_extinction_and_rv.py", "phase03")
    out: dict = {
        "description": "Reddening slopes and their translation to R_V (Phase 13). Primary: E(F062-F106)/E(F106-F158), which uses "
                       "no F213 photometry; E(F062-F106)/E(F106-F213) (the published ratio) and E(F106-F158)/E(F158-F213) are given "
                       "for continuity and are affected by the F213 coadd misalignment outside the eastern skycells.",
        "strata": STRATA_DEF,
        "coadd_integrity": integrity_summary(df),
        "member_definition": "COUP X-ray source, Gaia DR3 ONC member, or literature spectral type / A_V (brightness-guarded match)",
        "literature_match_guard": df.attrs.get("lit_guard"),
        "reddening_vectors": vectors if vectors is not None else stage_vectors(),
        "estimator_definitions": {
            "censored": "selection on the two redder bands only; the top band enters as a magnitude above S/N 5 and as a Gaussian flux measurement (including negative fluxes) below, so nothing is truncated in the dependent variable",
            "detections": "same likelihood restricted to top-band S/N >= 5 (>= 10 for the published-like selection): full covariance and intrinsic scatter, but truncated",
            "free / anchored": "zero-point offset of the reference locus fitted / fixed to zero",
            "member / field / class": "reference population for the intrinsic colours (class = member reference for known members, field reference otherwise)",
            "intervals": "profile likelihood, 2 Delta lnL = 1 (68%) and 3.84 (95%)",
            "likelihood": "per star, residual z = (y - mu_y) - s (x - mu_x) with variance Syy - 2 s Sxy + s^2 Sxx (intrinsic covariance of the reference at the matched magnitude) + (1+s)^2 e_shared^2 + s^2 e_far^2 (shared-band covariance) + extra scatter; outlier mixture uniform in y",
            "forward_simulation": "conditional on the real sample: observed shared-band magnitude, (shared - far) colour, class and per-band noise are kept; intrinsic colours are resampled from real reference stars of matching dereddened magnitude; top band = shared + y0 + s_true * E; fresh noise in all three bands; the real cuts are re-applied; est = alpha + beta * true is inverted to debias",
        },
    }
    pairs: dict = {}
    diag: dict = {}
    for pair in ("nir", "kfree", "f213"):
        pairs[pair], dg = slope_for_pair(pair, I, vec, m03, rng, n_rep, pairs.get("nir") if pair == "f213" else None)
        diag.update(dg)
    out["pairs"] = {k: pairs[k] for k in ("kfree", "f213", "nir")}
    out["spectroscopic_excess_ratio"] = spectroscopic_ratios(df, vec, rng)
    out["rv_conclusion"] = rv_conclusion(pairs, out["spectroscopic_excess_ratio"], vec)
    out["control_field_null_test"] = control_null_test(ctl, m03, rng) if ctl is not None else {"note": "control catalogue absent"}
    p3 = TABLE_DIR / "phase3_extinction_rv_summary.json"
    if p3.exists():
        out["published_values"] = json.loads(p3.read_text()).get("rv_grain_growth_test")
    out["notes"] = {
        "aperture_corrections": "the science-field aperture corrections are biased (control-derived encircled energy: published magnitudes too faint by 0.064/0.113/0.129/0.113/0.112 mag in F062/F106/F146/F158/F213); the control catalogue was built with the same frozen calibration, so colours of the two fields are on one system; a constant colour shift (-0.05 mag in F062-F106, <= 0.02 mag in the NIR) moves zero points, which the free-offset fits absorb, and leaves slopes unchanged",
        "curvature": "slopes are chords from zero reddening; the filter-integrated vector flattens by ~6% between A_V = 0.5 and 10 (G23, R_V 3.1), which is inside the model band used for R_V",
        "f213": "F213 coadds of the two western skycells (and parts of the central ones) are internally misaligned (Phase 11); every ratio that uses F213 is therefore given per stratum and should be read in the east / zone_good strata",
    }
    out["runtime_sec"] = round(time.time() - t0, 1)
    np.savez_compressed(EXT_DIR / "slope_diagnostics.npz", **diag)
    (TABLE_DIR / "phase13_reddening_slope.json").write_text(json.dumps(jround(out), indent=1))
    return out


# --------------------------------------------------------------------------------------------
# Stage: full-covariance NICER
# --------------------------------------------------------------------------------------------
NICER_COLS = ("y", "h", "k")                 # adjacent colours F062-F106, F106-F158, F158-F213
NICER_USE = (False, True, True)              # young and field stars differ by 1.4-3.4 mag in F062-F106, so it is left out
NICER_SHARE_BRIGHT = (17.0, 0.95)            # F213 and share of cluster members among brighter point sources; fainter: script 09
NICER_FULL_MAP = EXT_DIR / "nicer_fullcov_map.npz"
NICER_FULL_CAT = EXT_DIR / "nicer_fullcov.parquet"
N_BOOT_MAP = 200


class FixedReference:
    """One intrinsic colour vector and covariance for every source (the published choice)."""

    def __init__(self, c0: np.ndarray, cov: np.ndarray) -> None:
        self.c0, self.cov = np.asarray(c0, float), np.asarray(cov, float)

    def stats(self, m0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.repeat(self.c0[None], len(m0), axis=0), np.repeat(self.cov[None], len(m0), axis=0)


def nicer_estimate(df: pd.DataFrame, refs: dict, member: np.ndarray, kk: dict, use_cols=NICER_USE, n_iter: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum-variance A_V of every source from adjacent colours with the full covariance (intrinsic covariance
    of the reference + errors of shared bands, which are anticorrelated between adjacent colours).

    ``member`` selects the reference: young stars (True) or field stars (False).  Both depend on the dereddened
    F213 magnitude, which is iterated.  Band-quality rules as in script 03; F158-F213 is not used for flagged
    K-excess sources."""
    n, k = len(df), colour_vector(kk, NICER_COLS)
    ok = {b: (band_ok(df, b, 5) & np.isfinite(df[f"mag_{b}"])).to_numpy() for b in ("F062", "F106", "F158", "F213")}
    use = np.column_stack([ok["F062"] & ok["F106"], ok["F106"] & ok["F158"], ok["F158"] & ok["F213"] & ~_bool(df["is_ir_excess_yso"]).to_numpy()]) & np.array(use_cols)
    col = df[list(NICER_COLS)].to_numpy(float)
    cm = meas_cov({b: np.where(ok[b], df[f"mag_err_{b}"].to_numpy(float), 0.0) for b in ok}, NICER_COLS)
    nc = use.sum(axis=1)
    m = df["mag_F213"].to_numpy(float)
    m = np.where(np.isfinite(m), m, df["mag_F158"].to_numpy(float))
    av, err = np.full(n, 2.0), np.full(n, np.nan)
    mu, cov = np.empty((n, 3)), np.empty((n, 3, 3))
    for it in range(n_iter):
        m0 = m - kk["F213"] * np.clip(av, 0.0, None)
        for flag, key in ((True, "member"), (False, "field")):
            s = member == flag
            if s.any():
                mu[s], cov[s] = refs[key].stats(np.nan_to_num(m0[s], nan=20.0))
        new = np.full(n, np.nan)
        for i in np.where(nc > 0)[0]:
            u = use[i]
            w = np.linalg.solve(cov[i][np.ix_(u, u)] + cm[i][np.ix_(u, u)], k[u])
            den = float(k[u] @ w)
            new[i], err[i] = float(w @ (col[i][u] - mu[i][u])) / den, 1.0 / np.sqrt(den)
        av = new if it == n_iter - 1 else np.where(np.isfinite(new), 0.5 * (av + new), av)
    return av, err, nc


def member_share(df: pd.DataFrame) -> np.ndarray:
    """Probability that a point source belongs to the cluster: one for known members, otherwise the share of point
    sources in excess of the background at its F213 magnitude (script 09)."""
    ex = json.loads((TABLE_DIR / "phase9_contamination_summary.json").read_text())["point_source_excess_by_magnitude"]
    x = [NICER_SHARE_BRIGHT[0]] + [0.5 * sum(e["mag"]) for e in ex]
    y = [NICER_SHARE_BRIGHT[1]] + [float(np.clip(e["excess"] / e["observed"], 0.0, 1.0)) for e in ex]
    p = np.interp(df["mag_F213"].fillna(99.0).to_numpy(float), x, y)
    return np.where(_bool(df["is_member"]).to_numpy(), 1.0, p)


def nicer_mixture(df: pd.DataFrame, refs: dict, kk: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A_V for the colours of young stars and of field stars, averaged with the probability of membership.  The error
    contains the difference between the two."""
    p = member_share(df)
    ay, ey, nc = nicer_estimate(df, refs, np.ones(len(df), bool), kk)
    af, ef, _ = nicer_estimate(df, refs, np.zeros(len(df), bool), kk)
    av = p * ay + (1.0 - p) * af
    return av, np.sqrt(p * (ey ** 2 + (ay - av) ** 2) + (1.0 - p) * (ef ** 2 + (af - av) ** 2)), nc, p


def stage_nicer() -> dict:
    """Per-source A_V with the full covariance, and the map with a bootstrap sampling error."""
    t0 = time.time()
    vec, I = Vectors(), load_inputs()
    df, ctl, ak_ctl = I["df"], I["ctl"], I["ak_ctl"]
    m03 = _load_module("03_extinction_and_rv.py", "phase03")
    pub = json.loads((TABLE_DIR / "phase3_extinction_rv_summary.json").read_text())["nicer_av_stats"]
    kk = vec.k("G23", 5.5)
    refs = build_refs(df, ctl, vec, ak_ctl, "F213", NICER_COLS, NICER_COLS[0])
    c0_pub = np.array([pub["intrinsic_c0_AB"][q] for q in ("F062-F106", "F106-F158", "F158-F213")], float)
    published = FixedReference(c0_pub, np.diag(np.array([0.45, 0.16, 0.10]) ** 2))
    fixed = {"member": published, "field": published}
    av, err, nc, share = nicer_mixture(df, refs, kk)
    everyone = np.ones(len(df), bool)
    av_p, err_p, _ = nicer_estimate(df, fixed, everyone, kk, use_cols=(True, True, True), n_iter=1)      # published reference, shared-band covariance added
    av_3, err_3, _ = nicer_estimate(df, refs, ~everyone, kk, use_cols=(True, True, True))
    ver = zone_good(df, ("F106", "F158", "F213")).to_numpy()
    df["av_full"], df["av_full_err"], df["av_field3"], df["av_field3_err"], df["nicer_verified"] = av, err, av_3, err_3, ver
    df["nicer_calibrator"] = df["source_id"].isin(refs["meta"]["member"]["calibrator_source_ids"])
    old, olde = df["av_nicer"].to_numpy(float), df["av_nicer_err"].to_numpy(float)
    both = np.isfinite(av) & np.isfinite(old) & _bool(df["av_map_tracer"]).to_numpy()

    def cmp(m: np.ndarray, a: np.ndarray, e: np.ndarray) -> dict:
        return {"n": int(m.sum()), "median_difference": float(np.median(a[m] - old[m])), "robust_sd_difference": mad_sd(a[m] - old[m]),
                "median_error_published": float(np.median(olde[m])), "median_error_full_covariance": float(np.median(e[m]))}

    # null test: control-field stars with their small known column
    nobody = np.zeros(len(ctl), bool)
    a_c, e_c, _ = nicer_estimate(ctl, refs, nobody, kk)
    a_cp, _, _ = nicer_estimate(ctl, fixed, nobody, kk, use_cols=(True, True, True), n_iter=1)
    s = (clean_stars(ctl) & np.isfinite(a_c) & (e_c < 3)).to_numpy()
    col_av = ak_ctl / vec.ak_over_av("G23", 5.5)
    grid = np.array([14.0, 16.0, 18.0, 20.0, 22.0])

    def locus(r) -> dict:
        mu, cv = r.stats(grid)
        return {"n": int(r.n), "dereddened_F213": grid, "colours_F062-F106_F106-F158_F158-F213": mu, "intrinsic_sd": np.sqrt(np.array([np.diag(c) for c in cv])),
                "correlation_F106-F158_F158-F213": cv[:, 1, 2] / np.sqrt(cv[:, 1, 1] * cv[:, 2, 2])}

    out = {
        "reference": {"colours_used": ["F106-F158", "F158-F213"], "member_share_at_F213_17_19_20_21_22": [float(v) for v in member_share(pd.DataFrame({"mag_F213": [17.0, 19.0, 20.0, 21.0, 22.0], "is_member": False}))], "mean_member_share_of_tracers": float(share[both].mean()),
                      "young_stars": locus(refs["member"]) | {"isochrone": refs["member"].iso_label}, "field_stars": locus(refs["field"]),
                      "c0_published": c0_pub, "k_per_AV_real_passbands": colour_vector(kk, NICER_COLS)},
        "per_source": {"published_reference_with_shared_band_covariance_minus_published": cmp(both & np.isfinite(av_p), av_p, err_p), "full_minus_published_all": cmp(both, av, err),
                       "full_minus_published_verified": cmp(both & ver, av, err)},
        "control_null_test": {"n": int(s.sum()), "median_AV_full": float(np.median(a_c[s])), "median_AV_published_zero_point": float(np.nanmedian(a_cp[s])), "median_AV_column": float(np.median(col_av[s])),
                              "robust_sd_AV_full": mad_sd(a_c[s]), "median_error": float(np.median(e_c[s]))},
    }
    # maps: same builder and grid as the published map, tracers restricted to verified photometry, bootstrap over tracers
    tr = clean_stars(df).to_numpy() & ver & np.isfinite(av) & (av > -3) & (av < 45) & (err < 4.5)
    g = df.copy()
    g["av_map_tracer"], g["av_nicer"], g["av_nicer_err"] = tr, av, err
    with np.errstate(all="ignore"):
        new = m03.build_2d_nicer_map(g)
        paper = np.load(PAPER_MAP_PATH)
        rng = np.random.default_rng(SEED)
        idx = np.where(tr)[0]
        keep = g[~tr]
        boots = []
        for _ in range(N_BOOT_MAP):
            boots.append(m03.build_2d_nicer_map(pd.concat([keep, g.iloc[rng.choice(idx, len(idx))]]))["av_2d"])
        sd = np.nanstd(np.array(boots), axis=0)
    d = new["av_2d"] - paper["av_2d"]
    fin = np.isfinite(d)
    rel = sd / np.maximum(new["av_2d"], 1.0)
    out["map"] = {"n_tracers_published": int(_bool(df["av_map_tracer"]).sum()), "n_tracers_verified": int(tr.sum()),
                  "published": {"median": float(np.nanmedian(paper["av_2d"])), "p90": float(np.nanpercentile(paper["av_2d"], 90)), "max": float(np.nanmax(paper["av_2d"])), "median_fwhm_arcsec": float(np.nanmedian(paper["fwhm_2d"]))},
                  "full_covariance": {"median": float(np.nanmedian(new["av_2d"])), "p90": float(np.nanpercentile(new["av_2d"], 90)), "max": float(np.nanmax(new["av_2d"])), "median_fwhm_arcsec": float(np.nanmedian(new["fwhm_2d"][np.isfinite(new["av_2d"])]))},
                  "difference_median": float(np.median(d[fin])), "difference_robust_sd": mad_sd(d[fin]),
                  "bootstrap_sd_median": float(np.nanmedian(sd[np.isfinite(new["av_2d"])])), "published_formal_error_median": float(np.nanmedian(paper["err_2d"])),
                  "fraction_of_pixels_with_bootstrap_sd_above_30pct": float(np.mean(rel[np.isfinite(rel)] > 0.3)),
                  "fraction_of_pixels_without_verified_tracers_within_45arcsec": float(1.0 - np.isfinite(new["av_2d"]).sum() / max(np.isfinite(paper["av_2d"]).sum(), 1))}
    np.savez_compressed(NICER_FULL_MAP, **{q: new[q] for q in ("ra_grid", "dec_grid", "av_2d", "err_2d", "fwhm_2d")}, boot_sd_2d=sd)
    df[["source_id", "av_full", "av_full_err", "av_field3", "av_field3_err", "nicer_verified", "nicer_calibrator"]].assign(av_n_colors=nc, map_tracer=tr).to_parquet(NICER_FULL_CAT, index=False)
    out["runtime_sec"] = round(time.time() - t0, 1)
    print("[nicer]", json.dumps(jround({q: out[q] for q in ("per_source", "control_null_test", "map")})), flush=True)
    return out


# --------------------------------------------------------------------------------------------
# Stage: validation against independent extinctions and total columns
# --------------------------------------------------------------------------------------------
def stage_validate() -> dict:
    """Independent extinctions of individual stars, and where single stars lie relative to the maps (W5)."""
    from scipy.ndimage import map_coordinates

    import reanalysis_columns as rc
    df = load_inputs()["df"].merge(pd.read_parquet(NICER_FULL_CAT), on="source_id", how="left")
    ks55 = Vectors().ak_over_av("G23", 5.5)
    clean = clean_stars(df).to_numpy() & ~df["nicer_calibrator"].fillna(False).to_numpy(bool)
    out: dict = {"independent_extinctions": {}, "note": "stars that calibrate the young-star colours are left out"}
    estimates = (("published", "av_nicer", "av_nicer_err"), ("full_covariance", "av_full", "av_full_err"), ("field_colours_three_colours", "av_field3", "av_field3_err"))
    common = np.logical_and.reduce([np.isfinite(df[c].to_numpy(float)) for _, c, _ in estimates])
    for tag, ref, desc in (("luhman2024_nirspec", df["ak_l24"] / ks55, "JWST/NIRSpec A_K of brown dwarfs, as A_V = A_K / %.3f" % ks55),
                           ("spectroscopic_optical", df["av_lit"], "Da Rio+2012/2010, Hillenbrand 1997, Fang+2021 A_V (brightness-guarded)")):
        for name, col, ecol in estimates:
            for sub, m in (("all", np.ones(len(df), bool)), ("same stars", common), ("verified, same stars", common & df["nicer_verified"].fillna(False).to_numpy(bool))):
                s = clean & m & np.isfinite(ref.to_numpy(float)) & np.isfinite(df[col].to_numpy(float))
                if s.sum() < 5:
                    out["independent_extinctions"][f"{tag} | {name} | {sub}"] = {"n": int(s.sum())}
                    continue
                x, y = ref.to_numpy(float)[s], df[col].to_numpy(float)[s]
                out["independent_extinctions"][f"{tag} | {name} | {sub}"] = {
                    "reference": desc, "n": int(s.sum()), "median_offset": float(np.median(y - x)), "robust_sd": mad_sd(y - x), "median_error": float(np.median(df[ecol].to_numpy(float)[s])),
                    "pearson_r": float(np.corrcoef(x, y)[0, 1]), "reference_range": [float(x.min()), float(x.max())]}
    maps = {"published": (np.load(PAPER_MAP_PATH), "av_nicer", "av_nicer_err", _bool(df["av_map_tracer"]).to_numpy()),
            "full_covariance": (np.load(NICER_FULL_MAP), "av_full", "av_full_err", df["map_tracer"].fillna(False).to_numpy(bool))}
    out["single_stars_versus_map"] = {}
    for name, (z, col, ecol, tr) in maps.items():
        ix = np.interp(df["ra"], z["ra_grid"], np.arange(len(z["ra_grid"])))
        iy = np.interp(df["dec"], z["dec_grid"], np.arange(len(z["dec_grid"])))
        mv = map_coordinates(np.nan_to_num(z["av_2d"], nan=np.nanmedian(z["av_2d"])), [iy, ix], order=1, mode="nearest")
        a, e = df[col].to_numpy(float), df[ecol].to_numpy(float)
        dlt = (a - mv)[tr]
        out["single_stars_versus_map"][name] = {"n": int(tr.sum()), "median": float(np.median(dlt)), "robust_sd": mad_sd(dlt), "p5_p95": pct(dlt, [5, 95]),
                                                "fraction_above_map": float((dlt > 0).mean()), "fraction_above_map_by_2_sigma": float((dlt > 2 * e[tr]).mean()),
                                                "fraction_above_map_plus_1p5": float((dlt > 1.5).mean())}
    cm = rc.ColumnMaps()
    out["columns"] = {}
    tr = maps["published"][3]
    for model in ("L14", "S11"):
        c = cm.a_ks(model, df["ra"].to_numpy(), df["dec"].to_numpy()) / cm.k_ks_rv55
        s = tr & np.isfinite(c)
        out["columns"][model] = {"median_total_column_AV_at_tracers": float(np.median(c[s])), "fraction_of_tracers_above_column": float((df["av_nicer"].to_numpy(float)[s] > c[s]).mean()),
                                 "median_tracer_over_column": float(np.median(df["av_nicer"].to_numpy(float)[s] / c[s]))}
    print("[validate]", json.dumps(jround(out)), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="fetch,slope,nicer,validate")
    ap.add_argument("--n-rep", type=int, default=24, help="mock catalogues per input slope and scenario")
    args = ap.parse_args()
    stages = args.stages.split(",")
    ensure_dirs()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    if "fetch" in stages:
        stage_fetch()
    if "slope" in stages:
        stage_slope(n_rep=args.n_rep)
    path = TABLE_DIR / "phase13_nicer_validation.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if "nicer" in stages:
        res["nicer"] = stage_nicer()
    if "validate" in stages:
        res["validation"] = stage_validate()
    path.write_text(json.dumps(jround(res), indent=1))


if __name__ == "__main__":
    main()
