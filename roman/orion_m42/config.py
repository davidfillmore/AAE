"""Shared configuration for the Orion Nebula (M42 / PID 1083) stellar astrophysics study."""
from pathlib import Path
import glob
import os

# External archive paths (never committed to Git)
ARCHIVE_BASE = Path(os.environ.get("ROMAN_ORION_ARCHIVE", str(Path(__file__).resolve().parent / "data")))
SCIENCE_DIR = ARCHIVE_BASE / "Science_Data"
L3_DIR = SCIENCE_DIR / "L3_Core_Skycells"
L4_CAT_DIR = SCIENCE_DIR / "L4_Core_Catalogs"
L4_SEGM_DIR = SCIENCE_DIR / "L4_Core_Segmentation"
DERIVED_DIR = ARCHIVE_BASE / "Derived"

# Repository output paths (lightweight figures and summary CSV/JSON only)
STUDY_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = STUDY_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

# Core 3x2 skycell grid
TILES = [
    "083m06x39y56",
    "083m06x39y57",
    "083m06x40y56",
    "083m06x40y57",
    "083m06x41y56",
    "083m06x41y57",
]

TILE_LABELS = {
    "083m06x40y57": "Trapezium / BN-KL",
    "083m06x40y56": "Orion Bar PDR",
    "083m06x39y57": "Dark Bay / Main Chasm",
    "083m06x39y56": "SE Orion Bar",
    "083m06x41y57": "West Veil (N)",
    "083m06x41y56": "West Outskirts (SW)",
}

FILTERS = ["F062", "F106", "F146", "F158", "F213"]

# Effective pivot wavelengths (microns) for Roman WFI filters
FILTER_WAVE_UM = {
    "F062": 0.620,
    "F106": 1.060,
    "F146": 1.464,
    "F158": 1.577,
    "F213": 2.125,
}

# Approximate filter passband edges (microns) for synthetic extinction integration
FILTER_BAND_UM = {
    "F062": (0.480, 0.760),
    "F106": (0.927, 1.192),
    "F146": (0.927, 2.000),
    "F158": (1.380, 1.774),
    "F213": (1.950, 2.300),
}

# Observational & astrophysical constants
ORION_EPOCH_YR = 2026.7685      # 2026-10-08
GAIA_DR3_EPOCH_YR = 2016.0
DISTANCE_PC = 400.0             # Fiducial ONC distance (pc); literature ~390-430 pc
DIST_MOD = 8.0103               # 5*log10(400) - 5
AB_ZP_NJY = 31.40               # m_AB = 31.40 - 2.5*log10(flux_nJy)
PIXEL_SCALE_ARCSEC = 0.0550     # L3 drizzled pixel scale

# Footprint bounding box (with small padding for Gaia DR3 query)
FOOTPRINT_BBOX = {
    "ra_min": 83.68,
    "ra_max": 83.95,
    "dec_min": -5.50,
    "dec_max": -5.32,
}

# Famous Orion landmarks inside our 3x2 core grid (ICRS deg)
LANDMARKS = {
    "Trapezium (θ¹ Ori C)": (83.8186, -5.3897),
    "BN/KL Core (OMC-1)": (83.8090, -5.3750),
    "OMC-1S": (83.8083, -5.4050),
    "Orion Bar PDR": (83.8450, -5.4190),
    "θ² Ori A": (83.8454, -5.4161),
    "Dark Bay": (83.8600, -5.3850),
    "HH 202": (83.7960, -5.3830),
    "HH 203/204": (83.8480, -5.4240),
}


def ensure_dirs() -> None:
    for d in (DERIVED_DIR, OUTPUT_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_l3_path(tile: str, filt: str) -> Path:
    matches = sorted(glob.glob(str(L3_DIR / filt / f"*_{tile}_{filt.lower()}_coadd.asdf")))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 L3 coadd for {tile} {filt}, found {len(matches)}: {matches}")
    return Path(matches[0])


def get_l4_cat_path(tile: str, filt: str) -> Path:
    matches = sorted(glob.glob(str(L4_CAT_DIR / filt / f"*_{tile}_{filt.lower()}_cat.parquet")))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 L4 cat for {tile} {filt}, found {len(matches)}: {matches}")
    return Path(matches[0])


def get_l4_segm_path(tile: str, filt: str) -> Path:
    matches = sorted(glob.glob(str(L4_SEGM_DIR / filt / f"*_{tile}_{filt.lower()}_segm.asdf")))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 L4 segm for {tile} {filt}, found {len(matches)}: {matches}")
    return Path(matches[0])
