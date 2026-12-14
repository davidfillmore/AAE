"""Shared configuration for the Carina Nebula Complex / Gum 31 (NGC 3324 / PID 1059) 8-band study."""
from pathlib import Path
import glob
import os

# External archive paths (configurable via ROMAN_CARINA_ARCHIVE; never committed to Git)
ARCHIVE_BASE = Path(
    os.environ.get(
        "ROMAN_CARINA_ARCHIVE",
        "$ROMAN_ARCHIVE/2026-12-07_First_Images/01_Carina_Nebula_Complex",
    )
)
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

# Contiguous 2x2 core skycell grid (100% coverage in all 8 WFI bands!)
TILES = [
    "160m57x55y30",  # SE: NGC 3324 Cluster (HD 92206) + Gum 31 H II Cavity + E Cosmic Cliffs
    "160m57x55y31",  # NE: North Ionization Wall & Molecular Ridge
    "160m57x56y30",  # SW: JWST Cosmic Cliffs Core + West Molecular Cloud
    "160m57x56y31",  # NW: NW Molecular Wall & Deep Dust Pillars
]

TILE_LABELS = {
    "160m57x55y30": "SE: NGC 3324 / Gum 31 Cavity",
    "160m57x55y31": "NE: North Ionization Wall",
    "160m57x56y30": "SW: Cosmic Cliffs Core",
    "160m57x56y31": "NW: Deep Dust Pillars",
}

# ALL 8 Roman WFI imaging bands!
FILTERS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
NARROW_7_FILTERS = ["F062", "F087", "F106", "F129", "F158", "F184", "F213"]

# Effective pivot wavelengths (microns) for all 8 Roman WFI filters
FILTER_WAVE_UM = {
    "F062": 0.620,
    "F087": 0.869,
    "F106": 1.060,
    "F129": 1.293,
    "F146": 1.464,
    "F158": 1.577,
    "F184": 1.842,
    "F213": 2.125,
}

# Approximate filter passband edges (microns) for synthetic extinction integration
FILTER_BAND_UM = {
    "F062": (0.480, 0.760),
    "F087": (0.760, 0.977),
    "F106": (0.927, 1.192),
    "F129": (1.131, 1.454),
    "F146": (0.927, 2.000),
    "F158": (1.380, 1.774),
    "F184": (1.683, 2.000),
    "F213": (1.950, 2.300),
}

# Observational & astrophysical constants for NGC 3324 / Gum 31 (Carina Complex)
CARINA_EPOCH_YR = 2026.8096     # 2026-10-23
GAIA_DR3_EPOCH_YR = 2016.0
DISTANCE_PC = 2350.0            # Fiducial NGC 3324 / Carina distance (pc; Gaia DR3 ~2.30-2.38 kpc)
DIST_MOD = 11.8554              # 5*log10(2350) - 5
AB_ZP_NJY = 31.40               # m_AB = 31.40 - 2.5*log10(flux_nJy)
PIXEL_SCALE_ARCSEC = 0.05497    # L3 drizzled pixel scale
NJY_PER_MJYSR_PX = (PIXEL_SCALE_ARCSEC / 206264.806247) ** 2 * 1e15  # 71.003 nJy

# Core 2x2 footprint bounding box (with small padding for Gaia/VizieR queries)
FOOTPRINT_BBOX = {
    "ra_min": 159.06,
    "ra_max": 159.39,
    "dec_min": -58.69,
    "dec_max": -58.50,
}

# Iconic NGC 3324 / Gum 31 landmarks inside our 2x2 core grid (ICRS deg)
LANDMARKS = {
    "HD 92206 A/B (NGC 3324 Core)": (159.3420, -58.6240),
    "HD 92206 C (O6.5V)": (159.3545, -58.6246),
    "Gum 31 Cavity Center": (159.3200, -58.6400),
    "JWST Cosmic Cliffs Rim": (159.2250, -58.6180),
    "North Rim Pillar": (159.2550, -58.5550),
    "West Molecular Core": (159.1450, -58.6050),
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
