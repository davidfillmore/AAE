#!/usr/bin/env python3
"""Line-of-sight dust columns toward the Orion core and control skycells (review items W11, CR3, W8).

Three independent estimates of the column that a background source is seen through, all expressed as
K_s-band extinction so that they can be compared and fed to the contamination forward model (script 09):

``L14``    Lombardi et al. (2014, A&A 566, A45) Herschel+Planck 850 um optical depth, converted with their
           Orion A calibration A_K = 2640 tau_850.  36" resolution (5' outside the Herschel coverage).  Total
           dust column along the line of sight.  The authors state that the column is underestimated toward
           the Orion Nebula itself (line-of-sight temperature gradients, Herschel saturation at OMC-1).
``S11``    Scandariato et al. (2011, A&A 533, A38) map of the OMC-1 extinction derived from the reddening
           and counts of background stars (A_V on the Cardelli et al. 1989 scale, A_Ks = 0.118 A_V; 1.5'-5'
           resolution).  It is the column toward background stars that are actually detected, so it is
           weighted to the more transparent sightlines within a resolution element.  ``S11+ON`` adds their
           map of the foreground Orion Nebula extinction.
``NICER``  The stellar NICER A_V map of this study (script 03).  It is built from every detected star,
           including cluster members in front of the cloud, so it is a lower bound on the total column.

The external FITS files are fetched by ``13_reddening_slope_and_nicer_validation.py --stage fetch``; compact
cut-outs are cached next to them.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import DERIVED_DIR, FILTERS, REANALYSIS_DIR, TABLE_DIR  # noqa: E402

EXT_DIR = REANALYSIS_DIR / "extinction"
CACHE = EXT_DIR / "column_maps_cache.npz"
LOMBARDI_GAMMA_ORION_A = 2640.0     # mag; A_K = gamma * tau_850 (Lombardi et al. 2014, Sect. 3.4)
SCANDARIATO_AKS_PER_AV = 0.118      # Scandariato et al. 2011, Eq. 1 (Cardelli et al. 1989 curve)
KS_WAVE_UM = 2.159                  # 2MASS K_s isophotal wavelength
BOX = {"ra_min": 82.55, "ra_max": 84.95, "dec_min": -6.35, "dec_max": -4.55}    # core + control skycells
S11_BLOCK = 20                      # 0.303" -> 6.07" pixels (the map resolution is >= 1.5')
MODELS = ("L14", "S11", "S11+ON", "NICER")


def _block_mean(a: np.ndarray, n: int) -> np.ndarray:
    ny, nx = (a.shape[0] // n) * n, (a.shape[1] // n) * n
    b = a[:ny, :nx].reshape(ny // n, n, nx // n, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(b, axis=(1, 3))


def build_cache() -> None:
    """Cut the Lombardi cube to the Orion A box and block-average the Scandariato maps."""
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.wcs import WCS
    import astropy.units as u

    out = {}
    with fits.open(EXT_DIR / "external" / "lombardi2014" / "planck_herschel.fits.gz") as hd:
        hdr = hd[0].header
        w = WCS(hdr).celestial
        ra = np.array([BOX["ra_min"], BOX["ra_max"], BOX["ra_min"], BOX["ra_max"]])
        dec = np.array([BOX["dec_min"], BOX["dec_min"], BOX["dec_max"], BOX["dec_max"]])
        px, py = w.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg, frame="icrs"))
        x0, x1 = int(np.floor(px.min())) - 2, int(np.ceil(px.max())) + 3
        y0, y1 = int(np.floor(py.min())) - 2, int(np.ceil(py.max())) + 3
        for plane, key in ((0, "l14_tau850"), (1, "l14_tau850_err"), (2, "l14_tdust")):
            cut = np.array(hd[0].data[plane, y0:y1, x0:x1], dtype=np.float32)
            cut[~np.isfinite(cut)] = np.nan
            out[key] = cut
        wc = w.slice((slice(y0, y1), slice(x0, x1)))
        out["l14_header"] = np.array(wc.to_header().tostring())
    for name, key in (("omc_map", "s11_omc_av"), ("omc_errmap", "s11_omc_av_err"), ("on_map", "s11_on_av"), ("on_errmap", "s11_on_av_err")):
        with fits.open(EXT_DIR / "external" / "scandariato2011" / f"{name}.fits.gz") as hd:
            hdr = hd[0].header
            out[key] = _block_mean(np.asarray(hd[0].data, dtype=np.float64), S11_BLOCK).astype(np.float32)
            if "s11_header" not in out:
                wb = WCS(hdr).celestial[::S11_BLOCK, ::S11_BLOCK]
                out["s11_header"] = np.array(wb.to_header().tostring())
    np.savez_compressed(CACHE, **out)


class ColumnMaps:
    """Samplers of K_s-band extinction on the sky for the three column estimates."""

    def __init__(self) -> None:
        from astropy.io import fits
        from astropy.wcs import WCS

        if not CACHE.exists():
            build_cache()
        z = np.load(CACHE)
        self.tau = z["l14_tau850"].astype(np.float64)
        self.tau_err = z["l14_tau850_err"].astype(np.float64)
        self.tdust = z["l14_tdust"].astype(np.float64)
        self.w_l14 = WCS(fits.Header.fromstring(str(z["l14_header"])))
        self.omc = z["s11_omc_av"].astype(np.float64)
        self.omc_err = z["s11_omc_av_err"].astype(np.float64)
        self.on = z["s11_on_av"].astype(np.float64)
        self.w_s11 = WCS(fits.Header.fromstring(str(z["s11_header"])))
        n = np.load(DERIVED_DIR / "orion_m42_nicer_av_map.npz")
        self.nicer_ra, self.nicer_dec, self.nicer_av = n["ra_grid"], n["dec_grid"], n["av_2d"]
        self.k_ks_rv55 = ks_over_av(5.5, "G23")

    @staticmethod
    def _sample(arr: np.ndarray, wcs, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        x, y = wcs.world_to_pixel(SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg, frame="icrs"))
        filled = np.where(np.isfinite(arr), arr, 0.0)
        weight = np.isfinite(arr).astype(np.float64)
        num = map_coordinates(filled, [y, x], order=1, mode="constant", cval=0.0)
        den = map_coordinates(weight, [y, x], order=1, mode="constant", cval=0.0)
        return np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)

    def a_ks(self, model: str, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """K_s extinction (mag) of ``model`` at the given ICRS positions; NaN outside a map's coverage."""
        ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
        if model == "L14":
            return LOMBARDI_GAMMA_ORION_A * self._sample(self.tau, self.w_l14, ra, dec)
        if model == "S11":
            return SCANDARIATO_AKS_PER_AV * self._sample(self.omc, self.w_s11, ra, dec)
        if model == "S11+ON":
            return SCANDARIATO_AKS_PER_AV * (self._sample(self.omc, self.w_s11, ra, dec) + self._sample(self.on, self.w_s11, ra, dec))
        if model == "NICER":
            ix = np.interp(ra, self.nicer_ra, np.arange(len(self.nicer_ra)))
            iy = np.interp(dec, self.nicer_dec, np.arange(len(self.nicer_dec)))
            av = map_coordinates(self.nicer_av, [iy, ix], order=1, mode="nearest")
            return self.k_ks_rv55 * av
        raise ValueError(f"unknown column model {model!r}; choose from {MODELS}")

    def dust_temperature(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        return self._sample(self.tdust, self.w_l14, np.atleast_1d(ra), np.atleast_1d(dec))


# ----------------------------------------------------------------------------------------------------------
# Extinction laws in the Roman bands
# ----------------------------------------------------------------------------------------------------------
def ks_over_av(rv: float, model_name: str = "G23") -> float:
    """A_Ks / A_V of the named dust_extinction law."""
    import astropy.units as u
    from dust_extinction.parameter_averages import F99, G23

    law = G23(Rv=rv) if model_name == "G23" else F99(Rv=rv)
    return float(law(KS_WAVE_UM * u.micron))


class BandExtinction:
    """Band-integrated extinction A_band(A_Ks) of a 4,000 K star in the five Roman filters.

    The published pipeline dereddens with fixed A_band/A_V ratios for top-hat filters.  A real source behind a
    column A_V is dimmed by the extinction integrated over the real passbands at that column, which for the
    wide F146 and F062 passbands falls with increasing column.  The ratios come from script 10
    (phase10_extinction_coefficients.csv; SVO passbands, BT-Settl photosphere), where they are tabulated to
    A_V = 30 mag and held constant beyond.
    """

    TABLE = TABLE_DIR / "phase10_extinction_coefficients.csv"

    def __init__(self, rv: float = 5.5, model_name: str = "G23", teff_k: float = 4000.0) -> None:
        self.rv, self.model_name, self.teff_k = rv, model_name, teff_k
        self.k_ks = ks_over_av(rv, model_name)
        t = pd.read_csv(self.TABLE)
        t = t[(t["law"] == model_name) & np.isclose(t["rv"], rv) & np.isclose(t["teff_k"], teff_k) & t["sed"].str.startswith("BT-Settl")].sort_values("av")
        if len(t) < 3:
            raise ValueError(f"no tabulated coefficients for {model_name} R_V = {rv}, {teff_k:.0f} K")
        self.av_grid = t["av"].to_numpy(float)
        self.ratio = {f: t[f"A_{f}_over_AV"].to_numpy(float) for f in FILTERS}

    def bands(self, a_ks: np.ndarray) -> dict:
        """Extinction in each Roman band (mag) for K_s extinction ``a_ks`` (negative values deredden)."""
        a_ks = np.asarray(a_ks, float)
        av = np.abs(a_ks) / self.k_ks
        return {f: np.sign(a_ks) * av * np.interp(av, self.av_grid, self.ratio[f]) for f in FILTERS}


if __name__ == "__main__":
    cm = ColumnMaps()
    pts = {"Trapezium": (83.8186, -5.3897), "BN/KL": (83.8090, -5.3750), "Orion Bar": (83.8450, -5.4190), "Dark Bay": (83.86, -5.385)}
    for name, (ra, dec) in pts.items():
        print(f"{name:10s}", {m: round(float(cm.a_ks(m, ra, dec)[0]), 3) for m in MODELS})
    for rv, law in ((5.5, "G23"), (3.1, "G23"), (3.1, "F99")):
        be = BandExtinction(rv, law)
        print(law, rv, "A_Ks/A_V =", round(be.k_ks, 4), "| A_band at A_Ks = 1:", {f: round(float(v[0]), 3) for f, v in be.bands(np.array([1.0])).items()})
