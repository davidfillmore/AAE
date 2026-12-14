"""Astrophysical extinction (all 8 Roman WFI bands via Gordon+2023 G23), blackbody intrinsic colors,
and Honaker, Gizis & Rothermich et al. (2026; arXiv:2612.08216) substellar color polynomials
(including F129!) for the 8-band Carina / NGC 3324 study.
"""
import numpy as np
import astropy.units as u
from dust_extinction.parameter_averages import G23, F19

from config import FILTER_BAND_UM, FILTERS


def planck_flambda(wave_um: np.ndarray, teff_k: float) -> np.ndarray:
    """Relative Planck B_lambda(wave_um, T) in arbitrary flux units."""
    h = 6.62607015e-34
    c = 2.99792458e8
    k = 1.380649e-23
    lam_m = wave_um * 1e-6
    x = np.clip((h * c) / (lam_m * k * teff_k), 1e-6, 700.0)
    return (1.0 / (lam_m ** 5)) / np.expm1(x)


def compute_roman_extinction_ratios(
    rv: float = 3.1,
    teff_k: float = 4200.0,
    av_ref: float = 5.0,
    model_name: str = "G23",
) -> dict[str, float]:
    """Compute effective band-integrated A_filter / A_V across ALL 8 Roman WFI bands
    (F062, F087, F106, F129, F146, F158, F184, F213) for a stellar SED of Teff at av_ref.
    """
    rv_c = float(np.clip(rv, 2.3, 5.6))
    ext = G23(Rv=rv_c) if model_name == "G23" else F19(Rv=rv_c)
    ratios = {}
    for filt in FILTERS:
        w0, w1 = FILTER_BAND_UM[filt]
        w = np.linspace(w0, w1, 160)
        sed = planck_flambda(w, teff_k)
        # Photon-counting AB throughput weight ~ lambda * F_lambda (f_nu weight ~ lambda^2 * F_lambda)
        a_over_av = ext(w * u.micron)
        att = 10.0 ** (-0.4 * av_ref * a_over_av)
        num = np.trapezoid(sed * att * w, w)
        den = np.trapezoid(sed * w, w)
        a_eff = -2.5 * np.log10(num / den)
        ratios[filt] = float(a_eff / av_ref)
    return ratios


def compute_blackbody_ab_colors(teff_k: float) -> dict[str, float]:
    """Compute synthetic AB colors across all 8 Roman WFI bands for a Planck blackbody (Teff)."""
    c_si = 2.99792458e8
    fnu = {}
    for filt in FILTERS:
        w0, w1 = FILTER_BAND_UM[filt]
        w = np.linspace(w0, w1, 160)
        flam = planck_flambda(w, teff_k)
        # Band-averaged F_nu for photon-counting detector: int(F_lam * lam dlam) / int(c/lam dlam)
        fnu[filt] = float(np.trapezoid(flam * w, w) / np.trapezoid((c_si / (w * 1e-6)) * (1.0 / (w * 1e-6)) * w, w))
    # Relative AB mags (normalized to F213 = 0)
    mags = {f: -2.5 * np.log10(fnu[f] / fnu["F213"]) for f in FILTERS}
    return {
        "F062-F087": mags["F062"] - mags["F087"],
        "F087-F106": mags["F087"] - mags["F106"],
        "F106-F129": mags["F106"] - mags["F129"],
        "F129-F158": mags["F129"] - mags["F158"],
        "F158-F184": mags["F158"] - mags["F184"],
        "F184-F213": mags["F184"] - mags["F213"],
        "F158-F213": mags["F158"] - mags["F213"],
        "F129-F213": mags["F129"] - mags["F213"],
        "F106-F158": mags["F106"] - mags["F158"],
        "F062-F106": mags["F062"] - mags["F106"],
    }


def compute_8band_reddening_slopes(rv_grid: np.ndarray, teff_k: float = 4200.0, av_ref: float = 6.0) -> dict[str, np.ndarray]:
    """Compute theoretical G23 extinction ratios relative to E(F129 - F213) and E(F106 - F213)
    across an R_V grid for direct multi-band grain-growth fitting in Carina / NGC 3324!
    """
    keys = [
        "E062_106 / E106_213",
        "E087_129 / E129_213",
        "E106_158 / E158_213",
        "E129_158 / E158_213",
        "E158_184 / E184_213",
        "E062_087 / E129_213",
        "E087_106 / E129_213",
        "E106_129 / E129_213",
        "E129_158 / E129_213",
        "E158_184 / E129_213",
        "E184_213 / E129_213",
    ]
    out = {k: [] for k in keys}
    for rv in rv_grid:
        e = compute_roman_extinction_ratios(rv=float(rv), teff_k=teff_k, av_ref=av_ref)
        e129_213 = e["F129"] - e["F213"]
        e106_213 = e["F106"] - e["F213"]
        e158_213 = e["F158"] - e["F213"]
        e184_213 = e["F184"] - e["F213"]
        out["E062_106 / E106_213"].append((e["F062"] - e["F106"]) / e106_213)
        out["E087_129 / E129_213"].append((e["F087"] - e["F129"]) / e129_213)
        out["E106_158 / E158_213"].append((e["F106"] - e["F158"]) / e158_213)
        out["E129_158 / E158_213"].append((e["F129"] - e["F158"]) / e158_213)
        out["E158_184 / E184_213"].append((e["F158"] - e["F184"]) / e184_213)
        out["E062_087 / E129_213"].append((e["F062"] - e["F087"]) / e129_213)
        out["E087_106 / E129_213"].append((e["F087"] - e["F106"]) / e129_213)
        out["E106_129 / E129_213"].append((e["F106"] - e["F129"]) / e129_213)
        out["E129_158 / E129_213"].append((e["F129"] - e["F158"]) / e129_213)
        out["E158_184 / E129_213"].append((e["F158"] - e["F184"]) / e129_213)
        out["E184_213 / E129_213"].append(e184_213 / e129_213)
    return {k: np.array(v) for k, v in out.items()}


# Verbatim Honaker, Gizis & Rothermich et al. (2026-12-04; arXiv:2612.08216) Table tab:polyfits
# Roman WFI AB magnitudes; SptN: M0=0, L0=10, T0=20; y = sum_i c_i * x^i
HONAKER26_ROMAN_POLYS = {
    ("F106-F129", "young"): {"range": (7, 16), "rms": 0.1046, "coeffs": [-0.3106, 8.704e-2, -2.517e-3]},
    ("F106-F158", "young"): {"range": (7, 16), "rms": 0.1698, "coeffs": [-1.819, 3.621e-1, -1.044e-2]},
    ("F106-F213", "young"): {"range": (7, 16), "rms": 0.2624, "coeffs": [-2.771, 5.107e-1, -1.309e-2]},
    ("F129-F158", "young"): {"range": (7, 16), "rms": 0.1059, "coeffs": [-1.509, 2.752e-1, -7.926e-3]},
    ("F129-F213", "young"): {"range": (7, 16), "rms": 0.1942, "coeffs": [-2.460, 4.236e-1, -1.057e-2]},
    ("F158-F213", "young"): {"range": (7, 16), "rms": 0.1121, "coeffs": [-0.4991, 6.793e-2]},
    ("F106-F129", "field"): {"range": (0, 29), "rms": 0.0928, "coeffs": [0.1656, 3.310e-2, -3.575e-2, 9.754e-3, -9.878e-4, 4.537e-5, -9.713e-7, 7.808e-9]},
    ("F106-F158", "field"): {"range": (0, 29), "rms": 0.1438, "coeffs": [0.2597, 8.187e-2, -5.856e-2, 1.387e-2, -1.168e-3, 4.426e-5, -7.651e-7, 4.782e-9]},
    ("F106-F213", "field"): {"range": (0, 29), "rms": 0.2371, "coeffs": [-0.02585, 6.727e-2, -5.908e-2, 1.547e-2, -1.258e-3, 4.186e-5, -5.291e-7, 1.337e-9]},
    ("F129-F158", "field"): {"range": (0, 29), "rms": 0.0884, "coeffs": [0.09405, 4.867e-2, -2.275e-2, 4.100e-3, -1.787e-4, -1.197e-6, 2.084e-7, -3.050e-9]},
    ("F129-F213", "field"): {"range": (0, 29), "rms": 0.1844, "coeffs": [-0.1915, 3.412e-2, -2.330e-2, 5.708e-3, -2.690e-4, -3.553e-6, 4.432e-7, -6.480e-9]},
    ("F158-F213", "field"): {"range": (0, 29), "rms": 0.1282, "coeffs": [-0.2856, -1.454e-2, -5.545e-4, 1.608e-3, -9.032e-5, -2.357e-6, 2.348e-7, -3.430e-9]},
}


def eval_honaker26_color(color_key: str, spt_num, pop: str = "young") -> np.ndarray:
    c = HONAKER26_ROMAN_POLYS[(color_key, pop)]["coeffs"]
    x = np.asarray(spt_num, dtype=float)
    y = np.zeros_like(x, dtype=float)
    for i, ci in enumerate(c):
        y = y + ci * (x ** i)
    return y
