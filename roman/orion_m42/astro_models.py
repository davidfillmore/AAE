"""Shared astrophysical models for Roman WFI Orion M42 analyses:
- Filter-integrated Milky Way extinction curves (G23 / F99 for R_V = 3.1 and Orion R_V = 5.5)
- Synthetic Roman WFI AB color tracks (hot OB -> solar -> M-dwarf photospheres)
- Reddening-free photometric indices (including Q_H2O 1.4 um steam absorption index)
"""
import numpy as np
import astropy.units as u
from dust_extinction.parameter_averages import G23, F99

from config import FILTERS, FILTER_BAND_UM, FILTER_WAVE_UM

# Physical constants (CGS)
H_PLANCK = 6.62607015e-27
C_LIGHT = 2.99792458e10
K_BOLTZ = 1.380649e-16


def planck_fnu(wave_um: np.ndarray, teff_k: float) -> np.ndarray:
    """Relative Planck specific flux F_nu (arbitrary scaling) at wave_um for blackbody T_eff (K)."""
    lam_cm = wave_um * 1e-4
    nu = C_LIGHT / lam_cm
    x = np.clip((H_PLANCK * nu) / (K_BOLTZ * teff_k), 1e-6, 500.0)
    return (nu ** 3) / np.expm1(x)


def compute_roman_extinction_ratios(rv: float = 3.1, teff_k: float = 3500.0, av_ref: float = 5.0, model_name: str = "G23") -> dict:
    """Compute filter-integrated A_filter / A_V for Roman WFI bands via photon-weighted integration."""
    ext_model = G23(Rv=rv) if model_name == "G23" else F99(Rv=rv)
    ratios = {}
    for filt in FILTERS:
        w0, w1 = FILTER_BAND_UM[filt]
        w = np.linspace(w0, w1, 200)
        fnu = planck_fnu(w, teff_k)
        # Photon-counting AB bandpass weighting: d(ln lambda) = dlambda / lambda
        weight = 1.0 / w
        ax_over_av = ext_model(w * u.micron)
        att = 10.0 ** (-0.4 * av_ref * ax_over_av)
        flux_0 = np.trapezoid(fnu * weight, w)
        flux_ext = np.trapezoid(fnu * att * weight, w)
        a_filt = -2.5 * np.log10(flux_ext / flux_0)
        ratios[filt] = float(a_filt / av_ref)
    return ratios


def compute_blackbody_ab_colors(teff_grid: np.ndarray, av: float = 0.0, rv: float = 3.1, h2o_depth_mag: float = 0.0) -> dict:
    """Compute synthetic Roman WFI AB magnitudes (normalized to F213=0) and colors along a T_eff grid.
    Optional h2o_depth_mag injects a realistic 1.35-1.50 um + 1.80-2.00 um steam absorption trough
    (illustrative of cool M7-L-T substellar atmospheres) to calibrate the Q_H2O index direction.
    """
    ext_model = G23(Rv=rv)
    mags = {f: np.zeros(len(teff_grid)) for f in FILTERS}
    for i, teff in enumerate(teff_grid):
        for filt in FILTERS:
            w0, w1 = FILTER_BAND_UM[filt]
            w = np.linspace(w0, w1, 200)
            fnu = planck_fnu(w, float(teff))
            if h2o_depth_mag > 0:
                # 1.4 um (1.33-1.51 um) and 1.9 um (1.78-2.02 um) H2O vapor bands
                tau_14 = h2o_depth_mag * np.exp(-0.5 * ((w - 1.42) / 0.065) ** 2)
                tau_19 = 0.85 * h2o_depth_mag * np.exp(-0.5 * ((w - 1.90) / 0.075) ** 2)
                fnu = fnu * (10.0 ** (-0.4 * (tau_14 + tau_19)))
            if av > 0:
                fnu = fnu * (10.0 ** (-0.4 * av * ext_model(w * u.micron)))
            # AB flux integral: <f_nu> = int(f_nu dlam/lam) / int(dlam/lam)
            wgt = 1.0 / w
            mean_fnu = np.trapezoid(fnu * wgt, w) / np.trapezoid(wgt, w)
            mags[filt][i] = -2.5 * np.log10(mean_fnu)
    # Normalize relative to F213 = 0
    ref = mags["F213"].copy()
    for f in FILTERS:
        mags[f] -= ref
    return {
        "teff": teff_grid,
        "mags_rel": mags,
        "col_062_106": mags["F062"] - mags["F106"],
        "col_062_158": mags["F062"] - mags["F158"],
        "col_106_158": mags["F106"] - mags["F158"],
        "col_158_213": mags["F158"] - mags["F213"],
        "col_106_213": mags["F106"] - mags["F213"],
        "col_106_146": mags["F106"] - mags["F146"],
        "col_146_158": mags["F146"] - mags["F158"],
        "col_146_213": mags["F146"] - mags["F213"],
    }


def reddening_free_q_h2o(
    m106: np.ndarray,
    m146: np.ndarray,
    m158: np.ndarray,
    m213: np.ndarray,
    ext_ratios: dict,
) -> tuple[np.ndarray, float]:
    """Compute a reddening-free 1.4 um H2O absorption index using F106, F146, F158, F213:
        Q_H2O = (F146 - F158) - beta * (F106 - F213)
    Wait: check sign!
    - Because F146 (0.93-2.00 um, pivot 1.464 um) includes the deep 1.4 um H2O steam trough,
      strong water absorption makes F146 FAINTER -> (F146 - F158) MORE POSITIVE!
    - Reddening makes BOTH (F146 - F158) and (F106 - F213) more positive with exact slope:
      beta = (A_146 - A_158) / (A_106 - A_213).
    - Subtracting beta * (F106 - F213) cancels dust reddening identically, leaving positive Q_H2O
      excess specifically where 1.4 um H2O (or broad H2O/CH4) suppresses F146 relative to F106/F158/F213!
    Note: Since F146 is very broad (0.93-2.00 um), we also complement this with
      Q_JHK = (F106 - F158) - gamma * (F158 - F213)
    which measures spectral curvature / IR excess vs cool M/L/T atmospheres.
    """
    beta = (ext_ratios["F146"] - ext_ratios["F158"]) / (ext_ratios["F106"] - ext_ratios["F213"])
    q_h2o = (m146 - m158) - beta * (m106 - m213)
    return q_h2o, float(beta)


# ---------------------------------------------------------------------------
# Honaker, Gizis & Rothermich et al. (Dec 4, 2026; arXiv:2612.08216, Table tab:polyfits)
# Empirical synthetic Roman WFI AB color-spectral type polynomials:
#   color_AB = sum_{i=0}^N c_i * SptN^i
# where SptN encodes M0=0, M7=7, L0=10, L6=16, T0=20, T9=29.
# ---------------------------------------------------------------------------
HONAKER26_ROMAN_POLYS = {
    ("F106-F129", "young"):    {"range": (7.0, 16.0), "rms": 0.0859, "c": [-1.0639, 2.3664e-1, -8.1008e-3]},
    ("F106-F129", "field"):    {"range": (0.0, 29.0), "rms": 0.0749, "c": [1.2159e-1, 3.7047e-2, -1.7091e-2, 3.8397e-3, -3.0932e-4, 1.0362e-5, -1.2391e-7]},
    ("F106-F129", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.0876, "c": [1.7209e-1, -1.329e-2, 2.5938e-3, -6.8698e-5]},
    ("F106-F158", "young"):    {"range": (7.0, 16.0), "rms": 0.1698, "c": [-1.6614, 3.3644e-1, -9.4534e-3]},
    ("F106-F158", "field"):    {"range": (0.0, 29.0), "rms": 0.1510, "c": [2.5955e-1, -6.4194e-3, -5.2456e-3, 2.0748e-3, -1.3171e-4, 2.2977e-6]},
    ("F106-F158", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.1821, "c": [4.6133e-1, -1.125e-1, 1.1986e-2, -3.1227e-4]},
    ("F106-F213", "young"):    {"range": (7.0, 16.0), "rms": 0.2624, "c": [-2.5264, 4.6988e-1, -1.2294e-2]},
    ("F106-F213", "field"):    {"range": (0.0, 29.0), "rms": 0.2458, "c": [-2.4124e-2, 3.0600e-2, -1.2764e-2, 3.6048e-3, -2.2381e-4, 3.9307e-6]},
    ("F106-F213", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.3458, "c": [4.7213e-1, -1.952e-1, 2.1268e-2, -5.7838e-4]},
    ("F129-F158", "young"):    {"range": (7.0, 16.0), "rms": 0.1037, "c": [-4.0861e-1, 6.7305e-2]},
    ("F129-F158", "field"):    {"range": (0.0, 29.0), "rms": 0.1046, "c": [4.4352e-2, 1.0590e-1, -3.5525e-2, 4.334e-3, -1.9815e-4, 2.9657e-6]},
    ("F129-F158", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.1151, "c": [8.3123e-2, -7.9955e-2, 3.6964e-2, -7.045e-3, 5.8801e-4, -2.1481e-5, 2.8155e-7]},
    ("F129-F213", "young"):    {"range": (7.0, 16.0), "rms": 0.2070, "c": [-9.0769e-1, 1.3524e-1]},
    ("F129-F213", "field"):    {"range": (0.0, 29.0), "rms": 0.2030, "c": [-1.3364e-1, -2.7788e-2, 1.1605e-2, -1.2382e-3, 1.5147e-4, -8.4785e-6, 1.4799e-7]},
    ("F129-F213", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.3437, "c": [1.0259, -5.1788e-1, 6.5264e-2, -2.8379e-3, 3.7943e-5]},
    ("F158-F213", "young"):    {"range": (7.0, 16.0), "rms": 0.1121, "c": [-4.9909e-1, 6.7932e-2]},
    ("F158-F213", "field"):    {"range": (0.0, 29.0), "rms": 0.1386, "c": [-2.8611e-1, 4.0510e-2, -8.4937e-3, 1.6353e-3, -9.6747e-5, 1.7043e-6]},
    ("F158-F213", "subdwarf"): {"range": (2.0, 29.0), "rms": 0.2602, "c": [-1.1065e-1, -5.2121e-2, 7.5347e-3, -2.3851e-4]},
}


def eval_honaker26_color(color_name: str, spt_num: np.ndarray | float, pop: str = "young") -> np.ndarray:
    """Evaluate Honaker et al. (2026; arXiv:2612.08216) synthetic Roman WFI AB color polynomial at SptN."""
    entry = HONAKER26_ROMAN_POLYS[(color_name, pop)]
    x = np.asarray(spt_num, dtype=np.float64)
    y = np.zeros_like(x, dtype=np.float64)
    for i, ci in enumerate(entry["c"]):
        y = y + ci * (x ** i)
    return y


def spt_num_to_str(spt_num: float) -> str:
    """Convert numerical spectral type (M0=0, L0=10, T0=20) to standard string label."""
    if not np.isfinite(spt_num):
        return ""
    if spt_num < 0:
        return f"K{max(0, int(round(7 + spt_num)))}"
    if spt_num < 10.0:
        return f"M{spt_num:.1f}"
    if spt_num < 20.0:
        return f"L{spt_num - 10.0:.1f}"
    return f"T{spt_num - 20.0:.1f}"

