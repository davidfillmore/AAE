#!/usr/bin/env python3
"""Phase 7: what dust alone does to the young-star selection.

The published excess index ex_JHK = -(Q - Q0) / s with Q = (F129 - F158) - s (F158 - F213) is meant to be free of reddening,
because s is the slope fitted to reddened stars.  With real passbands the slope changes with the column.  An ordinary star
therefore drifts towards the threshold of 0.28 mag.

  drift      the index of ordinary stars against their reddening, measured in the core and in the control field, and
             predicted from Pickles (1998) spectra, the Roman passbands (SVO) and two extinction laws.
  experiment the control field, which has no young cluster, is put behind uniform columns of dust.  The share of its sources
             that the published cuts turn into "Class I" objects is counted for both laws, which differ by a factor of up to four.

Products: outputs/tables/phase7_dust_effect.json.
"""
import io
import json
import subprocess

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.io import fits
from dust_extinction.parameter_averages import F99, G23

import tests_lib as tl
from config import CONTROL_TILES, NJY_PER_MJYSR_PX, REANALYSIS_DIR, TABLE_DIR

PB_DIR = REANALYSIS_DIR / "passbands"
SVO = "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Roman/WFI."
PICKLES = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/pickles/dat_uvk/"
WAVE = np.arange(3000.0, 26000.0, 10.0)
AV = np.arange(0.0, 121.0, 1.0)
LAWS = {"G23": G23, "F99": F99}


def download(url: str) -> bytes:
    return subprocess.run(["curl", "-fsSL", "--retry", "4", "--max-time", "120", url], capture_output=True, check=True).stdout


def passbands() -> dict:
    PB_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in tl.NIR5:
        p = PB_DIR / f"Roman_WFI.{f}.dat"
        if not p.exists():
            p.write_bytes(download(SVO + f))
        out[f] = np.interp(WAVE, *np.loadtxt(p).T[:2], left=0, right=0)
    return out


def spectra() -> dict:
    p = PB_DIR / "pickles_selected.npz"
    if not p.exists():
        names = {str(b).strip(): str(a).strip() for a, b in fits.open(io.BytesIO(download(PICKLES + "pickles_uk.fits")))[1].data}
        out = {}
        for sp in ("G5III", "K0III", "K3III", "M0III", "G2V", "K7V", "M2V"):
            t = fits.open(io.BytesIO(download(PICKLES + names[sp] + ".fits")))[1].data
            out[sp] = np.interp(WAVE, t["WAVELENGTH"].astype(float), t["FLUX"].astype(float), left=0, right=0)
        np.savez_compressed(p, **out)
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def magnitudes(flam: np.ndarray, law: str, rv: float, pb: dict) -> dict:
    """AB magnitudes (arbitrary zero) of one spectrum behind the columns AV."""
    al = LAWS[law](Rv=rv)(1e4 / WAVE / u.um)
    return {f: np.array([-2.5 * np.log10(np.trapezoid(flam * 10 ** (-0.4 * al * a) * t * WAVE, WAVE) / np.trapezoid(t / WAVE, WAVE)) for a in AV]) for f, t in pb.items()}


def track(m: dict, fz: dict, at: np.ndarray, anchor: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Index against F158 - F213 for a reddened star, shifted to the observed trend at ``anchor``; and A_V at the same colours."""
    red, s = m["F158"] - m["F213"], fz["slope"]["jhk"]
    ex = -((m["F129"] - m["F158"]) - s * red) / s
    return np.interp(at, red, ex, right=np.nan) - np.interp(anchor[0], red, ex) + anchor[1], np.interp(at, red, AV, right=np.nan)


def behind_dust(parents: pd.DataFrame, noise: pd.DataFrame, dim: dict, av: float, fz: dict, rng: np.random.Generator) -> pd.DataFrame:
    """The control sources behind an additional column, with the sky noise of random positions of the core, and their classes."""
    r = np.hypot(*np.mgrid[-13:14, -13:14])
    n_ap, n_bg = float((r <= 3.5).sum()), float(((r >= 8) & (r <= 12)).sum())
    pos, a0 = noise.iloc[rng.integers(0, len(noise), len(parents))], parents["av0"].to_numpy()
    out = {"mag_F062": parents["mag_F062"].to_numpy(), "mag_F087": parents["mag_F087"].to_numpy()}
    for f in tl.NIR5:
        flux = 10 ** (-0.4 * (parents[f"l3m_{f}"].to_numpy() - 31.4 + np.interp(a0 + av, AV, dim[f]) - np.interp(a0, AV, dim[f])))
        old = flux * parents[f"l3e_{f}"].to_numpy() / 1.0857
        err = pos[f"sig_{f}"].to_numpy() * np.sqrt(n_ap * (1 + n_ap / n_bg)) * NJY_PER_MJYSR_PX
        flux = flux + rng.normal(size=len(flux)) * np.sqrt(np.clip(err ** 2 - old ** 2, 0, None))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"l3m_{f}"], out[f"l3s_{f}"] = np.where(flux > 0, 31.4 - 2.5 * np.log10(flux), np.nan), flux / err
            out[f"l3e_{f}"] = 1.0857 / np.clip(flux / err, 0.1, None)
    s = pd.DataFrame(out, index=parents.index)
    s["mag_F213"] = s["l3m_F213"] + fz["apcor"]["F213"]
    c = tl.select(s, fz)
    three = (s["l3s_F158"] >= 10) & (s["l3s_F184"] >= 10) & (s["l3s_F213"] >= 12)
    c["four"], c["measured"] = three & (s["l3s_F129"] >= 8), three & c["l3c_F213"].between(18.0, 22.5)
    return c


def control_parents(control: pd.DataFrame, dim: dict) -> pd.DataFrame:
    """Photometry of the control field with the column that a giant of the same colour already has."""
    phot = pd.read_parquet(REANALYSIS_DIR / "control_photometry.parquet").set_index("source_id").join(control[["red", "f129_is_star", "extended"]])
    phot = phot[np.isfinite(phot["l3m_F158"]) & np.isfinite(phot["l3m_F184"]) & np.isfinite(phot["l3m_F213"])]
    phot["av0"] = np.interp(phot["red"].clip(upper=3.0), dim["F158"] - dim["F213"], AV).clip(0, 30)
    return phot


def main() -> None:
    fz, pb, sp = tl.frozen(), passbands(), spectra()
    read = lambda n: pd.read_parquet(REANALYSIS_DIR / n).set_index("source_id")
    fields = {n: tl.assess(read(f"{n}_selected.parquet"), pd.read_parquet(REANALYSIS_DIR / f"diagnostics_{n}.parquet")) for n in ("core", "control")}
    x, y = (np.array(v) for v in fields["core"].attrs["trend_jhk"])
    at = np.array([1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.6])
    anchor = (0.45, float(np.interp(0.45, x, y)))
    out = {"threshold": 0.28, "trend_core": {"F158_F213": x.tolist(), "ex_jhk": y.tolist()}, "trend_control": dict(zip(("F158_F213", "ex_jhk"), fields["control"].attrs["trend_jhk"])),
           "at_F158_F213": at.tolist(), "observed_at_first_three": np.interp(at[:3], x, y).tolist(), "predicted": {}}
    for law in LAWS:
        for s, f in sp.items():
            e, a = track(magnitudes(f, law, 3.1, pb), fz, at, anchor)
            out["predicted"][f"{law} {s}"] = {"ex_jhk": e.tolist(), "A_V": a.tolist()}
    k = [out["predicted"][n]["ex_jhk"][:3] for n in ("G23 K0III", "G23 M0III", "F99 K0III", "F99 M0III")]
    print("index of an ordinary star at F158-F213 = 1.0, 1.4, 1.8: observed", np.round(out["observed_at_first_three"], 2), "| predicted for reddened giants", np.round(np.min(k, axis=0), 2), "to", np.round(np.max(k, axis=0), 2))

    # the control field behind uniform columns, for both laws
    core, rows = fields["core"], {}
    noise, rng = core.loc[core["three"], [f"sig_{f}" for f in tl.NIR5]].dropna(), np.random.default_rng(7)
    for law in LAWS:
        dim = magnitudes(sp["K0III"], law, 3.1, pb)
        phot = control_parents(fields["control"], dim)
        for a in (0, 5, 10, 15, 20, 25, 30, 40):
            runs = [behind_dust(phot, noise, dim, float(a), fz, rng) for _ in range(4)]
            n, c1 = sum(int(r["measured"].sum()) for r in runs), sum(int((r["measured"] & r["class1"]).sum()) for r in runs)
            rows.setdefault(a, {"added_A_V": a})[f"class1_per_1000_{law}"] = 1000 * c1 / n
    for r in rows.values():
        print("control field behind A_V = %2d: Class I per 1000 measured sources (F213 18-22.5): %s" % (r["added_A_V"], ", ".join(f"{law} {r[f'class1_per_1000_{law}']:.1f}" for law in LAWS)))
    out["control_field_behind_dust"] = list(rows.values())
    (TABLE_DIR / "phase7_dust_effect.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
