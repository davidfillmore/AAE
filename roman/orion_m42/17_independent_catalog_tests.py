#!/usr/bin/env python3
"""Phase 17: tests of the F062-dropout sample with photometry that does not come from Roman.

Review item: internal CR3 (purity inside the JWST footprint, HST water-band census, completeness for the known
substellar candidates).

  fetch         cutouts around the Tier B sources, known substellar objects and field stars from the public
                JWST/NIRCam mosaics of Program 1256 (F115W, F140M, F162M, F182M, F212N), read by byte range from
                the MAST bucket because each mosaic is 26 GB, and the HST WFC3-IR census of Robberto et al. (2020).
                The pipeline source catalogues of the mosaics are too shallow inside the nebula to be used.
  nircam        forced aperture photometry on the cutouts, tied to the magnitudes of Luhman (2024); a
                reddening-free 1.4/1.8 um water index from F140M, F162M and F182M, calibrated on spectroscopically
                typed objects and on field stars, applied to every Tier B source in the mosaic.
  hst           the same with F130N - F139M over the wider HST footprint.
  monitoring    cross-match with the 252 sources of the JWST monitoring survey of Limbach et al. (2026).
  completeness  which published cut removes the known JWST substellar candidates that Roman detects.

Products: outputs/tables/phase17_independent_tests.json, phase17_tier_b_external_photometry.csv.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.stats import binom, binomtest

import reanalysis_lib as rl
from config import DERIVED_DIR, REANALYSIS_DIR, TABLE_DIR, ensure_dirs

EXT_DIR = REANALYSIS_DIR / "external_catalogs"
LIT_DIR = DERIVED_DIR / "literature"
BUCKET = "https://stpubdata.s3.amazonaws.com/jwst/public/jw01256/L3/t/"
MOSAIC = {
    "F115W": "o002/jw01256-o002_t001_nircam_clear-f115w_i2d.fits", "F140M": "o001/jw01256-o001_t001_nircam_clear-f140m_i2d.fits",
    "F162M": "o001/jw01256-o001_t001_nircam_f150w2-f162m_i2d.fits", "F182M": "o001/jw01256-o001_t001_nircam_clear-f182m_i2d.fits",
    "F212N": "o001/jw01256-o001_t001_nircam_clear-f212n_i2d.fits",
}
CUTOUTS = EXT_DIR / "nircam_1256_cutouts.npz"
HALF = 22                        # cutouts are 45 x 45 px (1.4 arcsec)
R_AP, R_IN, R_OUT = 2.5, 8.0, 16.0
N_FIELD = 160
WAVE_UM = {"F140M": 1.404, "F162M": 1.626, "F182M": 1.845}
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
ROBBERTO = "J/ApJ/896/79/table2"
SPECTROSCOPIC = (775, 1301)      # dropouts with published late-type spectra (M8, >M9)
STORM_LIST = "https://zenodo.org/api/records/24443008/files/STORMlist.csv/content"


# ----------------------------------------------------------------------------------------------------------
def curl(url: str, dest: Path) -> None:
    """Resumable download to a .part file, exact length check where the server gives one, atomic rename."""
    if dest.exists() and dest.stat().st_size > 1000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    subprocess.run(["curl", "-fSL", "-sS", "--retry", "5", "--max-time", "900", "-o", str(part), url], check=True)
    head = subprocess.run(["curl", "-sSIL", "--max-time", "60", url], capture_output=True, text=True).stdout
    m = re.findall(r"(?im)^content-length:\s*(\d+)", head)
    if m and int(m[-1]) > 0 and int(m[-1]) != part.stat().st_size:
        raise RuntimeError(f"size mismatch for {dest.name}: {part.stat().st_size} != {m[-1]}")
    part.rename(dest)


def stage_fetch() -> None:
    table = EXT_DIR / "robberto2020_wfc3_table2.tsv"
    curl(f"{VIZIER}?-source={ROBBERTO}&-out.max=20000&-out.add=_RAJ2000,_DEJ2000&-out=mag130,e_mag130,mag139,e_mag139,color,e_color,Seq", table)
    if sum(1 for ln in open(table, encoding="utf-8", errors="replace") if not ln.startswith("#")) < 4000:
        table.unlink()
        raise RuntimeError("VizieR returned an incomplete J/ApJ/896/79/table2 (4,504 rows expected); run again")
    curl(STORM_LIST, EXT_DIR / "limbach2026_storm_list.csv")
    if not CUTOUTS.exists():
        fetch_cutouts()


def targets() -> pd.DataFrame:
    """Tier B sources, objects of the Luhman (2024) lists, and other Roman point sources as field stars."""
    master = pd.read_parquet(rl.MASTER_PATH)
    luh = load_luhman()
    tb = master.loc[master["is_pmo_dropout_cand"], ["source_id", "ra", "dec"]].assign(kind="tier_b")
    keep = (luh["list"] == "T1_known") | (luh["F162M"] > 18.0) | (luh["list"] == "T3_jumbo")
    lt = luh.loc[keep, ["ra", "dec", "list"]].rename(columns={"list": "kind"}).assign(source_id=-1)
    cl = master[master["is_clean_star"] & (~master["is_pmo_dropout_cand"]) & (master["snr_F158"] > 10) & (master["snr_F213"] > 10) & master["mag_F213"].between(18.5, 23.5)]
    box = cl["ra"].between(83.722, 83.899) & cl["dec"].between(-5.4495, -5.3243)
    cl = cl[box]
    _, sep, _ = sky(cl["ra"], cl["dec"]).match_to_catalog_sky(sky(luh["ra"], luh["dec"]))
    cl = cl[sep.arcsec > 0.4].sample(N_FIELD, random_state=17)
    fs = cl[["source_id", "ra", "dec"]].assign(kind="field")
    return pd.concat([tb, lt, fs], ignore_index=True)


def fetch_cutouts(workers: int = 8) -> None:
    """Read a strip of 45 rows per source and filter from the public bucket and keep the 45 x 45 px around it."""
    from concurrent.futures import ThreadPoolExecutor

    import requests
    from astropy.io import fits
    from astropy.wcs import WCS

    t = targets()
    out = {"ra": t["ra"].to_numpy(), "dec": t["dec"].to_numpy(), "kind": t["kind"].to_numpy(str), "source_id": t["source_id"].to_numpy(int)}
    n = len(t)
    for filt, rel in MOSAIC.items():
        url = BUCKET + rel
        with fits.open(url, use_fsspec=True, fsspec_kwargs={"block_size": 2 ** 20}) as h:
            hdu = h["SCI"]
            w, (ny, nx), off = WCS(hdu.header), (hdu.header["NAXIS2"], hdu.header["NAXIS1"]), hdu._data_offset
            if hdu.header["BITPIX"] != -32:
                raise RuntimeError("unexpected pixel type")
        x, y = w.world_to_pixel(sky(t["ra"], t["dec"]))
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        stamps = np.full((n, 2 * HALF + 1, 2 * HALF + 1), np.nan, dtype=np.float32)
        inside = (ix > HALF) & (iy > HALF) & (ix < nx - HALF - 1) & (iy < ny - HALF - 1)

        def read(k: int, url=url, off=off, nx=nx, ix=ix, iy=iy, stamps=stamps) -> None:
            a = off + 4 * nx * (iy[k] - HALF)
            b = a + 4 * nx * (2 * HALF + 1) - 1
            for attempt in range(5):
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    break
            else:
                raise RuntimeError(f"range request failed: {r.status_code}")
            stamps[k] = np.frombuffer(r.content, dtype=">f4").reshape(2 * HALF + 1, nx)[:, ix[k] - HALF: ix[k] + HALF + 1]

        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(read, np.where(inside)[0]))
        out[f"stamp_{filt}"], out[f"x_{filt}"], out[f"y_{filt}"] = stamps, x - ix, y - iy
        print(f"[fetch] {filt}: {int(inside.sum())} of {n} targets inside the mosaic", flush=True)
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CUTOUTS, **out)


def sky(ra, dec) -> SkyCoord:
    return SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg)


def tie(ra: np.ndarray, dec: np.ndarray, ref_ra: np.ndarray, ref_dec: np.ndarray) -> tuple[float, float, int]:
    """Median offset (arcsec, ref - catalogue) of a catalogue with respect to a reference frame."""
    s, r = sky(ra, dec), sky(ref_ra, ref_dec)
    dx = dy = 0.0
    for rad in (0.5, 0.2, 0.1):
        moved = sky(np.asarray(ra) + dx / 3600 / np.cos(np.deg2rad(-5.39)), np.asarray(dec) + dy / 3600)
        i, sep, _ = r.match_to_catalog_sky(moved)
        ok = sep.arcsec < rad
        ddx = (ref_ra[ok] - moved.ra.deg[i[ok]]) * 3600 * np.cos(np.deg2rad(-5.39))
        ddy = (ref_dec[ok] - moved.dec.deg[i[ok]]) * 3600
        if rad == 0.5:                                              # crowded first pass: peak of the offset histogram
            h, xe, ye = np.histogram2d(ddx, ddy, bins=40, range=[[-0.5, 0.5], [-0.5, 0.5]])
            a, b = np.unravel_index(np.argmax(h), h.shape)
            dx, dy = dx + 0.5 * (xe[a] + xe[a + 1]), dy + 0.5 * (ye[b] + ye[b + 1])
        else:
            dx, dy = dx + float(np.median(ddx)), dy + float(np.median(ddy))
    return float(dx), float(dy), int(ok.sum())


def load_luhman() -> pd.DataFrame:
    parts = []
    for k, tag in ((1, "T1_known"), (2, "T2_candidate"), (3, "T3_jumbo")):
        d = pd.read_parquet(LIT_DIR / f"luhman24_nircam__table_{k}.parquet")
        e = pd.DataFrame({"ra": pd.to_numeric(d["ra_deg"]), "dec": pd.to_numeric(d["dec_deg"]), "list": tag,
                          "spt": d["SpType"].astype(str) if "SpType" in d else ""})
        for f in ("F115W", "F140M", "F162M", "F182M"):
            e[f] = pd.to_numeric(d[f"{f}mag"], errors="coerce")
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


def forced_photometry() -> tuple[pd.DataFrame, dict]:
    """Aperture photometry (r = 2.5 px, 8-16 px annulus) at the F162M centroid of every target."""
    from photutils.aperture import CircularAperture, aperture_photometry

    z = np.load(CUTOUTS)
    n = len(z["ra"])
    d = pd.DataFrame({"ra": z["ra"], "dec": z["dec"], "kind": z["kind"], "source_id": z["source_id"]})
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1].astype(float)
    # common shift of the mosaic with respect to the Roman/Gaia frame, from the peaks next to the bright targets
    dx, dy = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        st = z["stamp_F162M"][k]
        sub = st[HALF - 6:HALF + 7, HALF - 6:HALF + 7]
        if np.isfinite(sub).mean() < 0.95:
            continue
        a, b = np.unravel_index(np.nanargmax(sub), sub.shape)
        dx[k], dy[k] = b - 6 - z["x_F162M"][k], a - 6 - z["y_F162M"][k]
    h, xe, ye = np.histogram2d(dx[np.isfinite(dx)], dy[np.isfinite(dx)], bins=np.arange(-6.5, 7.0, 1.0))
    i, j = np.unravel_index(np.argmax(h), h.shape)
    near = (np.abs(dx - 0.5 * (xe[i] + xe[i + 1])) < 1.5) & (np.abs(dy - 0.5 * (ye[j] + ye[j + 1])) < 1.5)
    sx, sy = float(np.median(dx[near])), float(np.median(dy[near]))
    flux = {f: np.full((n, 2), np.nan) for f in MOSAIC}
    cen = np.full((n, 2), np.nan)
    for k in range(n):
        st = z["stamp_F162M"][k].astype(float)
        x0, y0 = z["x_F162M"][k] + sx, z["y_F162M"][k] + sy
        sel = np.hypot(xx - x0, yy - y0) < 3.0
        if np.isfinite(st[sel]).all() and np.isfinite(st).mean() > 0.8:
            rr = np.hypot(xx - x0, yy - y0)
            bkg = np.nanmedian(st[(rr > R_IN) & (rr < R_OUT)])
            wgt = np.clip(st - bkg, 0, None) * np.exp(-0.5 * (rr / 1.5) ** 2)
            for _ in range(5):                                      # Gaussian-weighted centroid
                if wgt.sum() <= 0:
                    break
                xn, yn = float((wgt * xx).sum() / wgt.sum()), float((wgt * yy).sum() / wgt.sum())
                wgt = np.clip(st - bkg, 0, None) * np.exp(-0.5 * (np.hypot(xx - xn, yy - yn) / 1.5) ** 2)
            cen[k] = (xn - x0, yn - y0) if np.hypot(xn - x0, yn - y0) < 2.0 else (0.0, 0.0)
        for f in MOSAIC:
            st = z[f"stamp_{f}"][k].astype(float)
            c = np.nan_to_num(cen[k], nan=0.0)
            xf, yf = z[f"x_{f}"][k] + sx + c[0], z[f"y_{f}"][k] + sy + c[1]
            rr = np.hypot(xx - xf, yy - yf)
            if not np.isfinite(st[rr < R_AP + 1]).all():
                continue
            ann = st[(rr > R_IN) & (rr < R_OUT)]
            ann = ann[np.isfinite(ann)]
            med = np.median(ann)
            sd = 1.4826 * np.median(np.abs(ann - med))
            ann = ann[np.abs(ann - med) < 3 * sd]
            med, sd = np.median(ann), np.std(ann)
            ap = CircularAperture((xf + HALF, yf + HALF), R_AP)
            s0 = float(aperture_photometry(np.nan_to_num(st, nan=med), ap)["aperture_sum"][0])
            flux[f][k] = (s0 - med * ap.area, sd * np.sqrt(ap.area * (1 + ap.area / len(ann))) * 1.5)    # 1.5: correlated drizzle noise
    for f in MOSAIC:
        v, e = flux[f].T
        d[f"snr_{f}"] = v / e
        d[f"inst_{f}"] = np.where(v > 0, -2.5 * np.log10(np.where(v > 0, v, 1.0)), np.nan)
    info = {"shift_px": [sx, sy], "scale": {}}
    luh = load_luhman()
    i, sep, _ = sky(d["ra"], d["dec"]).match_to_catalog_sky(sky(luh["ra"], luh["dec"]))
    for f in ("F115W", "F140M", "F162M", "F182M"):
        ok = (sep.arcsec < 0.05) & (d[f"snr_{f}"] > 20) & np.isfinite(luh[f].to_numpy()[i])
        q = luh[f].to_numpy()[i][ok] - d[f"inst_{f}"].to_numpy()[ok]
        zp = float(np.median(q))
        info["scale"][f] = {"zero_point": zp, "scatter": float(1.4826 * np.median(np.abs(q - zp))), "n": int(ok.sum())}
        d[f] = d[f"inst_{f}"] + zp
        d[f"e_{f}"] = np.hypot(1.0857 / d[f"snr_{f}"], 0.03)
    d["luhman24_list"] = np.where(sep.arcsec < 0.25, luh["list"].to_numpy()[i], "")
    d["spt"] = np.where(sep.arcsec < 0.25, luh["spt"].to_numpy()[i], "")
    return d, info


def reddening_slope() -> float:
    """E(F140M-F162M)/E(F162M-F182M) from the G23 R_V = 5.5 curve at the pivot wavelengths (1.463 for R_V = 3.1)."""
    from dust_extinction.parameter_averages import G23

    a = G23(Rv=5.5)(np.array([WAVE_UM[f] for f in ("F140M", "F162M", "F182M")]) * u.micron)
    return float((a[0] - a[1]) / (a[1] - a[2]))


def spt_number(x: str) -> float:
    q = re.findall(r"([MLT])\s*(\d+(?:\.\d+)?)", str(x))
    return float(np.mean([{"M": 0, "L": 10, "T": 20}[c] + float(v) for c, v in q])) if q else np.nan


def late_type_posterior(n: int, k: int, tp: tuple, fp: tuple, n_known: int, seed: int = 17) -> dict:
    """Number of late-type objects among ``n`` measured sources of which ``k`` pass the water-band limit.

    ``tp`` and ``fp`` are the (passing, failing) counts of the known late-type objects and of the other field sources
    that calibrate the limit.  ``n_known`` of the sources have late-type spectra and bound the number from below."""
    rng = np.random.default_rng(seed)
    t, f = rng.beta(1 + tp[0], 1 + tp[1], 400), rng.beta(1 + fp[0], 1 + fp[1], 400)
    like = np.zeros(n + 1)
    for late in range(n_known, n + 1):
        j = np.arange(max(0, k - (n - late)), min(k, late) + 1)[:, None]
        like[late] = (binom.pmf(j, late, t) * binom.pmf(k - j, n - late, f)).sum(axis=0).mean()
    cdf = np.cumsum(like / like.sum())
    q = [int(np.searchsorted(cdf, x)) for x in (0.025, 0.5, 0.975)]
    return {"n": n, "pass_limit": k, "with_late_type_spectra": n_known, "late_type_p2p5_p50_p97p5": q, "fraction_p2p5_p50_p97p5": [v / n for v in q], "most_probable": int(np.argmax(like))}


def stage_nircam(out: dict) -> pd.DataFrame:
    d, info = forced_photometry()
    s = reddening_slope()
    d["W"] = (d["F140M"] - d["F162M"]) - s * (d["F162M"] - d["F182M"])
    d["e_W"] = np.sqrt(d["e_F140M"] ** 2 + ((1 + s) * d["e_F162M"]) ** 2 + (s * d["e_F182M"]) ** 2)
    good = (d["snr_F140M"] > 5) & (d["snr_F162M"] > 5) & (d["snr_F182M"] > 5) & (d["e_W"] < 0.35)
    d["sptn"] = d["spt"].map(spt_number)
    late = d[good & (d["kind"] == "T1_known") & (d["sptn"] >= 6.5)]
    cand = d[good & (d["kind"] == "T2_candidate")]
    field = d[good & (d["kind"] == "field") & (d["luhman24_list"] == "")]
    cut = 0.5 * (float(late["W"].median()) + float(field["W"].median()))

    tb = d[d["kind"] == "tier_b"].copy()
    master = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    for c in ("tile", "mag_F106", "mag_F158", "mag_F213"):
        tb[c] = master.loc[tb["source_id"], c].to_numpy()
    valid = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id")["status_tier_b_filters"]
    tb["verified"] = (valid.loc[tb["source_id"]] == "good").to_numpy()
    tb["in_nircam"] = np.isfinite(tb["snr_F162M"])
    meas = good.loc[tb.index]
    tb["water_nircam"] = np.where(~tb["in_nircam"], "outside", np.where(~meas, "not_measurable", np.where(tb["W"] > cut, "water", "no_water")))
    inm = tb[tb["in_nircam"]]
    m = inm[inm["water_nircam"].isin(["water", "no_water"])]
    nw = int((m["water_nircam"] == "water").sum())
    tpr, fpr = float((late["W"] > cut).mean()), float((field["W"] > cut).mean())
    ci = binomtest(nw, max(len(m), 1)).proportion_ci(0.95)
    # number of true late-type objects given the true- and false-positive rates of the cut
    est = (nw / max(len(m), 1) - fpr) / (tpr - fpr)
    tp, fp = (int((late["W"] > cut).sum()), int((late["W"] <= cut).sum())), (int((field["W"] > cut).sum()), int((field["W"] <= cut).sum()))
    typed = m["source_id"].isin(SPECTROSCOPIC)
    mv = m[m["verified"]]
    pct = lambda v: [float(x) for x in np.percentile(v, [16, 50, 84])] if len(v) else []  # noqa: E731
    out["nircam"] = {
        "photometry": info, "water_index": f"(F140M - F162M) - {s:.3f} (F162M - F182M)", "cut": cut,
        "W_known_M6p5_and_later": {"n": int(len(late)), "p16_p50_p84": pct(late["W"])}, "W_luhman24_candidates": {"n": int(len(cand)), "p16_p50_p84": pct(cand["W"])},
        "W_field_point_sources": {"n": int(len(field)), "p16_p50_p84": pct(field["W"])},
        "true_positive_rate": tpr, "false_positive_rate": fpr, "luhman24_candidates_above_cut": [int((cand["W"] > cut).sum()), int(len(cand))],
        "tier_b_in_mosaic": int(len(inm)), "tier_b_detected_F162M_snr5": int((inm["snr_F162M"] > 5).sum()), "tier_b_measured": int(len(m)), "tier_b_water": nw,
        "tier_b_water_fraction_95ci": [float(ci.low), float(ci.high)], "W_tier_b": {"p16_p50_p84": pct(m["W"])},
        "late_type_fraction_corrected": est, "late_type_posterior": late_type_posterior(len(m), nw, tp, fp, int(typed.sum())),
        "late_type_posterior_without_lower_bound": late_type_posterior(len(m), nw, tp, fp, 0),
        "late_type_posterior_verified_photometry": late_type_posterior(len(mv), int((mv["water_nircam"] == "water").sum()), tp, fp, int((typed & m["verified"]).sum())),
        "tier_b_by_list": {a or "not listed": {"water": int((g["water_nircam"] == "water").sum()), "no_water": int((g["water_nircam"] == "no_water").sum()), "not_measurable": int((g["water_nircam"] == "not_measurable").sum())}
                           for a, g in inm.groupby("luhman24_list")},
        "tier_b_verified": {"n_in_mosaic": int(inm["verified"].sum()), "water": int((m["verified"] & (m["water_nircam"] == "water")).sum()), "no_water": int((m["verified"] & (m["water_nircam"] == "no_water")).sum())},
    }
    r = out["nircam"]
    print("[nircam] shift/scale:", info)
    print(f"[nircam] cut {cut:.3f}: known late {r['W_known_M6p5_and_later']}, candidates {r['W_luhman24_candidates']}, field {r['W_field_point_sources']}; TPR {tpr:.2f} FPR {fpr:.2f}")
    print(f"[nircam] Tier B in mosaic {len(inm)}, detected {r['tier_b_detected_F162M_snr5']}, measured {len(m)}, water {nw}; W {r['W_tier_b']}; corrected late-type fraction {est:.2f} {r['late_type_posterior']} | verified {r['late_type_posterior_verified_photometry']}")
    print("[nircam] by list:", r["tier_b_by_list"], "| verified:", r["tier_b_verified"])
    d.drop(columns=[c for c in d if c.startswith("inst_")]).to_parquet(EXT_DIR / "nircam_forced_photometry.parquet", index=False)
    return tb


def stage_hst(out: dict, tb: pd.DataFrame) -> pd.DataFrame:
    L = [ln.rstrip("\n").split("\t") for ln in open(EXT_DIR / "robberto2020_wfc3_table2.tsv", encoding="utf-8", errors="replace") if ln.strip() and not ln.startswith("#")]
    h = pd.DataFrame([r for r in L[3:] if len(r) == len(L[0])], columns=L[0])
    for c in ("_RAJ2000", "_DEJ2000", "mag130", "e_mag130", "mag139", "e_mag139", "color", "e_color"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h = h.dropna(subset=["_RAJ2000", "_DEJ2000"]).reset_index(drop=True)
    master = pd.read_parquet(rl.MASTER_PATH)
    ref = master[master["is_clean_star"] & (master["snr_F158"] > 20)]
    dx, dy, n = tie(h["_RAJ2000"].to_numpy(), h["_DEJ2000"].to_numpy(), ref["ra"].to_numpy(), ref["dec"].to_numpy())
    hs = sky(h["_RAJ2000"] + dx / 3600 / np.cos(np.deg2rad(-5.39)), h["_DEJ2000"] + dy / 3600)
    ts = sky(tb["ra"], tb["dec"])
    i, sep, _ = ts.match_to_catalog_sky(hs)
    hit = (sep.arcsec < 0.25) & np.isfinite(h["color"].to_numpy()[i])
    for c, nme in (("mag130", "hst_F130N"), ("color", "hst_F130N_F139M"), ("e_color", "hst_F130N_F139M_err")):
        tb[nme] = np.where(hit, h[c].to_numpy()[i], np.nan)
    luh = load_luhman()
    k, sepk, _ = sky(luh["ra"], luh["dec"]).match_to_catalog_sky(hs)
    ok = (sepk.arcsec < 0.25) & np.isfinite(h["color"].to_numpy()[k]) & (h["e_color"].to_numpy()[k] < 0.15)
    t1 = pd.Series(h["color"].to_numpy()[k][ok & (luh["list"] == "T1_known").to_numpy()])
    fld = h[(h["e_color"] < 0.15) & h["mag130"].between(16, 21)]
    _, sepf, _ = sky(fld["_RAJ2000"], fld["_DEJ2000"]).match_to_catalog_sky(sky(luh["ra"], luh["dec"]))
    fc = fld.loc[sepf.arcsec > 0.4, "color"]
    cut = 0.5 * (float(fc.median()) + float(t1.median()))
    good = np.isfinite(tb["hst_F130N_F139M"]) & (tb["hst_F130N_F139M_err"] < 0.25)
    tb["water_hst"] = np.where(good, np.where(tb["hst_F130N_F139M"] < cut, "water", "no_water"), "no_measurement")
    out["hst_wfc3"] = {
        "reference": "Robberto et al. (2020), ApJ 896, 79, Table 2", "n_sources": int(len(h)), "offset_arcsec": [dx, dy], "n_tie": n,
        "median_color_field": float(fc.median()), "sd_color_field": float(1.4826 * np.median(np.abs(fc - fc.median()))), "median_color_T1_known_substellar": float(t1.median()),
        "cut": cut, "T1_below_cut": [int((t1 < cut).sum()), int(len(t1))], "field_below_cut": [int((fc < cut).sum()), int(len(fc))],
        "tier_b_matched": int(hit.sum()), "tier_b_with_color_err_lt_0p25": int(good.sum()), "tier_b_water": int((tb["water_hst"] == "water").sum()),
        "late_type_posterior": late_type_posterior(int(good.sum()), int((tb["water_hst"] == "water").sum()), (int((t1 < cut).sum()), int((t1 >= cut).sum())), (int((fc < cut).sum()), int((fc >= cut).sum())),
                                                   int((good & tb["source_id"].isin(SPECTROSCOPIC)).sum()))}
    print("[hst]", out["hst_wfc3"])

    # Tier A was selected on a 1.4 um index built with F146: test it with the same HST colour, and against the F146
    # magnitude expected from F106 and F158 (script 11)
    p11 = rl.phase("11_coadd_integrity_and_registration")
    cal = p11.calibrate_predictors(pd.read_parquet(REANALYSIS_DIR / "control" / "control_catalog.parquet"))
    ta = master[master["is_bd_h2o_cand"]].reset_index(drop=True)
    i, sep, _ = sky(ta["ra"], ta["dec"]).match_to_catalog_sky(hs)
    ok = (sep.arcsec < 0.25) & np.isfinite(h["color"].to_numpy()[i]) & (h["e_color"].to_numpy()[i] < 0.25)
    col = np.where(ok, h["color"].to_numpy()[i], np.nan)
    loss = p11.index_value(ta, "F146", "F106", "F158") - cal["F146|F106|F158"]["median"]
    st = p11.source_status(ta, p11.load_validity("science"), ("F146",))
    pd.DataFrame({"source_id": ta["source_id"], "tile": ta["tile"], "ra": ta["ra"], "dec": ta["dec"], "mag_F213": ta["mag_F213"], "dq_h2o": ta["dq_h2o"],
                  "F146_zone_status": [p11.STATUS[int(v)] for v in st], "F146_fainter_than_expected": loss, "hst_F130N": np.where(ok, h["mag130"].to_numpy()[i], np.nan),
                  "hst_F130N_F139M": col, "hst_F130N_F139M_err": np.where(ok, h["e_color"].to_numpy()[i], np.nan)}).to_csv(TABLE_DIR / "phase17_tier_a_audit.csv", index=False, float_format="%.4f")
    out["tier_a"] = {"n": int(len(ta)), "F146_zone_status": {p11.STATUS[k]: int((st == k).sum()) for k in (1, 0, -1, -2, -3)}, "F146_fainter_than_expected_median": float(np.median(loss)),
                     "F146_fainter_than_expected_min_max": [float(loss.min()), float(loss.max())], "with_hst_color": int(ok.sum()), "hst_water": int((col < cut).sum()),
                     "hst_color_median": float(np.nanmedian(col)), "source_262": {"hst_color": float(col[ta["source_id"] == 262][0]), "F146_fainter_than_expected": float(loss[(ta["source_id"] == 262).to_numpy()][0])}}
    print("[tier A]", out["tier_a"])
    return tb


def stage_monitoring(out: dict, tb: pd.DataFrame) -> None:
    """Positional match with the sources of the JWST monitoring survey (positions tied to the Roman frame first)."""
    s = pd.read_csv(EXT_DIR / "limbach2026_storm_list.csv")
    master = pd.read_parquet(rl.MASTER_PATH)
    ref = master[master["is_clean_star"] & (master["snr_F158"] > 20)]
    s = s.dropna(subset=["GO1256_RA", "GO1256_Dec"]).reset_index(drop=True)          # positions in the frame of the NIRCam mosaics used above
    ra, dec = s["GO1256_RA"].to_numpy(float), s["GO1256_Dec"].to_numpy(float)
    dx, dy, n = tie(ra, dec, ref["ra"].to_numpy(), ref["dec"].to_numpy())
    ss = sky(ra + dx / 3600 / np.cos(np.deg2rad(-5.39)), dec + dy / 3600)
    i, sep, _ = sky(tb["ra"], tb["dec"]).match_to_catalog_sky(ss)
    hit = sep.arcsec < 0.3
    _, sepm, _ = ss.match_to_catalog_sky(sky(master["ra"], master["dec"]))
    inside = tb["ra"].between(ra.min(), ra.max()) & tb["dec"].between(dec.min(), dec.max())       # its field is the central 2 arcmin
    out["limbach2026_monitoring"] = {"n_sources": int(len(s)), "dropouts_inside_its_field": int(inside.sum()), "offset_arcsec": [dx, dy], "n_tie": n, "detected_by_roman_0p3arcsec": int((sepm.arcsec < 0.3).sum()), "dropouts_matched": int(hit.sum()),
                                     "matches": [{"source_id": int(a), "storm_id": s["STORM_ID"].iloc[k], "sep_mas": round(float(q) * 1000, 1), "luhman24_list": l, "water_nircam": w}
                                                 for a, k, q, l, w in zip(tb["source_id"][hit], i[hit], sep.arcsec[hit], tb["luhman24_list"][hit], tb["water_nircam"][hit])]}
    print("[monitoring]", out["limbach2026_monitoring"])


def stage_by_place(out: dict, tb: pd.DataFrame) -> None:
    """Water-band results of the verified dropouts by skycell, and of the dropouts outside the NIRCam mosaics."""
    nir, hst = tb["water_nircam"], tb["water_hst"]
    tested = nir.isin(["water", "no_water"]) | hst.isin(["water", "no_water"])
    water = (nir == "water") | (hst == "water")
    v = tb["verified"].to_numpy(bool)
    out["verified_dropouts_by_skycell"] = {t: {"n": int(len(g)), "tested": int(tested[g.index].sum()), "water": int(water[g.index].sum()), "water_source_ids": [int(i) for i in g.loc[water[g.index], "source_id"]]}
                                           for t, g in tb[v].groupby("tile")}
    o = tb[nir == "outside"]
    h = o[o["water_hst"].isin(["water", "no_water"])]
    r, k = out["hst_wfc3"], int((h["water_hst"] == "water").sum())
    out["outside_nircam"] = {"n": int(len(o)), "tested_with_hst": int(len(h)), "water": k, "faintest_tested_F213": float(h["mag_F213"].max()),
                             "late_type_posterior": late_type_posterior(len(h), k, (r["T1_below_cut"][0], r["T1_below_cut"][1] - r["T1_below_cut"][0]),
                                                                        (r["field_below_cut"][0], r["field_below_cut"][1] - r["field_below_cut"][0]), 0)}
    print("[by place]", out["verified_dropouts_by_skycell"], out["outside_nircam"], out["nircam"]["late_type_posterior_without_lower_bound"])


def stage_completeness(out: dict) -> None:
    """Why known JWST substellar candidates detected by Roman do not enter Tier B."""
    master = pd.read_parquet(rl.MASTER_PATH).reset_index(drop=True)
    cuts = rl.tier_b_cut_table(master)
    p11 = rl.phase("11_coadd_integrity_and_registration")
    ver = p11.source_status(master, p11.load_validity("science"), p11.TIER_B_BANDS) == 1
    luh = load_luhman()
    ms = sky(master["ra"], master["dec"])
    res = {}
    for tag, g in luh.groupby("list"):
        i, sep, _ = sky(g["ra"], g["dec"]).match_to_catalog_sky(ms)
        idx = i[sep.arcsec < 0.15]
        c, m = cuts.iloc[idx], master.iloc[idx]
        faint = c["faint_f213"].to_numpy()
        first, alive = {}, np.ones(len(c), dtype=bool)
        for q in ("faint_f213", "m_f213_dered", "clean_star", "ridge", "snr_f158_f213", "core_intact", "not_sat_halo", "c35", "f062_dropout", "f062_depth", "nir_colour"):
            gone = alive & ~c[q].to_numpy()
            first[q] = int(gone.sum())
            alive &= c[q].to_numpy()
        res[tag] = {"listed": int(len(g)), "recovered_by_roman": int(len(idx)), "fainter_than_F213_20p2": int(faint.sum()), "pass_tier_b": int(m["is_pmo_dropout_cand"].sum()),
                    "removed_by_cut_in_order": first, "in_verified_area": int(ver[idx].sum()), "fainter_than_20p2_in_verified_area": int((faint & ver[idx]).sum()),
                    "fainter_than_20p2_verified_pass_tier_b": int((faint & ver[idx] & m["is_pmo_dropout_cand"].to_numpy()).sum())}
        print(f"[completeness] {tag}: {res[tag]}")
    out["completeness_for_luhman24"] = res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    if not args.skip_fetch:
        stage_fetch()
    out: dict = {}
    tb = stage_nircam(out)
    tb = stage_hst(out, tb)
    stage_by_place(out, tb)
    stage_monitoring(out, tb)
    stage_completeness(out)
    tb = tb.rename(columns={"F115W": "jwst_F115W", "F140M": "jwst_F140M", "F162M": "jwst_F162M", "F182M": "jwst_F182M", "W": "W_nircam", "e_W": "W_nircam_err"})
    cols = ["source_id", "tile", "ra", "dec", "mag_F106", "mag_F158", "mag_F213", "verified", "in_nircam", "luhman24_list", "jwst_F115W", "jwst_F140M", "jwst_F162M", "jwst_F182M",
            "W_nircam", "W_nircam_err", "water_nircam", "hst_F130N", "hst_F130N_F139M", "hst_F130N_F139M_err", "water_hst"]
    tb[cols].to_csv(TABLE_DIR / "phase17_tier_b_external_photometry.csv", index=False, float_format="%.4f")
    (TABLE_DIR / "phase17_independent_tests.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
