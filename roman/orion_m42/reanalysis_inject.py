#!/usr/bin/env python3
"""Source injection for the review-driven reanalysis (scripts 09+).

* Empirical PSFs per filter, built with photutils ``EPSFBuilder`` from bright, isolated, unsaturated stars of
  the off-cloud control skycells (no nebulosity, no crowding) and stored as oversampled arrays.
* Flux calibration by construction: a source injected with total flux F is given the image-plane sum that the
  published photometry (r = 3 px aperture, 8-13 px sky annulus, global aperture scale) maps back to F.
* Inter-band placement from real stars: the position of an injected source in each filter's pixel frame is its
  Gaia-frame position plus the measured (filter - Gaia frame) offset of a nearby bright star, so the injected
  sources carry the real inter-band astrometric offsets of the commissioning mosaics rather than the
  registration model the pipeline fits.
* Photon noise of the injected flux is added with the variance-per-flux coefficient measured from the L3
  ``var_poisson`` plane.

``inject_into_bands`` is what ``reanalysis_lib`` calls inside its worker processes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import asdf
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import CONTROL_TILES, FILTERS, REANALYSIS_DIR, get_l3_path  # noqa: E402

EPSF_DIR = REANALYSIS_DIR / "epsf"
STAMP_HALF = 20            # injected stamps are 41 x 41 px (1.1" radius)
OVERSAMPLING = 2          # L3 PSFs are well sampled (FWHM 2.8-3.8 px); 2x keeps >=100 stars per sub-pixel phase
NJY_PER_MJYSR_PX = 71.080
R_CORE_PX, R_ANN_IN_PX, R_ANN_OUT_PX = 3.0, 8.0, 13.0


# ----------------------------------------------------------------------------------------------------------
# Empirical PSFs
# ----------------------------------------------------------------------------------------------------------
def build_epsfs(control_cat: pd.DataFrame, max_stars: int = 420, seed: int = 11) -> dict:
    """Build (or load) one oversampled ePSF per filter from control-field stars."""
    EPSF_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    missing = [f for f in FILTERS if not (EPSF_DIR / f"epsf_{f}.npz").exists()]
    if missing:
        from astropy.nddata import NDData
        from astropy.table import Table
        from photutils.psf import EPSFBuilder, extract_stars

        rng = np.random.default_rng(seed)
        size = 2 * STAMP_HALF + 1
        yy, xx = np.mgrid[-STAMP_HALF:STAMP_HALF + 1, -STAMP_HALF:STAMP_HALF + 1]
        rr = np.hypot(xx, yy)
        for filt in missing:
            c = control_cat
            ok = (
                c["is_clean_star"] & (c[f"snr_{filt}"] >= 80) & (~c[f"sat_{filt}"]) & (~c[f"halo_{filt}"])
                & (c[f"core_nan_{filt}"] == 0) & (~c[f"core_hole_{filt}"].astype(bool)) & c[f"recentered_{filt}"].astype(bool)
                & (c["nn_arcsec"] >= 2.5) & (c["edge_dist_px"] > 60) & (c[f"mag_{filt}"] >= 16.3)
            )
            pool = c[ok]
            if len(pool) > max_stars:
                pool = pool.sample(max_stars, random_state=int(rng.integers(1 << 30)))
            nddatas, tables, n_used = [], [], 0
            for tile, grp in pool.groupby("tile"):
                with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                    data = np.array(af["roman"]["data"], dtype=np.float64)
                keep_x, keep_y = [], []
                for x0, y0 in zip(grp[f"x_{filt}"], grp[f"y_{filt}"]):
                    ix, iy = int(round(x0)), int(round(y0))
                    st = data[iy - STAMP_HALF - 4: iy + STAMP_HALF + 5, ix - STAMP_HALF - 4: ix + STAMP_HALF + 5]
                    if st.shape != (size + 8, size + 8) or not np.all(np.isfinite(st)):
                        continue
                    # local sky from the stamp border; subtract it in place around this star only
                    yy2, xx2 = np.mgrid[-STAMP_HALF - 4:STAMP_HALF + 5, -STAMP_HALF - 4:STAMP_HALF + 5]
                    sky = float(np.median(st[np.hypot(xx2, yy2) >= STAMP_HALF]))
                    data[iy - STAMP_HALF - 4: iy + STAMP_HALF + 5, ix - STAMP_HALF - 4: ix + STAMP_HALF + 5] = st - sky
                    keep_x.append(x0)
                    keep_y.append(y0)
                if keep_x:
                    nddatas.append(NDData(data=data))
                    tables.append(Table({"x": keep_x, "y": keep_y}))
                    n_used += len(keep_x)
            stars = extract_stars(nddatas, tables, size=size)
            builder = EPSFBuilder(oversampling=OVERSAMPLING, maxiters=8, progress_bar=False)
            res = builder(stars)
            epsf = res[0] if isinstance(res, tuple) else getattr(res, "epsf", res)
            arr = np.asarray(epsf.data, dtype=np.float64)
            np.savez_compressed(EPSF_DIR / f"epsf_{filt}.npz", data=arr, oversampling=OVERSAMPLING, n_stars=n_used)
            print(f"[ePSF {filt}] built from {n_used} control stars, oversampled array {arr.shape}", flush=True)
    for filt in FILTERS:
        z = np.load(EPSF_DIR / f"epsf_{filt}.npz")
        out[filt] = {"data": z["data"], "oversampling": int(z["oversampling"]), "n_stars": int(z["n_stars"])}
    return out


def render_psf(epsf: dict, dx: float, dy: float, half: int = STAMP_HALF) -> np.ndarray:
    """Unit-sum PSF stamp for a star whose centre is offset (dx, dy) px from the stamp's central pixel."""
    arr, osf = epsf["data"], epsf["oversampling"]
    cy, cx = (arr.shape[0] - 1) / 2.0, (arr.shape[1] - 1) / 2.0
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    img = map_coordinates(arr, [(yy - dy) * osf + cy, (xx - dx) * osf + cx], order=3, mode="constant", cval=0.0)
    img = np.clip(img, 0.0, None)
    return img / img.sum()


def aperture_response(epsf: dict) -> float:
    """Fraction of a unit-sum stamp that the published r=3 px / 8-13 px-annulus photometry returns."""
    from photutils.aperture import CircularAperture, aperture_photometry

    vals = []
    yy, xx = np.mgrid[-STAMP_HALF:STAMP_HALF + 1, -STAMP_HALF:STAMP_HALF + 1]
    for dx in (-0.4, -0.2, 0.0, 0.2, 0.4):
        for dy in (-0.4, -0.2, 0.0, 0.2, 0.4):
            st = render_psf(epsf, dx, dy)
            rr = np.hypot(xx - dx, yy - dy)
            ap = CircularAperture([(STAMP_HALF + dx, STAMP_HALF + dy)], r=R_CORE_PX)
            s3 = float(aperture_photometry(st, ap)["aperture_sum"][0])
            sky = float(np.median(st[(rr >= R_ANN_IN_PX) & (rr <= R_ANN_OUT_PX)]))
            vals.append(s3 - sky * ap.area)
    return float(np.mean(vals))


def photon_coefficients(tiles: list[str]) -> dict:
    """Variance added per unit flux (both in MJy/sr) by photon noise, per tile and filter, from var_poisson."""
    EPSF_DIR.mkdir(parents=True, exist_ok=True)
    path = EPSF_DIR / "photon_coefficients.json"
    coef = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    for tile in tiles:
        for filt in FILTERS:
            key = f"{tile}:{filt}"
            if key in coef:
                continue
            with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
                d = np.asarray(af["roman"]["data"])[::7, ::7].astype(np.float64).ravel()
                v = np.asarray(af["roman"]["var_poisson"])[::7, ::7].astype(np.float64).ravel()
            ok = np.isfinite(d) & np.isfinite(v) & (v > 0)
            d, v = d[ok], v[ok]
            lo, hi = np.percentile(d, [60.0, 99.8])
            edges = np.linspace(lo, hi, 25)
            xm, ym = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = (d >= a) & (d < b)
                if sel.sum() >= 30:
                    xm.append(np.median(d[sel]))
                    ym.append(np.median(v[sel]))
            slope = float(np.polyfit(xm, ym, 1)[0]) if len(xm) >= 5 else 0.0
            coef[key] = max(slope, 0.0)
            changed = True
    if changed:
        path.write_text(json.dumps(coef, indent=1))
    return coef


# ----------------------------------------------------------------------------------------------------------
# Real inter-band offsets
# ----------------------------------------------------------------------------------------------------------
class BandAnchors:
    """Measured (filter frame - Gaia frame) offsets of bright stars in one tile."""

    def __init__(self, cat_tile: pd.DataFrame, min_snr: float = 20.0):
        self.trees, self.offsets = {}, {}
        for filt in FILTERS:
            ok = (
                (cat_tile[f"snr_{filt}"] >= min_snr) & cat_tile[f"recentered_{filt}"].astype(bool) & (~cat_tile[f"sat_{filt}"])
                & (cat_tile[f"core_nan_{filt}"] == 0) & cat_tile["is_clean_star"] & (cat_tile["nn_arcsec"] > 0.6)
                & np.isfinite(cat_tile[f"x_{filt}"]) & np.isfinite(cat_tile["x_gaia"])
            )
            a = cat_tile[ok]
            xy = np.column_stack([a["x_gaia"].to_numpy(), a["y_gaia"].to_numpy()])
            off = np.column_stack([a[f"x_{filt}"].to_numpy() - xy[:, 0], a[f"y_{filt}"].to_numpy() - xy[:, 1]])
            # discard gross mismatches (a recentre that locked onto a neighbour) relative to the local median
            if len(a) >= 8:
                tree = cKDTree(xy)
                _, idx = tree.query(xy, k=min(8, len(a)))
                loc = np.median(off[idx], axis=1)
                good = np.hypot(*(off - loc).T) < 1.5
                xy, off = xy[good], off[good]
            self.trees[filt] = cKDTree(xy) if len(xy) else None
            self.offsets[filt] = off

    def band_positions(self, x_g: np.ndarray, y_g: np.ndarray, rng: np.random.Generator, k: int = 3) -> dict:
        out = {}
        for filt in FILTERS:
            tree, off = self.trees[filt], self.offsets[filt]
            if tree is None or len(off) == 0:
                out[filt] = (x_g.copy(), y_g.copy())
                continue
            kk = min(k, len(off))
            _, idx = tree.query(np.column_stack([x_g, y_g]), k=kk)
            idx = idx.reshape(len(x_g), kk)
            pick = idx[np.arange(len(x_g)), rng.integers(0, kk, size=len(x_g))]
            out[filt] = (x_g + off[pick, 0], y_g + off[pick, 1])
        return out


# ----------------------------------------------------------------------------------------------------------
# Injection
# ----------------------------------------------------------------------------------------------------------
def make_spec(
    tile: str,
    x_g: np.ndarray,
    y_g: np.ndarray,
    flux_njy: dict,
    anchors: BandAnchors,
    epsfs: dict,
    responses: dict,
    global_scales: dict,
    photon_coef: dict,
    seed: int,
    extras: list | None = None,
) -> dict:
    """Injection specification for one tile.  ``flux_njy`` maps filter -> array of total fluxes (nJy)."""
    rng = np.random.default_rng(seed)
    pos = anchors.band_positions(np.asarray(x_g, float), np.asarray(y_g, float), rng)
    sources = {}
    for filt in FILTERS:
        scale = float(global_scales[filt]["scale_njy_per_mjysr"])
        image_sum = np.clip(np.asarray(flux_njy[filt], float), 0.0, None) / (responses[filt] * scale)
        sources[filt] = {"x": pos[filt][0], "y": pos[filt][1], "sum": image_sum}
    return {
        "tile": tile,
        "sources": sources,
        "epsf": {f: epsfs[f] for f in FILTERS},
        "photon_b": {f: float(photon_coef.get(f"{tile}:{f}", 0.0)) for f in FILTERS},
        "seed": int(seed),
        "extras": extras or [],
    }


def inject_into_bands(raw: dict, spec: dict) -> None:
    """Add the sources of ``spec`` to ``raw[filter]["data"]`` (and their photon variance to ``err``) in place."""
    rng = np.random.default_rng(spec["seed"] + 7919)
    half = STAMP_HALF
    for filt in FILTERS:
        data = np.array(raw[filt]["data"], dtype=np.float32, copy=True)
        var = np.array(raw[filt]["err"], dtype=np.float64, copy=True) ** 2
        h, w = data.shape
        b = spec["photon_b"][filt]
        src = spec["sources"][filt]
        for x0, y0, s in zip(src["x"], src["y"], src["sum"]):
            if not (np.isfinite(x0) and np.isfinite(y0)) or s <= 0:
                continue
            ix, iy = int(round(x0)), int(round(y0))
            if ix < half or iy < half or ix >= w - half or iy >= h - half:
                continue
            st = render_psf(spec["epsf"][filt], x0 - ix, y0 - iy) * s
            _add(data, var, st, ix, iy, b, rng)
        for ex in spec["extras"]:
            if ex["filter"] != filt:
                continue
            st = np.asarray(ex["stamp"], dtype=np.float64)
            hy, hx = st.shape[0] // 2, st.shape[1] // 2
            ix, iy = int(ex["ix"]), int(ex["iy"])
            if ix < hx or iy < hy or ix >= w - hx or iy >= h - hy:
                continue
            _add(data, var, st, ix, iy, b, rng)
        raw[filt]["data"] = data
        raw[filt]["err"] = np.sqrt(var).astype(np.float32)


def _add(data: np.ndarray, var: np.ndarray, st: np.ndarray, ix: int, iy: int, b: float, rng: np.random.Generator) -> None:
    hy, hx = st.shape[0] // 2, st.shape[1] // 2
    sl = (slice(iy - hy, iy + hy + 1), slice(ix - hx, ix + hx + 1))
    pv = b * np.clip(st, 0.0, None)
    noise = rng.normal(0.0, 1.0, size=st.shape) * np.sqrt(pv) if b > 0 else 0.0
    data[sl] += (st + noise).astype(np.float32)
    var[sl] += pv


def load_control_catalog() -> pd.DataFrame:
    return pd.read_parquet(REANALYSIS_DIR / "control" / "control_catalog.parquet")


if __name__ == "__main__":
    cat = load_control_catalog()
    psfs = build_epsfs(cat)
    for f in FILTERS:
        print(f, "n_stars", psfs[f]["n_stars"], "aperture response", round(aperture_response(psfs[f]), 4))
    print({k: round(v, 6) for k, v in list(photon_coefficients(CONTROL_TILES[:1]).items())})
