#!/usr/bin/env python3
"""Phase 11: integrity of the L3 coadds and of the inter-band registration (review items W10, C10, CR3).

The Level-3 skycell coadds of a visit are drizzled from one to three input detector images.  Where the WCS of
those inputs disagree, a star lands at different mosaic positions in different inputs: its image is displaced
or doubled and, for bright stars, the outlier-rejection step removes the core.  The published pipeline fits one
smooth registration model per skycell and filter and cannot follow such discontinuities.  This script audits
that, with real stars only:

  zones     per skycell and filter, the footprints of the input images from the coadd ``context`` bit planes
            (a "zone" is a region covered by one set of inputs), and the fraction of pixels with data in
            20 px blocks (some coadds keep only isolated pixel groups over large areas).
  health    per zone, two tests with independent stars.  Position: the fraction of truth stars (stars whose flux
            in the audited filter is predicted from two OTHER filters through a reddening-free index; Gaia DR3
            stars for F062) whose published photometry in the audited filter is on the star.  Flux: the median
            residual of the published magnitudes against ground-based J, H, Ks photometry (Gaia for F062),
            relative to the zones of a single input image, which cannot contain an inter-image misalignment.
            A misaligned pair of inputs blurs or doubles every star and the fixed aperture loses the same
            fraction of the light at all magnitudes.  A zone is GOOD, MIXED, BAD or UNVERIFIED (too few stars and
            no inference from the zones that share its pairs of inputs).
  census    status of every Tier A / Tier B source, the validated area (every selection filter GOOD and
            covered), and the health of truth stars inside and outside it.
  doubles   separation of the two images of every star where inputs disagree by more than a few pixels, from the
            autocorrelation of each zone.
  withheld  five-fold cross-validation of the registration itself: the published Phase 1 code is run with a
            fifth of the reference stars withheld from every registration fit, and the withheld stars are
            then looked for at the positions the fit predicts.

Products: REANALYSIS_DIR/registration/ (zone, coverage and validity maps), outputs/tables/phase11_*.{json,csv}.
"""
import argparse
import contextlib
import io
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import asdf
import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing, distance_transform_edt
from scipy.spatial import cKDTree

import reanalysis_lib as rl
from config import CONTROL_TILES, DERIVED_DIR, FILTERS, PIXEL_SCALE_ARCSEC, REANALYSIS_DIR, TABLE_DIR, TILES, ensure_dirs, get_l3_path

REG_DIR = REANALYSIS_DIR / "registration"
BLOCK = 20                       # zone maps are stored on 20 px (1.1") blocks
NB = 5000 // BLOCK
# stellar concentration windows (control-field loci 0.846 / 0.793 / 0.748 / 0.733 / 0.727, generous bounds)
C35_WINDOW = {"F062": (0.66, 0.97), "F106": (0.62, 0.95), "F146": (0.57, 0.92), "F158": (0.57, 0.92), "F213": (0.56, 0.92)}
GOOD_FRACTION, BAD_FRACTION, MIN_TRUTH = 0.80, 0.50, 5
FLUX_GOOD_MAX, FLUX_BAD_MIN, MIN_FLUX = 0.20, 0.35, 4     # median flux loss of a zone (mag); stars needed to judge it
TIER_B_BANDS = ("F062", "F106", "F158", "F213")      # selection (F062, F158, F213) and the NICER colours
TIER_A_BANDS = ("F106", "F146", "F158", "F213")
STATUS = {1: "good", 0: "mixed", -1: "bad", -2: "unverified", -3: "no coverage"}
COVER_MIN = 0.90                 # a block counts as covered when at least this fraction of its pixels has data
# when several filters are combined the worst one decides: no coverage > bad > unverified > mixed > good
_SEVERITY = np.array([4, 2, 3, 1, 0], dtype=np.int8)       # indexed by status + 3
_BY_SEVERITY = np.array([1, 0, -2, -1, -3], dtype=np.int8)


# ----------------------------------------------------------------------------------------------------------
# Zones
# ----------------------------------------------------------------------------------------------------------
def tile_zones(tile: str) -> dict:
    """Block-level footprint code (bit mask of contributing inputs) and number of inputs, per filter."""
    out = {}
    for filt in FILTERS:
        with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
            ctx = np.asarray(af["roman"]["context"])
        ctx = ctx.reshape(-1, 5000, 5000)
        foot = np.zeros((NB, NB), dtype=np.uint64)
        shift = 0
        for plane in ctx:
            for bit in range(32):
                has = (plane >> np.uint32(bit)) & np.uint32(1)
                if not has.any():
                    continue
                blk = has.reshape(NB, BLOCK, NB, BLOCK).max(axis=(1, 3)).astype(bool)
                # outlier rejection punches holes in an input's footprint at bright stars: close them
                blk = binary_closing(np.pad(blk, 6, mode="edge"), structure=np.ones((3, 3), bool), iterations=3)[6:-6, 6:-6]
                foot |= blk.astype(np.uint64) << np.uint64(shift + bit)
            shift += 32
        out[filt] = foot
    return out


def build_zones(tiles: list[str]) -> dict:
    REG_DIR.mkdir(parents=True, exist_ok=True)
    zones = {}
    for t in tiles:
        path = REG_DIR / f"zones_{t}.npz"
        if not path.exists():
            z = tile_zones(t)
            np.savez_compressed(path, **z)
        z = np.load(path)
        zones[t] = {f: z[f] for f in FILTERS}
    return zones


def build_coverage(tiles: list[str]) -> dict:
    """Fraction of pixels with data in each block, per skycell and filter."""
    REG_DIR.mkdir(parents=True, exist_ok=True)
    cover = {}
    for t in tiles:
        path = REG_DIR / f"coverage_{t}.npz"
        if not path.exists():
            c = {}
            for filt in FILTERS:
                with asdf.open(get_l3_path(t, filt), lazy_load=True, memmap=True) as af:
                    fin = np.isfinite(np.asarray(af["roman"]["data"]))
                c[filt] = fin.reshape(NB, BLOCK, NB, BLOCK).mean(axis=(1, 3)).astype(np.float32)
            np.savez_compressed(path, **c)
        z = np.load(path)
        cover[t] = {f: z[f] for f in FILTERS}
    return cover


def zone_of(zones_tile: dict, filt: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    bx = np.clip((np.nan_to_num(np.asarray(x, float), nan=-1.0) // BLOCK).astype(int), 0, NB - 1)
    by = np.clip((np.nan_to_num(np.asarray(y, float), nan=-1.0) // BLOCK).astype(int), 0, NB - 1)
    return zones_tile[filt][by, bx]


# ----------------------------------------------------------------------------------------------------------
# Health of the published photometry at independent truth stars
# ----------------------------------------------------------------------------------------------------------
# A_band / A_Ks of the adopted law (G23, R_V = 5.5, real passbands; reanalysis_columns.BandExtinction at A_Ks = 1)
K_BAND = {"F062": 4.935, "F106": 2.851, "F146": 1.800, "F158": 1.589, "F213": 1.034}
# For each audited filter T: reference pairs (A, B), in order of preference.  The index
#   I = (T - B) - beta (A - B),   beta = (k_T - k_B) / (k_A - k_B)
# does not change with extinction, so its value for a normal star predicts the flux in T from A and B
# whatever the reddening.  F062 has no usable predictor from the infrared (the optical colours of cool stars
# span magnitudes at fixed near-infrared colour) and is audited with Gaia stars only.
PREDICTORS = {
    "F213": [("F106", "F158"), ("F146", "F158")],
    "F146": [("F106", "F158"), ("F106", "F213")],
    "F158": [("F106", "F146"), ("F106", "F213"), ("F146", "F213")],
    "F106": [("F213", "F158"), ("F062", "F158")],
}
# A flux deficit is only an unambiguous sign of lost flux where young-star astrophysics cannot mimic it: disc
# emission brightens F213 and accretion brightens F062, neither dims F213 or F146 relative to F106 and F158.
FLUX_TEST = {"F213": ("F106", "F158"), "F146": ("F106", "F158")}
DEFICIT_FAIL_MAG = 0.50          # fainter than predicted by more than this (and by > 3 sigma of the index) = flux lost
EXPECTED_SNR_MIN = 20.0
GAIA_F062_MARGIN_MAG = 1.0       # cluster members are redder than the control stars that calibrate F062(G, BP-RP)


def band_on_star(cat: pd.DataFrame, filt: str) -> np.ndarray:
    """Photometry in ``filt`` is centred on a point source: re-centred, stellar concentration, intact core."""
    lo, hi = C35_WINDOW[filt]
    return (
        cat[f"recentered_{filt}"].to_numpy().astype(bool)
        & (cat[f"c35_{filt}"].to_numpy() >= lo) & (cat[f"c35_{filt}"].to_numpy() <= hi)
        & (cat[f"core_nan_{filt}"].to_numpy() == 0)
    )


def strong_bands(cat: pd.DataFrame) -> dict:
    return {f: band_on_star(cat, f) & (cat[f"snr_{f}"].to_numpy() >= 25.0) & (~cat[f"sat_{f}"].to_numpy().astype(bool))
            & (~cat[f"halo_{f}"].to_numpy().astype(bool)) for f in FILTERS}


def index_value(cat: pd.DataFrame, t: str, a: str, b: str) -> np.ndarray:
    beta = (K_BAND[t] - K_BAND[b]) / (K_BAND[a] - K_BAND[b])
    return (cat[f"mag_{t}"] - cat[f"mag_{b}"]).to_numpy() - beta * (cat[f"mag_{a}"] - cat[f"mag_{b}"]).to_numpy()


def calibrate_predictors(control: pd.DataFrame) -> dict:
    """Median and robust scatter of each reddening-free index on the control field (every filter healthy)."""
    strong = strong_bands(control)
    cal = {"gaia_f062": None}
    for t, pairs in PREDICTORS.items():
        for a, b in pairs:
            ok = strong[t] & strong[a] & strong[b] & control["is_clean_star"].to_numpy().astype(bool)
            v = index_value(control, t, a, b)[ok]
            v = v[np.isfinite(v)]
            med = float(np.median(v))
            cal[f"{t}|{a}|{b}"] = {"median": med, "sigma": float(1.4826 * np.median(np.abs(v - med))), "n": int(len(v))}
    g = control["gaia_matched"].to_numpy().astype(bool) & strong["F062"] & np.isfinite(control["gaia_bp_rp"].to_numpy())
    col = control.loc[g, "gaia_bp_rp"].to_numpy()
    d = (control.loc[g, "mag_F062"] - control.loc[g, "gaia_phot_g_mean_mag"]).to_numpy()
    coef = np.polyfit(col, d, 1)
    res = d - np.polyval(coef, col)
    cal["gaia_f062"] = {"slope": float(coef[0]), "intercept": float(coef[1]), "sigma": float(1.4826 * np.median(np.abs(res - np.median(res)))), "n": int(g.sum())}
    return cal


def truth_and_health(cat: pd.DataFrame, cal: dict) -> pd.DataFrame:
    """Per filter: truth flag (an independent star that should be well detected), healthy flag, flux deficit.

    Healthy means that the published photometry sits on the star (S/N >= 10, re-centred, stellar
    concentration, intact core) and, where the flux can be predicted without astrophysical ambiguity
    (FLUX_TEST), that no more than DEFICIT_FAIL_MAG of it is missing.
    """
    out = pd.DataFrame(index=cat.index)
    strong = strong_bands(cat)
    for t in FILTERS:
        pred = np.full(len(cat), np.nan)
        deficit_ok = np.ones(len(cat), dtype=bool)
        deficit = np.full(len(cat), np.nan)
        if t == "F062":
            g = cat["gaia_matched"].to_numpy().astype(bool) & np.isfinite(cat["gaia_bp_rp"].to_numpy())
            c = cal["gaia_f062"]
            pred[g] = (cat["gaia_phot_g_mean_mag"].to_numpy() + c["intercept"] + c["slope"] * cat["gaia_bp_rp"].to_numpy())[g] + GAIA_F062_MARGIN_MAG
        else:
            for a, b in PREDICTORS[t]:
                c = cal[f"{t}|{a}|{b}"]
                beta = (K_BAND[t] - K_BAND[b]) / (K_BAND[a] - K_BAND[b])
                use = strong[a] & strong[b] & (~np.isfinite(pred))
                p = cat[f"mag_{b}"].to_numpy() + c["median"] + beta * (cat[f"mag_{a}"] - cat[f"mag_{b}"]).to_numpy()
                pred[use] = p[use]
                if FLUX_TEST.get(t) == (a, b):
                    meas = cat[f"mag_{t}"].to_numpy()
                    d = np.where(np.isfinite(meas), meas - p, 99.0)          # no positive flux = total loss
                    deficit[use] = d[use]
                    deficit_ok[use] = d[use] < max(DEFICIT_FAIL_MAG, 3.0 * c["sigma"])
        exp_snr = 10.0 ** (-0.4 * (pred - 31.4)) / cat[f"flux_err_{t}"].to_numpy()
        testable = cat[f"cov_{t}"].to_numpy().astype(bool) & (~cat[f"sat_{t}"].to_numpy().astype(bool)) & (~cat[f"halo_{t}"].to_numpy().astype(bool))
        truth = np.isfinite(pred) & testable & (exp_snr >= EXPECTED_SNR_MIN)
        on_star = band_on_star(cat, t) & (cat[f"snr_{t}"].to_numpy() >= 10.0)
        out[f"truth_{t}"] = truth
        out[f"on_star_{t}"] = truth & on_star
        out[f"deficit_{t}"] = np.where(truth, deficit, np.nan)
        out[f"healthy_{t}"] = truth & on_star & deficit_ok
    return out


def ground_photometry(field: str) -> list[pd.DataFrame]:
    """J, H, Ks (Vega) point-source catalogues over a field: HAWK-I and VISION (core), VISION (control)."""
    if field == "science":
        names = ("drass16_hawki__table_1.parquet", "vision16_vista__table_1.parquet")
        raw = [(pd.read_parquet(DERIVED_DIR / "literature" / n), "ra_deg", "dec_deg") for n in names]
    else:
        parts = []
        for t in CONTROL_TILES:
            lines = [ln.rstrip("\n").split("\t") for ln in open(REANALYSIS_DIR / "passbands" / "control_external" / f"vision__{t}.tsv", encoding="utf-8", errors="replace")
                     if ln.strip() and not ln.startswith("#")]
            parts.append(pd.DataFrame([r for r in lines[3:] if len(r) == len(lines[0])], columns=lines[0]))
        raw = [(pd.concat(parts, ignore_index=True), "_RAJ2000", "_DEJ2000")]
    out = []
    for d, ra, dec in raw:
        out.append(pd.DataFrame({k: pd.to_numeric(d[c], errors="coerce") for k, c in (("ra", ra), ("dec", dec), ("J", "Jmag"), ("H", "Hmag"), ("K", "Ksmag"))}).dropna().reset_index(drop=True))
    return out


def single_input(cat: pd.DataFrame, zones: dict, filt: str) -> np.ndarray:
    out = np.zeros(len(cat), dtype=bool)
    for t, idx in cat.groupby("tile").indices.items():
        z = zone_of(zones[t], filt, cat["x_gaia"].to_numpy()[idx], cat["y_gaia"].to_numpy()[idx])
        out[idx] = np.array([bin(int(v)).count("1") == 1 for v in z])
    return out


def flux_residuals(cat: pd.DataFrame, zones: dict, field: str) -> tuple[pd.DataFrame, dict]:
    """Published magnitude minus the value expected from external photometry, zero for single-input zones.

    The transformation (two colour terms for the near-infrared filters, one for F062 against Gaia) is fitted to
    the stars in single-input zones of the same field, so only differences between zones are measured.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    sky = SkyCoord(cat["ra"].to_numpy() * u.deg, cat["dec"].to_numpy() * u.deg)
    base = cat["is_clean_star"].to_numpy().astype(bool) & (cat["nn_arcsec"].to_numpy() > 0.8)
    res = {f: [] for f in FILTERS}
    info = {}
    refs = []
    for g in ground_photometry(field):
        i, sep, _ = sky.match_to_catalog_sky(SkyCoord(g["ra"].to_numpy() * u.deg, g["dec"].to_numpy() * u.deg))
        j, h, k = (g[c].to_numpy()[i] for c in ("J", "H", "K"))
        refs.append((sep.arcsec < 0.25, np.column_stack([np.ones(len(cat)), j - h, h - k]), h))
    gaia = cat["gaia_matched"].to_numpy().astype(bool) & np.isfinite(cat["gaia_bp_rp"].to_numpy())
    bp_rp = np.nan_to_num(cat["gaia_bp_rp"].to_numpy(), nan=0.0)
    g_mag = cat["gaia_phot_g_mean_mag"].to_numpy()
    for f in FILTERS:
        use = base & (cat[f"snr_{f}"].to_numpy() >= 15) & (~cat[f"sat_{f}"].to_numpy().astype(bool)) & (~cat[f"halo_{f}"].to_numpy().astype(bool)) & np.isfinite(cat[f"mag_{f}"].to_numpy())
        one = single_input(cat, zones, f)
        sets = [(gaia, np.column_stack([np.ones(len(cat)), bp_rp, bp_rp ** 2]), g_mag)] if f == "F062" else refs
        for n_set, (ok, X, ref) in enumerate(sets):
            y = cat[f"mag_{f}"].to_numpy() - ref
            s = use & ok & np.isfinite(y)
            fit = s & one
            coef = np.linalg.lstsq(X[fit], y[fit], rcond=None)[0]
            for _ in range(6):                                  # iterative 2.5 sigma clipping
                r = y - X @ coef
                sd = 1.4826 * np.median(np.abs(r[fit] - np.median(r[fit])))
                fit = s & one & (np.abs(r - np.median(r[fit])) < 2.5 * sd)
                coef = np.linalg.lstsq(X[fit], y[fit], rcond=None)[0]
            r = np.where(s, y - X @ coef, np.nan)
            res[f].append(r)
            info[f"{f}|{n_set}"] = {"n_calibrators_single_input": int(fit.sum()), "scatter_mag": float(sd), "n_stars": int(s.sum())}
    with np.errstate(all="ignore"):
        out = pd.DataFrame({f"resid_{f}": np.nanmean(np.vstack(res[f]), axis=0) for f in FILTERS}, index=cat.index)
    return out, info


def zone_health(cat: pd.DataFrame, zones: dict, tiles: list[str], cal: dict, resid: pd.DataFrame) -> pd.DataFrame:
    th = truth_and_health(cat, cal)
    rows = []
    for t in tiles:
        m = (cat["tile"] == t).to_numpy()
        c = cat[m]
        for f in FILTERS:
            zid = zone_of(zones[t], f, c["x_gaia"].to_numpy(), c["y_gaia"].to_numpy())
            truth, healthy = th.loc[m, f"truth_{f}"].to_numpy(), th.loc[m, f"healthy_{f}"].to_numpy()
            r = resid.loc[m, f"resid_{f}"].to_numpy()
            foot = zones[t][f]
            for z in np.unique(foot):
                area = float((foot == z).sum()) * (BLOCK * PIXEL_SCALE_ARCSEC / 60.0) ** 2
                s = (zid == z) & truth
                n, k = int(s.sum()), int((s & healthy).sum())
                v = r[(zid == z) & np.isfinite(r)]
                loss = float(np.median(v)) if len(v) else np.nan
                err = float(1.2533 * 1.4826 * np.median(np.abs(v - loss)) / np.sqrt(len(v))) if len(v) >= 3 else np.nan
                n_in = int(bin(int(z)).count("1"))
                pos = -2 if n < MIN_TRUTH else (1 if k / n >= GOOD_FRACTION else (-1 if k / n < BAD_FRACTION else 0))
                if n_in == 1:
                    flux = 1                                     # nothing to be misaligned with
                elif len(v) < MIN_FLUX:
                    flux = -2
                else:
                    flux = 1 if loss < FLUX_GOOD_MAX else (-1 if loss > FLUX_BAD_MIN else 0)
                status = -3 if z == 0 else int(combine([np.array([pos]), np.array([flux])])[0])
                rows.append({"tile": t, "filter": f, "zone": int(z), "n_inputs": n_in, "area_arcmin2": area,
                             "n_truth": n, "n_healthy": k, "healthy_fraction": (k / n if n else np.nan), "n_flux": int(len(v)), "flux_loss_mag": loss, "flux_loss_err": err,
                             "status_position": pos, "status_flux": flux, "status_direct": status})
    return infer_from_inputs(pd.DataFrame(rows))


def infer_from_inputs(h: pd.DataFrame) -> pd.DataFrame:
    """Give zones with too few stars the status implied by the zones that share their inputs.

    What can be wrong is the registration of one input (single-input zones test that) or the relative alignment
    of a pair of inputs (every zone that contains the pair tests it).  A GOOD zone clears all of its inputs and
    pairs; a BAD zone condemns its pair when it has only two inputs, or the only pair not already cleared.  An
    untested zone is BAD when it contains a condemned input or pair, GOOD when all of its inputs and pairs are
    cleared, and stays UNVERIFIED otherwise.
    """
    h = h.copy()
    h["status"] = h["status_direct"]
    bits_of = lambda z: [b for b in range(64) if (int(z) >> b) & 1]  # noqa: E731

    def parts(z: int) -> set:
        b = bits_of(z)
        return {(i,) for i in b} | {(i, j) for n, i in enumerate(b) for j in b[n + 1:]}

    for (t, f), g in h.groupby(["tile", "filter"]):
        good, bad = set(), set()
        for _, r in g[g["status_direct"] == 1].iterrows():
            good |= parts(r["zone"])
        changed = True
        while changed:
            changed = False
            for _, r in g[g["status_direct"] == -1].iterrows():
                p = parts(r["zone"])
                unknown = p - good - bad
                if not (p & bad):
                    pairs = {u for u in unknown if len(u) == 2}
                    culprit = unknown if len(unknown) == 1 else (pairs if len(pairs) == 1 else set())
                    if culprit:
                        bad |= culprit
                        changed = True
        for i, r in g[g["status_direct"] == -2].iterrows():
            p = parts(r["zone"])
            if p and (p & bad):
                h.loc[i, "status"] = -1
            elif p and p <= good:
                h.loc[i, "status"] = 1
        h.loc[g.index, "bad_inputs"] = "; ".join("+".join(str(b) for b in u) for u in sorted(bad))
    return h


def validity_maps(health: pd.DataFrame, zones: dict, cover: dict, tiles: list[str]) -> dict:
    """Per skycell and filter: block map of status (1 good, 0 mixed, -1 bad, -2 unverified, -3 no coverage)."""
    maps = {}
    for t in tiles:
        maps[t] = {}
        for f in FILTERS:
            h = health[(health["tile"] == t) & (health["filter"] == f)]
            lut = dict(zip(h["zone"].to_numpy().astype(np.uint64), h["status"].to_numpy()))
            foot = zones[t][f]
            st = np.full(foot.shape, -2, dtype=np.int8)
            for z, v in lut.items():
                st[foot == z] = v
            st[cover[t][f] < COVER_MIN] = -3
            maps[t][f] = st
    return maps


def combine(status_list: list) -> np.ndarray:
    """Worst status over several filters (see _SEVERITY)."""
    sev = np.max([_SEVERITY[np.asarray(st, dtype=np.int64) + 3] for st in status_list], axis=0)
    return _BY_SEVERITY[sev]


def block_index(x: np.ndarray, y: np.ndarray) -> tuple:
    bx = np.clip((np.nan_to_num(np.asarray(x, float), nan=-1.0) // BLOCK).astype(int), 0, NB - 1)
    by = np.clip((np.nan_to_num(np.asarray(y, float), nan=-1.0) // BLOCK).astype(int), 0, NB - 1)
    return by, bx


def status_at(maps_tile: dict, bands: tuple, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Worst status over ``bands`` at pixel positions (x, y) of one skycell."""
    by, bx = block_index(x, y)
    return combine([maps_tile[f][by, bx] for f in bands])


def source_status(cat: pd.DataFrame, maps: dict, bands: tuple) -> np.ndarray:
    """Worst status over ``bands`` for every catalogue source, in the skycell that supplied its photometry."""
    out = np.full(len(cat), -3, dtype=np.int8)
    for t, idx in cat.groupby("tile").indices.items():
        if t in maps:
            out[idx] = status_at(maps[t], bands, cat["x_gaia"].to_numpy()[idx], cat["y_gaia"].to_numpy()[idx])
    return out


def load_validity(field: str = "science") -> dict:
    z = np.load(REG_DIR / f"validity_{field}.npz")
    tiles = TILES if field == "science" else CONTROL_TILES
    return {t: {f: z[f"{t}:{f}"] for f in FILTERS} for t in tiles}


def stage_health() -> dict:
    control = pd.read_parquet(REANALYSIS_DIR / "control" / "control_catalog.parquet")
    cal = calibrate_predictors(control)
    out = {"predictor_calibration": cal}
    for field, tiles, cat in (("science", TILES, pd.read_parquet(rl.MASTER_PATH)), ("control", CONTROL_TILES, control)):
        zones = build_zones(tiles)
        cover = build_coverage(tiles)
        resid, info = flux_residuals(cat, zones, field)
        out[f"flux_test_{field}"] = info
        health = zone_health(cat, zones, tiles, cal, resid)
        maps = validity_maps(health, zones, cover, tiles)
        np.savez_compressed(REG_DIR / f"validity_{field}.npz", **{f"{t}:{f}": maps[t][f] for t in tiles for f in FILTERS})
        health.to_csv(TABLE_DIR / f"phase11_zone_health_{field}.csv", index=False)
        blk_area = (BLOCK * PIXEL_SCALE_ARCSEC / 60.0) ** 2
        summary = {"per_tile": {}, "per_filter": {}}
        for t in tiles:
            row = {}
            for f in FILTERS:
                st = maps[t][f]
                row[f] = {STATUS[s]: round(float((st == s).mean()), 4) for s in (1, 0, -1, -2, -3)}
            tb = combine([maps[t][f] for f in TIER_B_BANDS])
            ta = combine([maps[t][f] for f in TIER_A_BANDS])
            row["tier_b_valid_fraction"] = round(float((tb == 1).mean()), 4)
            row["tier_a_valid_fraction"] = round(float((ta == 1).mean()), 4)
            row["tier_b_valid_area_arcmin2"] = round(float((tb == 1).sum() * blk_area), 2)
            summary["per_tile"][t] = row
        th = truth_and_health(cat, cal)
        for f in FILTERS:
            per = {}
            for t in tiles:
                m = (cat["tile"] == t).to_numpy()
                n, k = int(th.loc[m, f"truth_{f}"].sum()), int(th.loc[m, f"healthy_{f}"].sum())
                per[t] = {"n_truth": n, "n_healthy": k, "fraction": round(k / n, 3) if n else None}
            summary["per_filter"][f] = per
        out[field] = summary
        print(f"\n[{field}] truth stars with healthy photometry, per skycell and filter")
        for t in tiles:
            print(f"  {t}: " + " | ".join(f"{f} {summary['per_filter'][f][t]['n_healthy']:3d}/{summary['per_filter'][f][t]['n_truth']:3d}" for f in FILTERS)
                  + f" || valid for Tier B {summary['per_tile'][t]['tier_b_valid_fraction']:.2f}, Tier A {summary['per_tile'][t]['tier_a_valid_fraction']:.2f}")
    (TABLE_DIR / "phase11_coadd_integrity_summary.json").write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------------------------------------
# Census of the published candidates and of the validated area
# ----------------------------------------------------------------------------------------------------------
def validated_masks(field: str, bands: tuple) -> dict:
    """Full-resolution boolean image per skycell: every filter of ``bands`` GOOD and covered."""
    maps = load_validity(field)
    return {t: np.repeat(np.repeat(combine([maps[t][f] for f in bands]) == 1, BLOCK, axis=0), BLOCK, axis=1) for t in maps}


def stage_census() -> dict:
    control = pd.read_parquet(REANALYSIS_DIR / "control" / "control_catalog.parquet")
    master = pd.read_parquet(rl.MASTER_PATH)
    cal = calibrate_predictors(control)
    footprint = rl.phase("09_contamination_control_field").Footprint
    out = {}
    for field, tiles, cat in (("science", TILES, master), ("control", CONTROL_TILES, control)):
        maps = load_validity(field)
        th = truth_and_health(cat, cal)
        fp = footprint(tiles)
        res = {"area_geometric_arcmin2": round(fp.area_arcmin2(), 2)}
        for name, bands, flag in (("tier_b", TIER_B_BANDS, "is_pmo_dropout_cand"), ("tier_a", TIER_A_BANDS, "is_bd_h2o_cand")):
            st = source_status(cat, maps, bands)
            sel = cat[flag].to_numpy().astype(bool)
            res[name] = {
                "bands": list(bands),
                "validated_area_arcmin2": round(fp.area_arcmin2(validated_masks(field, bands)), 2),
                "n_selected": int(sel.sum()),
                "selected_by_status": {STATUS[k]: int((sel & (st == k)).sum()) for k in (1, 0, -1, -2, -3)},
                "selected_by_tile_and_status": {
                    t: {STATUS[k]: int((sel & (st == k) & (cat["tile"] == t).to_numpy()).sum()) for k in (1, 0, -1, -2, -3)} for t in tiles},
                "validated_block_fraction_by_tile": {t: round(float((combine([maps[t][f] for f in bands]) == 1).mean()), 4) for t in tiles},
            }
            # health of the truth stars inside and outside the validated area: the audit must close on itself
            inside = st == 1
            res[name]["truth_star_health"] = {}
            for f in FILTERS:
                tr, he = th[f"truth_{f}"].to_numpy(), th[f"healthy_{f}"].to_numpy()
                res[name]["truth_star_health"][f] = {
                    "inside": [int((tr & he & inside).sum()), int((tr & inside).sum())],
                    "outside": [int((tr & he & ~inside).sum()), int((tr & ~inside).sum())],
                }
        out[field] = res
        print(f"\n[{field}] geometric area {res['area_geometric_arcmin2']} arcmin^2")
        for name in ("tier_b", "tier_a"):
            r = res[name]
            print(f"  {name}: validated area {r['validated_area_arcmin2']} arcmin^2 | selected {r['n_selected']} -> {r['selected_by_status']}")
            print("    truth stars healthy inside / outside the validated area: " + " | ".join(
                f"{f} {r['truth_star_health'][f]['inside'][0]}/{r['truth_star_health'][f]['inside'][1]} , "
                f"{r['truth_star_health'][f]['outside'][0]}/{r['truth_star_health'][f]['outside'][1]}" for f in FILTERS))
        if field == "science":
            sel = (master["is_pmo_dropout_cand"] | master["is_bd_h2o_cand"]).to_numpy().astype(bool)
            tab = master.loc[sel, ["source_id", "tile", "ra", "dec", "x_gaia", "y_gaia", "is_bd_h2o_cand", "is_pmo_dropout_cand", "mag_F213"]].copy()
            for f in FILTERS:
                tab[f"status_{f}"] = [STATUS[int(v)] for v in source_status(master, maps, (f,))[sel]]
            tab["status_tier_b_filters"] = [STATUS[int(v)] for v in source_status(master, maps, TIER_B_BANDS)[sel]]
            tab["status_tier_a_filters"] = [STATUS[int(v)] for v in source_status(master, maps, TIER_A_BANDS)[sel]]
            tab.to_csv(TABLE_DIR / "phase11_candidate_validity.csv", index=False, float_format="%.6f")
    (TABLE_DIR / "phase11_validity_census.json").write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------------------------------------
# Withheld-star cross-validation of the registration
# ----------------------------------------------------------------------------------------------------------
MERGE_RADIUS_PX = 2.2            # the published band-merging radius: a detection farther than this is not associated
HOLDOUT_CONTROL_TILES = (CONTROL_TILES[0], CONTROL_TILES[1], CONTROL_TILES[4], CONTROL_TILES[5])


def _holdout_task(args) -> pd.DataFrame:
    """Run the published Phase 1 on one skycell with fold ``fold`` of the reference stars withheld from each fit."""
    tile, fold, folds, gaia_path = args
    p = rl.p01()
    gaia = pd.read_parquet(gaia_path)
    original, original_detect = p.fit_2d_local_warp, p.detect_clean_stars
    records, counter, detections = [], [0], []

    def recording_detect(*a, **k):
        det = original_detect(*a, **k)
        detections.append(det[["x", "y"]].to_numpy(float) if len(det) else np.empty((0, 2)))
        return det

    def withholding_fit(x_ref, y_ref, x_tgt, y_tgt, max_search_px=14.0):
        i = counter[0]
        counter[0] += 1
        x_ref, y_ref = np.asarray(x_ref, float), np.asarray(y_ref, float)
        x_tgt, y_tgt = np.asarray(x_tgt, float), np.asarray(y_tgt, float)
        rng = np.random.default_rng(zlib.crc32(f"{tile}:{i}".encode()))
        held = np.zeros(len(x_ref), dtype=bool)
        held[rng.permutation(len(x_ref))[fold::folds]] = True
        model = original(x_ref[~held], y_ref[~held], x_tgt, y_tgt, max_search_px=max_search_px)
        if model["ok"] and held.any():
            px, py = p.apply_shift(x_ref[held], y_ref[held], model)
            records.append(pd.DataFrame({"call": i, "x_ref": x_ref[held], "y_ref": y_ref[held], "x_pred": px, "y_pred": py,
                                         "n_fit": model["n_fit"]}))
        return model

    p.fit_2d_local_warp, p.detect_clean_stars = withholding_fit, recording_detect
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, rep = p.process_tile(tile, gaia, raw_bands=p.load_tile_bands(tile))
    finally:
        p.fit_2d_local_warp, p.detect_clean_stars = original, original_detect
    anchor = rep["anchor_band"]
    order = ["F062", "F106"] + [b for b in ["F062", "F106", "F158", "F146", "F213"] if b != anchor]
    # a withheld star is looked for among all detections of the target filter, not only in the list of at most
    # 1,200 bright stars that the fit uses
    full = dict(zip(FILTERS, detections))
    for r in records:
        det = full[order[int(r["call"].iloc[0])]]
        d, j = cKDTree(det).query(r[["x_pred", "y_pred"]].to_numpy())
        r["dx"], r["dy"], r["sep_px"] = det[j, 0] - r["x_pred"], det[j, 1] - r["y_pred"], d
    rec = pd.concat(records, ignore_index=True)
    rec["target"] = [order[i] for i in rec["call"]]
    rec["reference"] = np.where(rec["call"] < 2, "Gaia", "previous filter")
    rec["tile"], rec["fold"], rec["anchor"] = tile, fold, anchor
    return rec


def _edge_distance_px(zone_map: np.ndarray) -> np.ndarray:
    """Distance (px) of each block from the nearest boundary between input-image footprints."""
    z = zone_map
    edge = np.zeros(z.shape, dtype=bool)
    edge[:, 1:] |= z[:, 1:] != z[:, :-1]
    edge[:, :-1] |= z[:, 1:] != z[:, :-1]
    edge[1:, :] |= z[1:, :] != z[:-1, :]
    edge[:-1, :] |= z[1:, :] != z[:-1, :]
    return distance_transform_edt(~edge) * BLOCK


DOUBLE_LAG_PX = (10.0, 60.0)     # a second image is searched between these separations (the stellar profile dominates below)
DOUBLE_MIN_SIGMA = 5.0           # height of its peak over the scatter of the autocorrelation at these lags
DOUBLE_SAME_PX = 2.5             # a separation counts when a second zone of the cluster field repeats it ...
DOUBLE_VETO = (4.0, 3.0)         # ... and no control zone has a peak of 3 sigma within 4 px of it (a feature of the stellar profile)


def double_image(hp: np.ndarray, mask: np.ndarray) -> dict:
    """Strongest compact secondary peak in the autocorrelation of a high-pass filtered image inside ``mask``."""
    from scipy.fft import irfft2, rfft2
    from scipy.ndimage import gaussian_filter

    a = np.where(mask, hp, 0.0).astype(np.float32)
    ac = irfft2(np.abs(rfft2(a, workers=2)) ** 2, s=a.shape, workers=2)
    r = int(DOUBLE_LAG_PX[1]) + 6
    ac = np.roll(ac, (r, r), axis=(0, 1))[: 2 * r + 1, : 2 * r + 1] / ac[0, 0]
    ac = ac - gaussian_filter(ac, 6.0)                                # nebular structure correlates on larger scales
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    lag = np.hypot(xx, yy)
    use = (lag >= DOUBLE_LAG_PX[0]) & (lag <= DOUBLE_LAG_PX[1])
    sd = 1.4826 * np.median(np.abs(ac[use] - np.median(ac[use])))
    j = np.argmax(np.where(use, ac, -np.inf))
    return {"dx_px": int(xx.flat[j]), "dy_px": int(yy.flat[j]), "separation_px": float(lag.flat[j]), "separation_arcsec": float(lag.flat[j] * PIXEL_SCALE_ARCSEC),
            "peak": float(ac.flat[j]), "significance": float(ac.flat[j] / sd)}


def stage_doubles(min_area: float = 0.8) -> pd.DataFrame:
    from scipy.ndimage import gaussian_filter

    health = {"science": pd.read_csv(TABLE_DIR / "phase11_zone_health_science.csv"), "control": pd.read_csv(TABLE_DIR / "phase11_zone_health_control.csv")}
    rows = []
    for field, tiles in (("science", TILES), ("control", CONTROL_TILES[:2])):
        zones = build_zones(tiles)
        for t in tiles:
            for f in FILTERS[1:]:
                h = health[field]
                h = h[(h["tile"] == t) & (h["filter"] == f) & (h["area_arcmin2"] > min_area)]
                if h.empty:
                    continue
                with asdf.open(get_l3_path(t, f), lazy_load=True, memmap=True) as af:
                    d = np.array(af["roman"]["data"], dtype=np.float32)
                fin = np.isfinite(d)
                d[~fin] = np.median(d[fin])
                hp = gaussian_filter(d, 1.2) - gaussian_filter(d, 4.0)
                sd = 1.4826 * np.median(np.abs(hp[fin]))
                hp = np.clip(hp, -5 * sd, 30 * sd) * fin
                for r in h.itertuples():
                    m = np.repeat(np.repeat(zones[t][f] == np.uint64(r.zone), BLOCK, axis=0), BLOCK, axis=1)
                    rows.append({"field": field, "tile": t, "filter": f, "zone": r.zone, "n_inputs": r.n_inputs, "area_arcmin2": r.area_arcmin2, "status": STATUS[int(r.status)],
                                 "flux_loss_mag": r.flux_loss_mag} | double_image(hp, m))
    tab = pd.DataFrame(rows)
    v = tab[["dx_px", "dy_px"]].to_numpy(float)
    dist = np.minimum(np.hypot(*(v[:, None] - v[None]).transpose(2, 0, 1)), np.hypot(*(v[:, None] + v[None]).transpose(2, 0, 1)))
    peak = (tab["significance"] >= DOUBLE_MIN_SIGMA).to_numpy()
    sci, control, band = (tab["field"] == "science").to_numpy() & (tab["n_inputs"] > 1).to_numpy(), (tab["field"] == "control").to_numpy(), tab["filter"].to_numpy()
    band = band[:, None] == band[None]
    repeated = (band & (dist < DOUBLE_SAME_PX) & (peak & sci)[None]).sum(axis=1) >= 2
    profile = (band & (dist < DOUBLE_VETO[0]) & (control & (tab["significance"] >= DOUBLE_VETO[1]).to_numpy())[None]).any(axis=1)
    tab["double_image"] = peak & sci & repeated & ~profile
    tab.to_csv(TABLE_DIR / "phase11_double_images.csv", index=False, float_format="%.4f")
    return tab


def stage_withheld(folds: int = 5, workers: int = 2) -> pd.DataFrame:
    rec_path = REG_DIR / "withheld_records.parquet"
    if rec_path.exists():
        rec = pd.read_parquet(rec_path)
    else:
        sci_gaia = str(DERIVED_DIR / "gaia_dr3_orion_core.parquet")
        ctl_gaia = str(REANALYSIS_DIR / "control" / "gaia_dr3_orion_control.parquet")
        tasks = [(t, k, folds, sci_gaia) for t in TILES for k in range(folds)]
        tasks += [(t, k, folds, ctl_gaia) for t in HOLDOUT_CONTROL_TILES for k in range(folds)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rec = pd.concat(list(ex.map(_holdout_task, tasks)), ignore_index=True)
        rec.to_parquet(rec_path, index=False)

    control = pd.read_parquet(REANALYSIS_DIR / "control" / "control_catalog.parquet")
    cal = calibrate_predictors(control)
    parts = []
    for field, tiles, cat in (("science", TILES, pd.read_parquet(rl.MASTER_PATH)), ("control", list(HOLDOUT_CONTROL_TILES), control)):
        maps, zones = load_validity(field), build_zones(list(tiles))
        th = truth_and_health(cat, cal)
        for t in tiles:
            r = rec[rec["tile"] == t].copy()
            m = (cat["tile"] == t).to_numpy()
            c, thc = cat[m].reset_index(drop=True), th[m].reset_index(drop=True)
            d, j = cKDTree(np.column_stack([c["x_gaia"], c["y_gaia"]])).query(np.column_stack([r["x_ref"], r["y_ref"]]))
            r["in_catalogue"] = d < 1.5
            r["field"] = field
            for col in ("truth", "mag", "snr", "zone_status", "edge_px"):
                r[col] = np.nan
            for f in FILTERS:
                s = (r["target"] == f).to_numpy()
                if not s.any():
                    continue
                jj = j[s]
                r.loc[s, "truth"] = thc[f"truth_{f}"].to_numpy()[jj].astype(float)
                r.loc[s, "mag"] = c[f"mag_{f}"].to_numpy()[jj]
                r.loc[s, "snr"] = c[f"snr_{f}"].to_numpy()[jj]
                by, bx = block_index(r.loc[s, "x_ref"].to_numpy(), r.loc[s, "y_ref"].to_numpy())
                r.loc[s, "zone_status"] = maps[t][f][by, bx]
                r.loc[s, "edge_px"] = _edge_distance_px(zones[t][f])[by, bx]
            parts.append(r)
    r = pd.concat(parts, ignore_index=True)
    r = r[r["in_catalogue"]]
    r["associated"] = r["sep_px"] < MERGE_RADIUS_PX
    r["resid_mas"] = r["sep_px"] * PIXEL_SCALE_ARCSEC * 1000.0

    def stats(g: pd.DataFrame) -> dict:
        near = g[g["sep_px"] < 3.2]["resid_mas"].to_numpy()
        return {"n": int(len(g)), "associated_fraction": round(float(g["associated"].mean()), 4) if len(g) else np.nan,
                "resid_median_mas": round(float(np.median(near)), 1) if len(near) else np.nan,
                "resid_p68_mas": round(float(np.percentile(near, 68)), 1) if len(near) else np.nan,
                "resid_p95_mas": round(float(np.percentile(near, 95)), 1) if len(near) else np.nan}

    rows = []
    truth = r[r["truth"] == 1.0]
    for (field, t, ref, f), g in truth.groupby(["field", "tile", "reference", "target"]):
        rows.append({"sample": "truth stars", "field": field, "tile": t, "reference": ref, "filter": f, "bin": "all"} | stats(g))
    for (field, ref, f), g in truth.groupby(["field", "reference", "target"]):
        rows.append({"sample": "truth stars", "field": field, "tile": "all", "reference": ref, "filter": f, "bin": "all"} | stats(g))
        for name, sel in (("zone good", g["zone_status"] == 1), ("zone not good", g["zone_status"] != 1),
                          ("within 100 px of an input edge", g["edge_px"] < 100), ("farther than 100 px", g["edge_px"] >= 100)):
            rows.append({"sample": "truth stars", "field": field, "tile": "all", "reference": ref, "filter": f, "bin": name} | stats(g[sel]))
    det = r[(r["snr"] >= 5) & np.isfinite(r["mag"])]
    for (field, ref, f), g in det.groupby(["field", "reference", "target"]):
        for lo, hi in ((0, 19), (19, 21), (21, 23), (23, 99)):
            rows.append({"sample": "catalogued at S/N >= 5", "field": field, "tile": "all", "reference": ref, "filter": f,
                         "bin": f"{lo} <= mag < {hi}" if lo else f"mag < {hi}"} | stats(g[(g["mag"] >= lo) & (g["mag"] < hi)]))
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLE_DIR / "phase11_withheld_registration.csv", index=False)
    return tab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="health", choices=["zones", "health", "census", "doubles", "withheld"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    ensure_dirs()
    REG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.stage == "zones":
        for name, tiles in (("science", TILES), ("control", CONTROL_TILES)):
            z = build_zones(tiles)
            build_coverage(tiles)
            for t in tiles:
                print(f"[zones] {t}: " + " | ".join(f"{f} {len(np.unique(z[t][f]))} zones" for f in FILTERS), flush=True)
    elif args.stage == "health":
        stage_health()
    elif args.stage == "census":
        stage_census()
    elif args.stage == "doubles":
        with pd.option_context("display.width", 250, "display.max_rows", 400):
            tab = stage_doubles()
            print(tab[tab["double_image"]].sort_values(["filter", "tile"]).to_string(index=False))
    else:
        tab = stage_withheld(workers=args.workers)
        with pd.option_context("display.width", 250, "display.max_rows", 400):
            print(tab[(tab["tile"] == "all") & (tab["bin"] == "all")].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
