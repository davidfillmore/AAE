#!/usr/bin/env python3
"""Phase 14: audit of the azimuthal ridge veto (review items Valency W3/C3 and W4/C4).

The published metric (script 01b, manuscript Eq. 1) divides the brightest of six opposite 30-degree wedge medians
by the core contrast.  The reviews ask how often the contrast is not positive, whether narrow spikes escape a
wedge median, and what the veto costs in real stars.

  contrast   re-runs Phase 1 and evaluates the metric with a reason code for every source and filter: regular,
             non-positive contrast (published rule: score 1 = veto), or indeterminate.  The published flags are
             then recomputed with a required core contrast of 3 sky sigma.  Entries that this rule leaves
             undetermined are tested for a counterpart in ground-based catalogs, which share no artifact with Roman.
  stars      false-rejection rate of injected point sources, from the forward-model runs of script 09 (the full
             pipeline on the science images), against magnitude and position.
  ridges     survival rate of injected linear features against width and signal-to-noise, for the published metric
             and for two narrower statistics (12 wedge pairs of 15 degrees; 85th percentile of the 30-degree
             wedges), each at thresholds that reject the same fraction of injected point sources.
  candidates the alternative statistics evaluated on the 142 published F062-dropouts.

Products: outputs/tables/phase14_spike_veto_audit.json.
"""
import json
import time
import warnings

import asdf
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import reanalysis_inject as ri
import reanalysis_lib as rl
from config import DERIVED_DIR, LANDMARKS, REANALYSIS_DIR, TABLE_DIR, TILES, ensure_dirs, get_l3_path

warnings.filterwarnings("ignore", category=RuntimeWarning)
BANDS = ("F062", "F106", "F158", "F213")
HALF = 13
YY, XX = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
RR = np.hypot(XX, YY)
ANG = (np.rad2deg(np.arctan2(YY, XX)) + 360.0) % 180.0
RING, CORE = (RR >= 5.0) & (RR <= 11.5), RR <= 2.2
WEDGES = {n: [RING & (ANG >= k * 180.0 / n) & (ANG < (k + 1) * 180.0 / n) for k in range(n)] for n in (6, 12)}
WIDTHS_PX = (1.5, 2.5, 4.0, 6.0)
SNRS = (10.0, 20.0, 50.0)
N_PER_TILE = 60
STATISTICS = {"published_6x30deg_median": (6, 50), "narrow_12x15deg_median": (12, 50), "p85_6x30deg": (6, 85)}


def ridge_score(stamp: np.ndarray, n_wedge: int, pct: float) -> tuple[float, float, str]:
    """(score, core contrast in sky sigma, reason) of one 27 x 27 px stamp; (6, 50) is the published metric."""
    core = stamp[CORE]
    core = core[np.isfinite(core)]
    if core.size < 8:
        return np.nan, np.nan, "indeterminate"
    need = 8 if n_wedge == 6 else 4
    vals = [stamp[w][np.isfinite(stamp[w])] for w in WEDGES[n_wedge]]
    meds = np.array([np.percentile(v, pct) if v.size >= need else np.nan for v in vals])
    if np.isfinite(meds).sum() < n_wedge - n_wedge // 6:
        return np.nan, np.nan, "indeterminate"
    s = np.sort(meds[np.isfinite(meds)])
    floor = float(np.median(s[: n_wedge // 2]))
    ring = stamp[RING]
    ring = ring[np.isfinite(ring)]
    sigma = 1.4826 * float(np.median(np.abs(ring - np.median(ring))))
    contrast = float(np.percentile(core, 90)) - floor
    if contrast <= 0:
        return 1.0, contrast / max(sigma, 1e-9), "nonpositive"
    return (float(s[-1]) - floor) / contrast, contrast / max(sigma, 1e-9), "regular"


def cut(data: np.ndarray, x: float, y: float) -> np.ndarray | None:
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    ix, iy = int(round(x)), int(round(y))
    if ix < HALF + 1 or iy < HALF + 1 or ix >= data.shape[1] - HALF - 1 or iy >= data.shape[0] - HALF - 1:
        return None
    return data[iy - HALF: iy + HALF + 1, ix - HALF: ix + HALF + 1]


def load(tile: str, filt: str, err: bool = False):
    with asdf.open(get_l3_path(tile, filt), lazy_load=True, memmap=True) as af:
        d = np.array(af["roman"]["data"], dtype=np.float32)
        return (d, np.array(af["roman"]["err"], dtype=np.float32)) if err else d


# ----------------------------------------------------------------------------------------------------------
def ground_based_matches(df: pd.DataFrame, groups: dict, mag: tuple = (16.0, 20.0), radius: float = 0.3, shift: float = 10.0) -> dict:
    """Share of each group with a HAWK-I or VISION counterpart, and the share expected by chance from shifted positions."""
    cosd = np.cos(np.deg2rad(-5.39))
    xy = lambda ra, dec: np.column_stack([np.asarray(ra, float) * cosd, np.asarray(dec, float)]) * 3600.0  # noqa: E731
    cats = [pd.read_parquet(DERIVED_DIR / "literature" / f"{n}__table_1.parquet") for n in ("drass16_hawki", "vision16_vista")]
    tree = cKDTree(np.vstack([xy(c["ra_deg"], c["dec_deg"]) for c in cats]))
    pos = xy(df["ra"], df["dec"])
    bright = df["mag_F158"].between(*mag).to_numpy()
    hit = tree.query(pos)[0] < radius
    chance = np.mean([tree.query(pos + np.array(d))[0] < radius for d in ((shift, 0), (-shift, 0), (0, shift), (0, -shift))], axis=0)
    out = {"F158_range": list(mag), "radius_arcsec": radius,
           **{k: {"n": int((g & bright).sum()), "matched": float(hit[g & bright].mean()), "expected_by_chance": float(chance[g & bright].mean())} for k, g in groups.items()}}
    # the ground-based catalogs are shallower near the Trapezium: kept sources with the radial distribution of the undetermined ones
    cell = np.digitize(np.hypot(*(pos - xy([LANDMARKS["Trapezium (θ¹ Ori C)"][0]], [LANDMARKS["Trapezium (θ¹ Ori C)"][1]])).T) / 60.0, (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)) * 10
    cell += np.digitize(df["mag_F158"].to_numpy(float), (17.0, 18.0, 19.0))
    k, u = groups["kept"] & bright, groups["undetermined"] & bright
    share = {c: hit[k & (cell == c)].mean() for c in np.unique(cell[u]) if (k & (cell == c)).any()}
    use = np.isin(cell[u], list(share))
    out["kept_at_positions_and_magnitudes_of_undetermined"] = {"matched": float(np.mean([share[c] for c in cell[u][use]])), "fraction_of_undetermined_covered": float(use.mean())}
    return out


def stage_contrast() -> dict:
    """Reason codes at the Phase-1 positions, and the published flags under a required core contrast."""
    from concurrent.futures import ProcessPoolExecutor

    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_orion_core.parquet")
    fr = rl.load_frozen()
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(rl._worker_phase1, [(t, gaia, None, True) for t in TILES]))
    with rl._quiet(True):
        df = rl.p01().apply_global_aperture_scales(pd.concat([r[1] for r in res], ignore_index=True), fr["global_scales"])
        df = rl.p01().deduplicate_and_enrich(df, gaia, c35_locus=fr["c35_locus"])
    for f in BANDS:
        score, con, why = np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), "indeterminate", dtype=object)
        for t in TILES:
            data = load(t, f)
            for i in np.where((df["tile"] == t).to_numpy())[0]:
                st = cut(data, df[f"x_{f}"].iat[i], df[f"y_{f}"].iat[i])
                if st is not None:
                    score[i], con[i], why[i] = ridge_score(st, 6, 50)
        df[f"ridge_{f}"], df[f"contrast_{f}"], df[f"reason_{f}"] = score, con, why
    master = pd.read_parquet(rl.MASTER_PATH)
    pub = rl.p01b().apply_spike_flags(df.copy())
    if not (np.array_equal(pub["is_spike_artifact"].to_numpy(bool), master["is_spike_artifact"].to_numpy(bool)) and len(pub) == len(master)):
        raise RuntimeError("published veto flags not reproduced")
    tb = master["is_pmo_dropout_cand"].to_numpy(bool)
    used = {f: (df[f"snr_{f}"] >= 6).to_numpy() & (~df[f"sat_{f}"].to_numpy(bool)) for f in BANDS}
    per_band = {f: {"n_used_in_flag": int(used[f].sum()), "nonpositive": int((used[f] & (df[f"reason_{f}"] == "nonpositive")).sum()),
                    "indeterminate": int((used[f] & (df[f"reason_{f}"] == "indeterminate")).sum()),
                    "contrast_below_3_sigma": int((used[f] & (df[f"contrast_{f}"] < 3)).sum()),
                    "nonpositive_among_tier_b": int((used[f] & tb & (df[f"reason_{f}"] == "nonpositive")).sum())} for f in BANDS}
    alt = df.copy()
    for f in BANDS:
        alt.loc[~(df[f"contrast_{f}"] >= 3.0), f"ridge_{f}"] = np.nan          # indeterminate instead of "veto"
    alt = rl.p01b().apply_spike_flags(alt)
    a, b = pub["is_spike_artifact"].to_numpy(bool), alt["is_spike_artifact"].to_numpy(bool)
    n_reg = sum(used[f] & (df[f"contrast_{f}"] >= 3).to_numpy() for f in BANDS)
    out = {"n_sources": int(len(df)), "published_vetoed": int(a.sum()), "per_filter": per_band,
           "sources_with_any_nonpositive_filter": int(np.any([used[f] & (df[f"reason_{f}"] == "nonpositive").to_numpy() for f in BANDS], axis=0).sum()),
           "vetoed_with_contrast_rule": int(b.sum()), "released_by_contrast_rule": int((a & ~b).sum()), "newly_vetoed_by_contrast_rule": int((b & ~a).sum()),
           "released_that_are_point_like": int((a & ~b & df["is_point_like"].to_numpy(bool)).sum()),
           "sources_without_any_usable_filter_under_rule": int((n_reg == 0).sum()), "tier_b_changed": int((tb & (a != b)).sum()),
           "ground_based_counterparts": ground_based_matches(df, {"kept": ~a, "undetermined": a & ~b, "rejected_with_contrast": a & b})}
    print("[contrast]", json.dumps(out))
    return out


def stage_stars() -> dict:
    """False rejection of injected point sources by the full pipeline (no added extinction, all filters detected)."""
    d = pd.concat([pd.read_parquet(p) for p in sorted((REANALYSIS_DIR / "control" / "forward" / "NONE").glob("*.parquet"))], ignore_index=True)
    c = pd.concat([pd.read_parquet(p) for p in sorted((REANALYSIS_DIR / "control" / "forward" / "closure").glob("*.parquet"))], ignore_index=True)
    out = {}
    for name, x in (("science_field", d), ("control_field", c)):
        x = x[x["matched"] & ~x["blend_lost"] & (x["rec_snr_F158"] >= 10) & (x["rec_snr_F213"] >= 10)]
        spike, cutb = x["rec_is_spike_artifact"].astype(bool), ~x["cut_ridge"].astype(bool)
        r = np.hypot((x["rec_ra"] - 83.8186) * np.cos(np.deg2rad(-5.39)), x["rec_dec"] + 5.3897) * 60.0
        rows = []
        for lo, hi in ((17, 19), (19, 20.2), (20.2, 21), (21, 22), (22, 23), (23, 24)):
            m = x["rec_mag_F213"].between(lo, hi, inclusive="left")
            rows.append({"mag": [lo, hi], "n": int(m.sum()), "vetoed_as_spike": float(spike[m].mean()), "fails_tier_b_ridge_limits": float(cutb[m].mean())})
        out[name] = {"n": int(len(x)), "vetoed_as_spike": float(spike.mean()), "fails_tier_b_ridge_limits": float(cutb.mean()), "by_magnitude": rows}
        if name == "science_field":
            out[name]["by_distance_from_trapezium"] = [{"arcmin": [lo, hi], "n": int(((r >= lo) & (r < hi)).sum()), "vetoed_as_spike": float(spike[(r >= lo) & (r < hi)].mean()),
                                                        "fails_tier_b_ridge_limits": float(cutb[(r >= lo) & (r < hi)].mean())} for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 9))]
        print(f"[stars] {name}: vetoed {spike.mean():.3f}, fails Tier B ridge limits {cutb.mean():.3f} (n={len(x)})")
    return out


def ridge_stamp(width: float, angle: float, rng: np.random.Generator, half: int = 20) -> np.ndarray:
    """Linear feature with Gaussian cross-section (FWHM ``width`` px), 24 px half-length taper and knots."""
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    u, v = x * np.cos(angle) + y * np.sin(angle), -x * np.sin(angle) + y * np.cos(angle)
    knots = 1.0 + 0.4 * np.cos(2 * np.pi * u / rng.uniform(6.0, 14.0))            # the detection sits on a knot (u = 0)
    return np.exp(-0.5 * (v / (width / 2.3548)) ** 2) * np.exp(-0.5 * (u / 24.0) ** 2) * knots


def stage_ridges() -> tuple[dict, dict]:
    """Scores of injected ridges and point sources in F106, F158 and F213 at random positions of the science tiles."""
    epsf = ri.build_epsfs(ri.load_control_catalog())
    master = pd.read_parquet(rl.MASTER_PATH)
    rng = np.random.default_rng(14)
    kinds = [("star", s) for s in SNRS] + [(w, s) for w in WIDTHS_PX for s in SNRS]
    rows = []
    for tile in TILES:
        cat = master[master["tile"] == tile]
        data = {f: load(tile, f, err=True) for f in ("F106", "F158", "F213")}
        for kind, snr in kinds:
            got = 0
            while got < N_PER_TILE:
                x0, y0 = rng.uniform(40, 4960, 2)
                if np.hypot(cat["x_gaia"] - x0, cat["y_gaia"] - y0).min() < 18:
                    continue
                ang, rec, ok = rng.uniform(0, np.pi), {}, True
                shape_seed = int(rng.integers(1 << 30))
                for f in data:
                    d, e = data[f]
                    ix, iy = int(round(x0)), int(round(y0))
                    sl = (slice(iy - 20, iy + 21), slice(ix - 20, ix + 21))
                    im, er = d[sl].astype(float), e[sl].astype(float)
                    if not np.isfinite(im).all():
                        ok = False
                        break
                    tpl = ri.render_psf(epsf[f], x0 - ix, y0 - iy) if kind == "star" else ridge_stamp(kind, ang, np.random.default_rng(shape_seed))
                    yy, xx = np.mgrid[-20:21, -20:21]
                    rr = np.hypot(xx, yy)
                    ap, ann = rr <= 3.0, (rr >= 8) & (rr <= 13)
                    sky = im[ann]
                    sd = 1.4826 * np.median(np.abs(sky - np.median(sky)))
                    noise = np.sqrt(np.nansum(er[ap] ** 2) + sd ** 2 * ap.sum())
                    amp = snr * noise / (tpl[ap].sum() - np.median(tpl[ann]) * ap.sum())
                    st = im + amp * tpl
                    net = st - np.median(st[ann])
                    rec[f"c35_{f}"] = net[ap].sum() / net[rr <= 5.0].sum()
                    for name, (nw, pct) in STATISTICS.items():
                        rec[f"{name}|{f}"] = ridge_score(st[20 - HALF: 21 + HALF, 20 - HALF: 21 + HALF], nw, pct)[0]
                if not ok:
                    continue
                rows.append({"tile": tile, "kind": str(kind), "snr": snr} | rec)
                got += 1
        print(f"[ridges] {tile} done", flush=True)
    r = pd.DataFrame(rows)
    for name in STATISTICS:
        r[f"med|{name}"] = r[[f"{name}|{f}" for f in ("F106", "F158", "F213")]].median(axis=1)
    star = r["kind"] == "star"

    def passes(name: str, scale: float) -> np.ndarray:
        """Published limits (0.18 median veto; Tier B: median < 0.08, F158 and F213 < 0.10), scaled together."""
        return ((r[f"med|{name}"] < 0.08 * scale) & (r[f"{name}|F158"] < 0.10 * scale) & (r[f"{name}|F213"] < 0.10 * scale)).to_numpy()

    scales, base_accept = {"published_6x30deg_median": 1.0}, float(passes("published_6x30deg_median", 1.0)[star].mean())
    for name in STATISTICS:
        if name not in scales:                                                     # same acceptance of point sources as published
            g = np.linspace(0.5, 12, 400)
            acc = np.array([passes(name, s)[star].mean() for s in g])
            scales[name] = float(g[np.argmin(np.abs(acc - base_accept))])
    conc = (r["c35_F158"].between(0.62, 0.96) & r["c35_F213"].between(0.60, 0.96)).to_numpy()
    out = {"n_per_cell": N_PER_TILE * len(TILES), "point_source_acceptance_at_tier_b_limits": base_accept,
           "limits": {n: {"median": 0.08 * s, "F158_F213": 0.10 * s} for n, s in scales.items()}, "veto_only_published": {}, "survival": {}}
    veto = ((r["med|published_6x30deg_median"] > 0.18) | (r["published_6x30deg_median|F213"] > 0.22) | (r["published_6x30deg_median|F158"] > 0.22)).to_numpy()
    for kind in ["star"] + [str(w) for w in WIDTHS_PX]:
        for snr in SNRS:
            m = ((r["kind"] == kind) & (r["snr"] == snr)).to_numpy()
            key = f"{'point source' if kind == 'star' else f'ridge FWHM {kind} px'} | S/N {snr:.0f}"
            out["veto_only_published"][key] = {"survives_spike_veto": float((~veto)[m].mean())}
            out["survival"][key] = {n: float(passes(n, s)[m].mean()) for n, s in scales.items()} | {
                f"{n} + concentration": float((passes(n, s) & conc)[m].mean()) for n, s in scales.items()}
    for k, v in out["survival"].items():
        print(f"  {k:34s} veto only {out['veto_only_published'][k]['survives_spike_veto']:.2f} | Tier B ridge limits " + " ".join(f"{n}={v[n]:.2f}/{v[n + ' + concentration']:.2f}" for n in STATISTICS))
    return out, scales


def stage_candidates(scales: dict) -> dict:
    master = pd.read_parquet(rl.MASTER_PATH)
    tb = master[master["is_pmo_dropout_cand"]].reset_index(drop=True)
    valid = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id")["status_tier_b_filters"]
    ver = (valid.loc[tb["source_id"]] == "good").to_numpy()
    sc = {n: np.full((len(tb), 3), np.nan) for n in STATISTICS}
    for b, f in enumerate(("F106", "F158", "F213")):
        for t in TILES:
            data = load(t, f)
            for i in np.where((tb["tile"] == t).to_numpy())[0]:
                st = cut(data, tb[f"x_{f}"].iat[i], tb[f"y_{f}"].iat[i])
                if st is None or not (tb[f"snr_{f}"].iat[i] >= 6):
                    continue
                for n, (nw, pct) in STATISTICS.items():
                    sc[n][i, b] = ridge_score(st, nw, pct)[0]
    out = {}
    for n in ("narrow_12x15deg_median", "p85_6x30deg"):
        s = scales[n]
        bad = (np.nanmedian(sc[n], axis=1) >= 0.08 * s) | (np.nan_to_num(sc[n][:, 1]) >= 0.10 * s) | (np.nan_to_num(sc[n][:, 2]) >= 0.10 * s)
        out[n] = {"rejected_of_142": int(bad.sum()), "rejected_of_verified": int((bad & ver).sum()), "n_verified": int(ver.sum()),
                  "rejected_source_ids": [int(v) for v in tb.loc[bad, "source_id"]],
                  "catches_visually_rejected": {str(k): bool(bad[(tb["source_id"] == k).to_numpy()][0]) for k in (2961, 3407, 1033, 3347)}}
        print(f"[candidates] {n}: rejects {bad.sum()} of 142 ({(bad & ver).sum()} of {ver.sum()} verified); visually rejected caught: {out[n]['catches_visually_rejected']}")
    return out


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    out = {"contrast": stage_contrast(), "injected_point_sources": stage_stars()}
    out["injected_ridges"], scales = stage_ridges()
    out["published_candidates"] = stage_candidates(scales)
    (TABLE_DIR / "phase14_spike_veto_audit.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
