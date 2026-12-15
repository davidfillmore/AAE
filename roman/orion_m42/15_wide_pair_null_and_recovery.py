#!/usr/bin/env python3
"""Phase 15: wide-pair null with the real selection function, and pair recovery (review items W12/C12, CR6).

The published test jittered the candidate positions by 5-45 arcsec without regard to the footprint or to the
position-dependent completeness, and drew the radius uniformly (which over-weights small offsets).

  null      10,000 trials per configuration.  Every displaced position must fall on the covered footprint and is
            accepted with the local completeness for faint point sources, measured with the point sources that
            script 09 injects into the science images.  Four jitter scales (uniform in area) and rotation about
            the Trapezium at fixed radius.  p = P(N_trial >= N_observed), one-sided, with its binomial error.
  recovery  artificial pairs (separation 0.2-2.6 arcsec, contrast 0-3 mag, primary magnitudes of the published
            sample) injected into the science images and passed through the frozen pipeline: fraction resolved
            into two catalogue entries and fraction with both components selected, against separation, contrast
            and distance from the Trapezium.
  limit     95% upper limit on the number of genuine pairs and on the pair fraction of the selected sample.

Products: outputs/tables/phase15_wide_pairs.json, outputs/tables/phase15_pair_recovery.csv.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import reanalysis_inject as ri
import reanalysis_lib as rl
from config import AB_ZP_NJY, DERIVED_DIR, FILTERS, REANALYSIS_DIR, TABLE_DIR, TILES, ensure_dirs

OUT_DIR = REANALYSIS_DIR / "pairs"
RA0, DEC0 = 83.8186, -5.3897
COSD = np.cos(np.deg2rad(DEC0))
SEP_RANGE = (0.25, 2.5)
N_TRIALS = 10_000
CELL = 12.0                        # arcsec, completeness map
JITTERS = {"5-20 arcsec": (5.0, 20.0), "5-45 arcsec": (5.0, 45.0), "10-60 arcsec": (10.0, 60.0), "15-90 arcsec": (15.0, 90.0)}


def to_xy(ra, dec) -> np.ndarray:
    return np.column_stack([(np.asarray(ra, float) - RA0) * COSD * 3600.0, (np.asarray(dec, float) - DEC0) * 3600.0])


class Completeness:
    """Fraction of injected F213 = 20.2-23.5 point sources that enter the catalogue with Tier B quality, on the sky."""

    def __init__(self) -> None:
        d = pd.concat([pd.read_parquet(p) for s in ("NONE", "L14_half") for p in sorted((REANALYSIS_DIR / "control" / "forward" / s).glob("*.parquet"))], ignore_index=True)
        d = d[d["active"] & d["inj_mag_F213"].between(20.2, 23.5)]
        good = np.logical_and.reduce([d[f"cut_{c}"].to_numpy() for c in ("clean_star", "ridge", "snr_f158_f213", "core_intact", "not_sat_halo", "c35")]) & ~d["blend_lost"].to_numpy()
        xy = to_xy(d["ra_inj"], d["dec_inj"])
        self.lo = xy.min(axis=0) - 2 * CELL
        n = np.ceil((xy.max(axis=0) + 2 * CELL - self.lo) / CELL).astype(int)
        e = [self.lo[i] + CELL * np.arange(n[i] + 1) for i in (0, 1)]
        tot, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=e)
        hit, _, _ = np.histogram2d(xy[good, 0], xy[good, 1], bins=e)
        tot, hit = gaussian_filter(tot, 2.0), gaussian_filter(hit, 2.0)             # 24 arcsec smoothing
        raw, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=e)
        self.inside = gaussian_filter((raw > 0).astype(float), 0.7) > 0.5
        self.c = np.where(tot > 0.05, hit / np.maximum(tot, 1e-9), 0.0)
        self.max = float(self.c[self.inside].max())

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        i = np.floor((xy - self.lo) / CELL).astype(int)
        ok = np.all((i >= 0) & (i < self.c.shape), axis=1)
        i = np.clip(i, 0, np.array(self.c.shape) - 1)
        return np.where(ok & self.inside[i[:, 0], i[:, 1]], self.c[i[:, 0], i[:, 1]] / self.max, 0.0)


def count_pairs(xy: np.ndarray) -> int:
    p = cKDTree(xy).query_pairs(SEP_RANGE[1], output_type="ndarray")
    return int((np.hypot(*(xy[p[:, 0]] - xy[p[:, 1]]).T) >= SEP_RANGE[0]).sum()) if len(p) else 0


def displaced(xy: np.ndarray, rule, comp: Completeness, rng: np.random.Generator) -> np.ndarray:
    """Move every source; redraw until the new position is covered and accepted with the local completeness."""
    out, todo = xy.copy(), np.arange(len(xy))
    for _ in range(400):
        new = rule(xy[todo], rng)
        acc = rng.uniform(size=len(todo)) < (comp(new) if comp is not None else 1.0)
        out[todo[acc]] = new[acc]
        todo = todo[~acc]
        if not len(todo):
            break
    return out


def annulus(lo: float, hi: float, uniform_radius: bool = False):
    def rule(xy, rng):
        r = rng.uniform(lo, hi, len(xy)) if uniform_radius else np.sqrt(rng.uniform(lo ** 2, hi ** 2, len(xy)))
        t = rng.uniform(0, 2 * np.pi, len(xy))
        return xy + np.column_stack([r * np.cos(t), r * np.sin(t)])
    return rule


def rotate(xy, rng):
    r, t = np.hypot(*xy.T), rng.uniform(0, 2 * np.pi, len(xy))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def stage_null() -> dict:
    master = pd.read_parquet(rl.MASTER_PATH)
    comp = Completeness()
    valid = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id")
    tb, ta = master["is_pmo_dropout_cand"].to_numpy(bool), master["is_bd_h2o_cand"].to_numpy(bool)
    ver = master["source_id"].isin(valid.index[(valid["status_tier_b_filters"] == "good") & valid["is_pmo_dropout_cand"].astype(bool)]).to_numpy()
    out = {"completeness_map": {"cell_arcsec": CELL, "max": comp.max, "median_relative_inside": float(np.median(comp.c[comp.inside] / comp.max))}, "samples": {}}
    for name, sel in (("published union (Tier A or Tier B)", ta | tb), ("Tier B", tb), ("Tier B, verified photometry", ver)):
        xy = to_xy(master.loc[sel, "ra"], master.loc[sel, "dec"])
        n_obs = count_pairs(xy)
        res = {"n_sources": int(sel.sum()), "observed_pairs": n_obs, "null": {}}
        cfg = {"published recipe (no mask, uniform radius 5-45)": (annulus(5, 45, True), None)} | {
            f"masked, {k}": (annulus(*v), comp) for k, v in JITTERS.items()} | {"masked, rotation at fixed radius": (rotate, comp)}
        for k, (rule, c) in cfg.items():
            rng = np.random.default_rng(1500 + len(res["null"]))
            cnt = np.array([count_pairs(displaced(xy, rule, c, rng)) for _ in range(N_TRIALS)])
            p = float((cnt >= n_obs).mean())
            res["null"][k] = {"mean": float(cnt.mean()), "sd": float(cnt.std()), "p_ge_observed": p, "p_error": float(np.sqrt(max(p * (1 - p), 1e-9) / N_TRIALS))}
            print(f"[null] {name:38s} {k:48s} expected {cnt.mean():.2f} +- {cnt.std():.2f}  P(N >= {n_obs}) = {p:.3f} +- {res['null'][k]['p_error']:.3f}", flush=True)
        out["samples"][name] = res
    return out


def stage_recovery(runs: int, workers: int, n_pairs: int = 1200) -> pd.DataFrame:
    """Inject pairs with the colours and primary magnitudes of the published Tier B sample."""
    p09 = rl.phase("09_contamination_control_field")
    master = pd.read_parquet(rl.MASTER_PATH)
    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_orion_core.parquet")
    ctrl = ri.load_control_catalog()
    tools = p09.Tools(TILES, master, gaia, ctrl)
    tb = master[master["is_pmo_dropout_cand"] & (master["snr_F106"] >= 3)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(runs):
        path = OUT_DIR / f"pairs_{k:02d}.parquet"
        if not path.exists():
            rng = np.random.default_rng(2500 + k)
            ra, dec = tools.fp.draw(n_pairs, rng)
            sep, dm, pa = np.exp(rng.uniform(np.log(0.2), np.log(2.6), n_pairs)), rng.uniform(0, 3, n_pairs), rng.uniform(0, 2 * np.pi, n_pairs)
            src = tb.iloc[rng.integers(0, len(tb), n_pairs)]
            m213 = src["mag_F213"].to_numpy()
            col = {f: (src[f"mag_{f}"] - src["mag_F213"]).to_numpy() for f in ("F106", "F158")} | {"F213": np.zeros(n_pairs), "F062": np.full(n_pairs, 6.0)}
            col["F146"] = col["F158"] + 0.35 * (col["F106"] - col["F158"])
            ra2, dec2 = ra + sep * np.sin(pa) / 3600 / COSD, dec + sep * np.cos(pa) / 3600
            R, D = np.concatenate([ra, ra2]), np.concatenate([dec, dec2])
            flux = {f: 10 ** (-0.4 * (np.concatenate([m213, m213 + dm]) + np.tile(col[f], 2) - AB_ZP_NJY)) for f in FILTERS}
            inj = {}
            for i, t in enumerate(TILES):
                x, y = tools.fp.pixel(t, R, D)
                ins = np.isfinite(x) & np.isfinite(y) & (x > -0.5) & (x < 4999.5) & (y > -0.5) & (y < 4999.5)
                if ins.any():
                    inj[t] = ri.make_spec(t, x[ins], y[ins], {f: flux[f][ins] for f in FILTERS}, tools.anchors[t], tools.epsfs, tools.resp, tools.frozen["global_scales"], tools.photon, seed=7000 + 11 * k + i)
            df, _ = rl.run_pipeline(TILES, gaia, tools.frozen, injections=inj, workers=workers, verbose=False)
            cuts = rl.tier_b_cut_table(df)
            q = np.logical_and.reduce([cuts[c].to_numpy() for c in p09.QUALITY_CUTS])
            tree = cKDTree(to_xy(df["ra"], df["dec"]))
            d1, j1 = tree.query(to_xy(ra, dec))
            d2, j2 = tree.query(to_xy(ra2, dec2))
            ok1, ok2 = d1 < 0.1375, d2 < 0.1375
            tbf = df["is_pmo_dropout_cand"].to_numpy(bool)
            pd.DataFrame({"sep": sep, "dm": dm, "m213": m213, "r_arcmin": np.hypot(*to_xy(ra, dec).T) / 60, "resolved": ok1 & ok2 & (j1 != j2),
                          "primary_quality": ok1 & q[j1], "both_quality": ok1 & ok2 & (j1 != j2) & q[j1] & q[j2],
                          "primary_selected": ok1 & tbf[j1], "both_selected": ok1 & ok2 & (j1 != j2) & tbf[j1] & tbf[j2]}).to_parquet(path, index=False)
            print(f"[recovery] run {k}: {n_pairs} pairs", flush=True)
        rows.append(pd.read_parquet(path))
    return pd.concat(rows, ignore_index=True)


def upper_limit(n: int, b: float, cl: float = 0.95) -> float:
    """Bayesian upper limit on a Poisson signal above known background, flat prior."""
    s = np.linspace(0, 40, 40001)
    post = np.exp(-(s + b)) * (s + b) ** n
    c = np.cumsum(post)
    return float(np.interp(cl, c / c[-1], s))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    ensure_dirs()
    t0 = time.time()
    r = stage_recovery(args.runs, args.workers)
    out = {"null_test": stage_null()}
    sb, mb, rb = (0.20, 0.30, 0.45, 0.70, 1.10, 1.70, 2.60), (0, 1, 2, 3), (0, 2, 4, 9)
    tab = []
    for a, b in zip(sb[:-1], sb[1:]):
        for c, d in zip(mb[:-1], mb[1:]):
            g = r[r["sep"].between(a, b) & r["dm"].between(c, d)]
            tab.append({"sep_lo": a, "sep_hi": b, "dm_lo": c, "dm_hi": d, "n": len(g)} | {k: round(float(g[k].mean()), 4) for k in ("resolved", "primary_quality", "both_quality", "primary_selected", "both_selected")})
    pd.DataFrame(tab).to_csv(TABLE_DIR / "phase15_pair_recovery.csv", index=False)
    use = r[r["sep"].between(*SEP_RANGE)]                                              # log-uniform separations, uniform contrast
    cond = use[use["primary_selected"]]
    eff = float(cond["both_selected"].mean())
    out["recovery"] = {
        "n_pairs": int(len(r)), "primary_magnitudes": "F213 of the published Tier B sources with an F106 detection", "separations": "log-uniform 0.2-2.6 arcsec", "contrast": "uniform 0-3 mag",
        "mean_0p25_2p5_arcsec": {k: float(use[k].mean()) for k in ("resolved", "both_quality", "both_selected")},
        "both_selected_given_primary_selected": eff,
        "by_contrast_given_primary_selected": {f"{c}-{d} mag": float(cond.loc[cond["dm"].between(c, d), "both_selected"].mean()) for c, d in zip(mb[:-1], mb[1:])},
        "by_separation_given_primary_selected": {f"{a:.2f}-{b:.2f}": float(r[r["primary_selected"] & r["sep"].between(a, b)]["both_selected"].mean()) for a, b in zip(sb[:-1], sb[1:])},
        "resolved_by_radius_arcmin": {f"{a}-{b}": float(use.loc[use["r_arcmin"].between(a, b), "resolved"].mean()) for a, b in zip(rb[:-1], rb[1:])}}
    lim = {}
    for name, s in out["null_test"]["samples"].items():
        b = s["null"]["masked, 10-60 arcsec"]["mean"]
        ul = upper_limit(s["observed_pairs"], b)
        lim[name] = {"observed": s["observed_pairs"], "chance": b, "upper_limit_pairs_95": ul, "upper_limit_completeness_corrected_95": ul / eff,
                     "upper_limit_pairs_per_selected_source_95": ul / eff / s["n_sources"]}
    out["limits"] = lim
    (TABLE_DIR / "phase15_wide_pairs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["recovery"], indent=1))
    print(json.dumps(lim, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
