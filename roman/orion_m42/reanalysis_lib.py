#!/usr/bin/env python3
"""Shared machinery for the review-driven reanalysis of the Orion substellar study (scripts 09+).

It runs the published Phase 1-4 code path on arbitrary skycells and on images with injected sources:

    01 process_tile -> global aperture scales -> deduplicate/enrich -> 01b ridge veto
       -> 01c recentre + re-photometry (twice) -> 02 IR-excess flag -> 03 per-source NICER A_V -> 04 Tier A/B

Two properties matter for the review items it serves (W3, W4, W10, W11, W12, CR3):

* The functions are the ones in scripts 01-04 themselves, imported from disk, so a control field or an
  injected image goes through exactly the code that produced the published catalogue.
* Every empirical constant that those scripts derive from the science catalogue (aperture corrections, stellar
  concentration loci, photospheric IR-excess ridge, intrinsic colours, Q_H2O zero point) is frozen to its
  published value (``load_frozen``).  A control field must be judged with the science-field cuts, not with
  cuts re-tuned on itself.

Stage order.  The stored master catalogue is reproduced by one pass of 01b on the Phase-1 positions followed
by TWO passes of 01c: with that order the F062/F106/F158/F213 photometry of all 142 Tier B sources is
bit-identical to the stored values and the Tier A/B flags are recovered exactly (``self_test``).  F146 differs
for a minority of sources because the first stored 01c pass predates the wider F146 search window; F146 does
not enter the Tier B selection.

Nothing here writes to ``orion_m42_master_5band.parquet``.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from astro_models import compute_roman_extinction_ratios  # noqa: E402
from config import DERIVED_DIR, FILTERS, REANALYSIS_DIR, TABLE_DIR, TILES  # noqa: E402

N_RECENTER_PASSES = 2
MASTER_PATH = DERIVED_DIR / "orion_m42_master_5band.parquet"
_PHASES: dict = {}


def phase(stem: str):
    """Import one of the numbered phase scripts as a module (their names are not valid identifiers)."""
    if stem not in _PHASES:
        spec = importlib.util.spec_from_file_location("orion_phase_" + stem.split("_")[0], HERE / f"{stem}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PHASES[stem] = mod
    return _PHASES[stem]


def p01():
    return phase("01_astrometry_and_catalog")


def p01b():
    return phase("01b_spike_and_artifact_veto")


def p01c():
    return phase("01c_recenter_and_rephot")


def p02():
    return phase("02_cmd_yso_populations")


def p03():
    return phase("03_extinction_and_rv")


def p04():
    return phase("04_substellar_candidates")


def load_frozen() -> dict:
    """Calibration constants of the published science-field run."""
    qa = json.loads((TABLE_DIR / "phase1_qa_summary.json").read_text())
    yso = json.loads((TABLE_DIR / "phase2_yso_feedback_summary.json").read_text())["yso_stats"]
    ext = json.loads((TABLE_DIR / "phase3_extinction_rv_summary.json").read_text())["nicer_av_stats"]
    sub = json.loads((TABLE_DIR / "phase4_substellar_summary.json").read_text())["substellar_stats"]
    loci = pd.read_parquet(MASTER_PATH, columns=["c35_locus_F158", "c35_locus_F213", "c35_locus_F106"]).iloc[0]
    return {
        "global_scales": qa["global_aperture_calibration"],
        "c35_locus": {f: float(loci[f"c35_locus_{f}"]) for f in ("F158", "F213", "F106")},
        "yso": {k: float(yso[k]) for k in ("phot_ridge_delta_med", "phot_ridge_delta_mad")},
        "c0": {k: float(v) for k, v in ext["intrinsic_c0_AB"].items()},
        "q": {k: float(sub[k]) for k in ("warm_ref_q0", "warm_ref_q_mad")},
    }


# ----------------------------------------------------------------------------------------------------------
# Per-tile workers (module-level so they can be pickled for a process pool)
# ----------------------------------------------------------------------------------------------------------
def _tile_bands(tile: str, injection: dict | None) -> dict:
    raw = p01().load_tile_bands(tile)
    if injection is not None:
        from reanalysis_inject import inject_into_bands  # local import: injection is optional machinery

        inject_into_bands(raw, injection)
    return raw


def _quiet(quiet: bool):
    """The phase scripts report progress on stdout; injection runs repeat them hundreds of times."""
    return contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()


def _worker_phase1(args) -> tuple:
    tile, gaia_df, injection, quiet = args
    with _quiet(quiet):
        raw = _tile_bands(tile, injection)
        df, rep = p01().process_tile(tile, gaia_df, raw_bands=raw)
    return tile, df, rep


def _worker_post(args) -> tuple:
    """01b ridge metrics on the Phase-1 positions, then 01c recentring passes, for one tile."""
    tile, df_tile, global_scales, injection, n_recenter, quiet = args
    with _quiet(quiet):
        raw = _tile_bands(tile, injection)
        metrics = p01b().compute_spike_metrics_for_tile(df_tile, tile, raw_bands=raw)
        out = df_tile
        for _ in range(n_recenter):
            out = p01c().recenter_and_rephot_tile(out, tile, global_scales, raw_bands=raw)
    return tile, metrics, out


def run_pipeline(
    tiles: list[str],
    gaia_df: pd.DataFrame,
    frozen: dict,
    injections: dict | None = None,
    n_recenter: int = N_RECENTER_PASSES,
    workers: int = 6,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run Phases 1-4 on ``tiles`` with frozen calibration; ``injections`` maps tile -> injection spec."""
    t0 = time.time()
    injections = injections or {}
    quiet = not verbose
    with ProcessPoolExecutor(max_workers=min(workers, len(tiles))) as ex:
        res1 = list(ex.map(_worker_phase1, [(t, gaia_df, injections.get(t), quiet) for t in tiles]))
    reports = [r[2] for r in res1]
    with _quiet(quiet):
        df_all = pd.concat([r[1] for r in res1], ignore_index=True)
        df_all = p01().apply_global_aperture_scales(df_all, frozen["global_scales"])
        df = p01().deduplicate_and_enrich(df_all, gaia_df, c35_locus=frozen["c35_locus"])

    with ProcessPoolExecutor(max_workers=min(workers, len(tiles))) as ex:
        res2 = list(ex.map(
            _worker_post,
            [(t, df[df["tile"] == t], frozen["global_scales"], injections.get(t), n_recenter, quiet) for t in tiles],
        ))
    with _quiet(quiet):
        metrics = pd.concat([r[1] for r in res2]).loc[df.index]
        df = pd.concat([df.drop(columns=[c for c in metrics.columns if c in df.columns]), metrics], axis=1)
        df = p01b().apply_spike_flags(df)                  # veto uses Phase-1 positions and S/N, as published
        post = pd.concat([r[2] for r in res2]).loc[df.index]
        # 01c overwrites positions, photometry and core_nan; the ridge metrics stay those of the Phase-1 positions
        upd = post[[c for c in post.columns if c not in metrics.columns or c.startswith("core_nan_")]]
        df = pd.concat([df.drop(columns=[c for c in upd.columns if c in df.columns]), upd], axis=1).copy()
        df = p01c().refresh_colors(df)
        df = classify_and_select(df, frozen)
    if verbose:
        print(f"[run_pipeline] {len(tiles)} tiles -> {len(df):,} sources | Tier A {int(df['is_bd_h2o_cand'].sum())} | "
              f"Tier B {int(df['is_pmo_dropout_cand'].sum())} | {time.time() - t0:.0f}s", flush=True)
    return df, reports


def classify_and_select(df: pd.DataFrame, frozen: dict) -> pd.DataFrame:
    """Phases 2-4 with frozen calibration (IR-excess flag, per-source NICER A_V, Tier A/B selection)."""
    e55 = compute_roman_extinction_ratios(rv=5.5, teff_k=3500.0, av_ref=5.0, model_name="G23")
    e31 = compute_roman_extinction_ratios(rv=3.1, teff_k=3500.0, av_ref=5.0, model_name="G23")
    df, _ = p02().classify_yso_ir_excess(df, e55, e31, frozen=frozen["yso"])
    df, _ = p03().compute_nicer_av(df, rv_adopt=5.5, c0=frozen["c0"])
    e55_sel = compute_roman_extinction_ratios(rv=5.5, teff_k=3000.0, av_ref=5.0, model_name="G23")
    df, _, _, _ = p04().select_substellar_candidates(df, e55_sel, frozen=frozen["q"])
    return df


def tier_b_cut_table(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per Tier B criterion (script 04), for cut-by-cut accounting."""
    f = lambda c, v: df[c].fillna(v)  # noqa: E731
    return pd.DataFrame({
        "clean_star": df["is_clean_star"].astype(bool),
        "ridge": (f("ridge_med_det", 1.0) < 0.08) & (f("ridge_F158", 1.0) < 0.10) & (f("ridge_F213", 1.0) < 0.10),
        "snr_f158_f213": (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10),
        "core_intact": (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F158"].astype(bool)) & (~df["core_hole_F213"].astype(bool)),
        "not_sat_halo": (~df["sat_F158"]) & (~df["sat_F213"]) & (~df["halo_F158"]) & (~df["halo_F213"]),
        "c35": (df["c35_F158"] >= 0.62) & (df["c35_F158"] <= 0.96) & (df["c35_F213"] >= 0.60) & (df["c35_F213"] <= 0.96),
        "faint_f213": df["mag_F213"] >= 20.2,
        "m_f213_dered": df["M_F213_dered"] >= 11.2,
        "f062_dropout": df["cov_F062"].astype(bool) & (~(df["snr_F062"] >= 3.0)),
        "f062_depth": (df["lim3_F062"] - df["mag_F213"]) >= 2.0,
        "nir_colour": (df["col_158_213"] >= -0.30) & (df["col_158_213"] <= 2.2),
    }, index=df.index)


def self_test(workers: int = 6) -> dict:
    """Reproduce the published catalogue from the L3 coadds; raise if the Tier B sample is not recovered."""
    master = pd.read_parquet(MASTER_PATH)
    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_orion_core.parquet")
    df, _ = run_pipeline(TILES, gaia, load_frozen(), workers=workers)
    assert len(df) == len(master) and np.array_equal(df["ra"].to_numpy(), master["ra"].to_numpy()), "source list differs"
    out = {"n_sources": int(len(df))}
    for flag in ("is_spike_artifact", "is_clean_star", "is_ir_excess_yso", "is_bd_h2o_cand", "is_pmo_dropout_cand"):
        a, b = df[flag].to_numpy().astype(bool), master[flag].to_numpy().astype(bool)
        out[flag] = {"published": int(b.sum()), "reproduced": int(a.sum()), "in_both": int((a & b).sum())}
    tb = master["is_pmo_dropout_cand"].to_numpy().astype(bool)
    for filt in FILTERS:
        d = np.abs(df.loc[tb, f"mag_{filt}"].to_numpy() - master.loc[tb, f"mag_{filt}"].to_numpy())
        out[f"tier_b_mag_differs_{filt}"] = int(np.nansum(d > 0))
    assert out["is_pmo_dropout_cand"] == {"published": 142, "reproduced": 142, "in_both": 142}, out
    return out


if __name__ == "__main__":
    REANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    result = self_test()
    print(json.dumps(result, indent=2))
