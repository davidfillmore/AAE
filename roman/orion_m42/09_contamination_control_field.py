#!/usr/bin/env python3
"""Phase 9: contamination of the F062-dropout sample measured on off-cloud control skycells.

Review items: Valency W11/C11 (archival non-matches do not quantify contamination) and internal CR3
(the evidence favours low purity).  Stages, each cached under REANALYSIS_DIR/control/:

  catalog   run the published Phase 1-4 code path with frozen science-field calibration on the eight
            off-cloud control skycells selected by 09a_select_control_field.py (same program, RomanCAL
            1.2.0, same filters, 548-738 s) and apply the identical Tier A / Tier B cuts.
  geometry  effective areas (five-band coverage) of the control and science footprints.
  closure   inject the control parent sample back into the control images at random positions with no
            added extinction and re-run the pipeline.  The fraction that passes the quality cuts again is the
            completeness of the parent sample, by which every parent is weighted at its own magnitude.
  forward   redden every control parent by a multiple of the mapped dust column at a random verified position
            of the science footprint, inject it into the science images in all five bands and re-run the
            frozen pipeline.  Templates: Lombardi et al. (2014) dust emission (R_V = 5.5 and 3.1) and
            Scandariato et al. (2011) background stars, each for a grid of multiples, and no cloud.
  summary   the multiple of the mapped column is inferred in each skycell from the near-infrared COLOURS of
            the faint point sources there; the NUMBER of F062-dropouts expected behind that column is then
            compared with the number observed.  Known and candidate members are left out of the inference.
            Also: colours by skycell, other faint point sources, magnitudes, radius, injected dropouts.
  mock      the same inference applied to samples with known column and known number of added members, drawn from
            a realization that is left out of the model.

The parent sample is every control source that is point-like under the Tier A/B morphology cuts at control
depth; the brightness, dereddened-magnitude, colour and F062-dropout cuts are applied only after reddening
and re-measurement in the science images, because all of them change behind the cloud.
"""
import argparse
import json
import time
from pathlib import Path

import asdf
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

import reanalysis_columns as rc
import reanalysis_inject as ri
import reanalysis_lib as rl
from config import (
    AB_ZP_NJY, CONTROL_TILES, CONTROL_TILES_EAST, CONTROL_TILES_WEST, DERIVED_DIR, FILTERS, PIXEL_SCALE_ARCSEC,
    REANALYSIS_DIR, TABLE_DIR, TILES, ensure_dirs, get_l3_path,
)

CONTROL_DIR = REANALYSIS_DIR / "control"
FORWARD_DIR = CONTROL_DIR / "forward"
MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "wfi_science_catalog.json"
NPIX = 5000
EDGE_MARGIN_PX = 30          # parents and injected positions keep this distance from a skycell edge
MATCH_ARCSEC = 2.5 * PIXEL_SCALE_ARCSEC
BLEND_ARCSEC = 3.0 * PIXEL_SCALE_ARCSEC
HOPELESS_MAG = 25.5          # a parent fainter than this in F213 after reddening cannot reach S/N = 10

CROWD_ARCSEC = 1.0           # injected sources closer than this to another one are left out of the estimate
MAG_LO, MAG_HI = 20.2, 24.0  # F213 range of the Tier B sample

# Dust behind the cluster: spatial template, law that reddens the injected sources (R_V, dust_extinction model)
# and the multiples of the mapped column that are simulated.
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
FAMILIES = {
    "L14": {"model": "L14", "law": (5.5, "G23"), "label": "dust emission (Lombardi et al. 2014), R_V = 5.5"},
    "S11": {"model": "S11", "law": (5.5, "G23"), "label": "background stars (Scandariato et al. 2011), R_V = 5.5"},
    "L14_RV31": {"model": "L14", "law": (3.1, "G23"), "label": "dust emission (Lombardi et al. 2014), R_V = 3.1"},
}
NODES = {"NONE": ("L14", 0.0)} | {f"{fam}_x{sc:.2f}": (fam, sc) for fam in FAMILIES for sc in SCALES}
REC_COLS = (
    ["tile", "is_pmo_dropout_cand", "is_bd_h2o_cand", "is_clean_star", "is_spike_artifact", "is_ir_excess_yso",
     "clean_4nir_substellar_pool", "av_nicer", "M_F213_dered", "dq_h2o", "dq_h2o_snr", "lim3_F062", "nn_arcsec",
     "ridge_med_det", "x_gaia", "y_gaia", "ra", "dec"]
    + [f"mag_{f}" for f in FILTERS] + [f"snr_{f}" for f in FILTERS] + [f"c35_{f}" for f in ("F146", "F158", "F213")]
    + [f"x_{f}" for f in FILTERS] + [f"y_{f}" for f in FILTERS] + [f"recentered_{f}" for f in FILTERS]
)


# ----------------------------------------------------------------------------------------------------------
# Control catalogue
# ----------------------------------------------------------------------------------------------------------
def control_tile_centres() -> dict:
    files = json.loads(MANIFEST.read_text())["files"]
    out = {}
    for f in files:
        if f.get("target") == "orion" and f.get("level") == "L3_control" and f["s3_key"].endswith("_coadd.asdf"):
            out.setdefault(f["tile"], {"ra": f["ra_center"], "dec": f["dec_center"], "exptime": {}})["exptime"][f["filter"]] = f["exptime"]
    return out


def fetch_control_gaia() -> pd.DataFrame:
    """Gaia DR3 over the control skycells, propagated to the Roman epoch exactly as for the core (script 00)."""
    centres = control_tile_centres()
    half = 0.5 * NPIX * PIXEL_SCALE_ARCSEC / 3600.0 + 0.01
    boxes = []
    for tile in CONTROL_TILES:
        c = centres[tile]
        dra = half / np.cos(np.deg2rad(c["dec"]))
        boxes.append({"ra_min": round(c["ra"] - dra, 5), "ra_max": round(c["ra"] + dra, 5),
                      "dec_min": round(c["dec"] - half, 5), "dec_max": round(c["dec"] + half, 5)})
    return rl.phase("00_fetch_gaia_and_calib").fetch_gaia_dr3(CONTROL_DIR / "gaia_dr3_orion_control.csv", bboxes=boxes)


def build_control_catalog(workers: int) -> pd.DataFrame:
    out = CONTROL_DIR / "control_catalog.parquet"
    if out.exists():
        return pd.read_parquet(out)
    gaia = fetch_control_gaia()
    df, reports = rl.run_pipeline(CONTROL_TILES, gaia, rl.load_frozen(), workers=workers)
    df["field"] = np.where(df["tile"].isin(CONTROL_TILES_EAST), "east", "west")
    df.to_parquet(out, index=False)
    (CONTROL_DIR / "control_phase1_reports.json").write_text(json.dumps(reports, indent=1, default=float))
    return df


# ----------------------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------------------
class Footprint:
    """Union of skycells: uniform random sky positions, pixel coordinates in each skycell, and area."""

    def __init__(self, tiles: list[str], margin: int = EDGE_MARGIN_PX) -> None:
        self.tiles, self.margin = list(tiles), margin
        self.wcs = {}
        for t in self.tiles:
            with asdf.open(get_l3_path(t, "F062"), lazy_load=True, memmap=True) as af:
                self.wcs[t] = af["roman"]["meta"]["wcs"]          # the pipeline's Gaia-locked frame is the F062 grid

    def pixel(self, tile: str, ra: np.ndarray, dec: np.ndarray) -> tuple:
        x, y = self.wcs[tile].world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float))
        return np.asarray(x, float), np.asarray(y, float)

    def inside(self, tile: str, ra: np.ndarray, dec: np.ndarray, margin: float | None = None) -> np.ndarray:
        m = self.margin if margin is None else margin
        x, y = self.pixel(tile, ra, dec)
        return np.isfinite(x) & np.isfinite(y) & (x >= m) & (x <= NPIX - 1 - m) & (y >= m) & (y <= NPIX - 1 - m)

    def multiplicity(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        return sum(self.inside(t, ra, dec).astype(int) for t in self.tiles)

    def _propose(self, n: int, rng: np.random.Generator) -> tuple:
        ti = rng.integers(0, len(self.tiles), n)
        x = rng.uniform(self.margin, NPIX - 1 - self.margin, n)
        y = rng.uniform(self.margin, NPIX - 1 - self.margin, n)
        ra, dec = np.empty(n), np.empty(n)
        for i, t in enumerate(self.tiles):
            s = ti == i
            if s.any():
                r, d = self.wcs[t].pixel_to_world_values(x[s], y[s])
                ra[s], dec[s] = r, d
        return ra, dec

    def draw(self, n: int, rng: np.random.Generator) -> tuple:
        """``n`` positions uniform over the union (a point covered by k skycells is kept with probability 1/k)."""
        ras, decs, got = [], [], 0
        while got < n:
            ra, dec = self._propose(int(1.3 * (n - got)) + 64, rng)
            keep = rng.uniform(size=len(ra)) < 1.0 / np.maximum(self.multiplicity(ra, dec), 1)
            ras.append(ra[keep])
            decs.append(dec[keep])
            got += int(keep.sum())
        return np.concatenate(ras)[:n], np.concatenate(decs)[:n]

    def area_arcmin2(self, masks: dict | None = None, n: int = 600_000, seed: int = 3) -> float:
        """Area of the union; with ``masks`` (tile -> boolean image) only where at least one skycell is unmasked."""
        rng = np.random.default_rng(seed)
        ra, dec = self._propose(n, rng)
        mult = np.maximum(self.multiplicity(ra, dec), 1)
        w = 1.0 / mult
        if masks is not None:
            good = np.zeros(n, dtype=bool)
            for t in self.tiles:
                x, y = self.pixel(t, ra, dec)
                ins = self.inside(t, ra, dec)
                ix = np.clip(np.round(x[ins]).astype(int), 0, NPIX - 1)
                iy = np.clip(np.round(y[ins]).astype(int), 0, NPIX - 1)
                g = np.zeros(n, dtype=bool)
                g[np.where(ins)[0]] = masks[t][iy, ix]
                good |= g
            w = w * good
        side = (NPIX - 1 - 2 * self.margin) * PIXEL_SCALE_ARCSEC / 60.0
        return float(len(self.tiles) * side * side * np.mean(w))


def coverage_masks(tiles: list[str]) -> tuple[dict, dict, dict]:
    """Per skycell: boolean images of five-band and of F062+F158+F213 coverage, and coverage fractions."""
    all5, sel, frac = {}, {}, {}
    for t in tiles:
        fin = {}
        for f in FILTERS:
            with asdf.open(get_l3_path(t, f), lazy_load=True, memmap=True) as af:
                fin[f] = np.isfinite(np.asarray(af["roman"]["data"]))
        all5[t] = np.logical_and.reduce([fin[f] for f in FILTERS])
        sel[t] = fin["F062"] & fin["F158"] & fin["F213"]
        frac[t] = {f: float(fin[f].mean()) for f in FILTERS} | {"all5": float(all5[t].mean())}
    return all5, sel, frac


def build_geometry() -> dict:
    out = CONTROL_DIR / "geometry.json"
    if out.exists():
        return json.loads(out.read_text())
    geo = {"edge_margin_px": EDGE_MARGIN_PX}
    for name, tiles in (("science", TILES), ("control", CONTROL_TILES), ("control_east", CONTROL_TILES_EAST), ("control_west", CONTROL_TILES_WEST)):
        fp = Footprint(tiles)
        all5, sel, frac = coverage_masks(tiles)
        geo[name] = {
            "tiles": tiles,
            "area_geometric_arcmin2": fp.area_arcmin2(),
            "area_five_band_arcmin2": fp.area_arcmin2(all5),
            "area_f062_f158_f213_arcmin2": fp.area_arcmin2(sel),
            "coverage_fraction": frac,
        }
        print(f"[geometry] {name}: geometric {geo[name]['area_geometric_arcmin2']:.2f} | five-band {geo[name]['area_five_band_arcmin2']:.2f} | "
              f"F062+F158+F213 {geo[name]['area_f062_f158_f213_arcmin2']:.2f} arcmin^2", flush=True)
    out.write_text(json.dumps(geo, indent=1))
    return geo


# ----------------------------------------------------------------------------------------------------------
# Parent sample
# ----------------------------------------------------------------------------------------------------------
def morphology_pass(df: pd.DataFrame) -> pd.Series:
    """Point-source and data-quality cuts shared by Tier A and Tier B (union of their concentration windows)."""
    f = lambda c, v: df[c].fillna(v)  # noqa: E731
    return (
        df["is_clean_star"].astype(bool)
        & (f("ridge_med_det", 1.0) < 0.08) & (f("ridge_F158", 1.0) < 0.10) & (f("ridge_F213", 1.0) < 0.10)
        & (df["snr_F158"] >= 10) & (df["snr_F213"] >= 10)
        & (df["core_nan_F158"] == 0) & (df["core_nan_F213"] == 0)
        & (~df["core_hole_F158"].astype(bool)) & (~df["core_hole_F213"].astype(bool))
        & (~df["sat_F158"]) & (~df["sat_F213"]) & (~df["halo_F158"]) & (~df["halo_F213"])
        & (df["c35_F158"] >= 0.60) & (df["c35_F158"] <= 0.96) & (df["c35_F213"] >= 0.58) & (df["c35_F213"] <= 0.96)
    )


def select_parents(ctrl: pd.DataFrame, cm: rc.ColumnMaps) -> tuple[pd.DataFrame, dict]:
    morph = morphology_pass(ctrl) & (ctrl["edge_dist_px"] >= EDGE_MARGIN_PX)
    full = np.logical_and.reduce([ctrl[f"cov_{f}"].astype(bool) & np.isfinite(ctrl[f"flux_{f}"]) for f in FILTERS])
    par = ctrl[morph & full].copy().reset_index(drop=True)
    par["parent_id"] = np.arange(len(par))
    par["aks_ctrl_L14"] = cm.a_ks("L14", par["ra"].to_numpy(), par["dec"].to_numpy())
    tracer_av = ctrl[ctrl["av_map_tracer"].astype(bool)].groupby("field")["av_nicer"].median()
    par["av_nicer_field_median"] = par["field"].map(tracer_av).to_numpy()
    info = {
        "n_control_sources": int(len(ctrl)),
        "n_morphology_pass": int(morph.sum()),
        "n_parents": int(len(par)),
        "n_parents_east": int((par["field"] == "east").sum()),
        "n_parents_west": int((par["field"] == "west").sum()),
        "incomplete_photometry_correction": float(morph.sum() / max(len(par), 1)),
        "n_control_tier_b": int(ctrl["is_pmo_dropout_cand"].sum()),
        "n_control_tier_b_in_parents": int(par["is_pmo_dropout_cand"].sum()),
        "n_control_tier_a": int(ctrl["is_bd_h2o_cand"].sum()),
        "control_stellar_nicer_av_median": {k: float(v) for k, v in tracer_av.items()},
        "control_aks_L14_median": float(par["aks_ctrl_L14"].median()),
    }
    return par, info


# ----------------------------------------------------------------------------------------------------------
# One injection run
# ----------------------------------------------------------------------------------------------------------
class Tools:
    """Everything an injection run needs that does not change between realizations."""

    def __init__(self, tiles: list[str], cat: pd.DataFrame, gaia: pd.DataFrame, control_cat: pd.DataFrame) -> None:
        self.tiles, self.cat, self.gaia = tiles, cat, gaia
        self.frozen = rl.load_frozen()
        self.epsfs = ri.build_epsfs(control_cat)
        self.resp = {f: ri.aperture_response(self.epsfs[f]) for f in FILTERS}
        self.photon = ri.photon_coefficients(tiles)
        self.anchors = {t: ri.BandAnchors(cat[cat["tile"] == t]) for t in tiles}
        self.fp = Footprint(tiles)
        self.cat_sky = SkyCoord(cat["ra"].to_numpy() * u.deg, cat["dec"].to_numpy() * u.deg)
        self.cat_flux213 = np.nan_to_num(cat["flux_F213"].to_numpy(), nan=0.0)


def run_realization(tools: Tools, parents: pd.DataFrame, flux_inj: dict, ra: np.ndarray, dec: np.ndarray, seed: int, workers: int) -> pd.DataFrame:
    """Inject ``parents`` with fluxes ``flux_inj`` (nJy) at (ra, dec), run the frozen pipeline, match back."""
    mag213 = AB_ZP_NJY - 2.5 * np.log10(np.clip(flux_inj["F213"], 1e-6, None))
    active = mag213 <= HOPELESS_MAG
    injections = {}
    for i, t in enumerate(tools.tiles):
        x, y = tools.fp.pixel(t, ra, dec)
        ins = active & np.isfinite(x) & np.isfinite(y) & (x > -0.5) & (x < NPIX - 0.5) & (y > -0.5) & (y < NPIX - 0.5)
        if ins.any():
            injections[t] = ri.make_spec(t, x[ins], y[ins], {f: flux_inj[f][ins] for f in FILTERS}, tools.anchors[t], tools.epsfs,
                                         tools.resp, tools.frozen["global_scales"], tools.photon, seed=seed * 101 + i)
    df, _ = rl.run_pipeline(tools.tiles, tools.gaia, tools.frozen, injections=injections, workers=workers, verbose=False)
    cuts = rl.tier_b_cut_table(df)

    sky_inj = SkyCoord(ra * u.deg, dec * u.deg)
    idx, sep, _ = sky_inj.match_to_catalog_sky(SkyCoord(df["ra"].to_numpy() * u.deg, df["dec"].to_numpy() * u.deg))
    matched = active & (sep.arcsec < MATCH_ARCSEC)
    # an injected source that lands on a catalogued source at least as bright is lost in that source
    idx0, sep0, _ = sky_inj.match_to_catalog_sky(tools.cat_sky)
    blend = (sep0.arcsec < BLEND_ARCSEC) & (tools.cat_flux213[idx0] >= flux_inj["F213"])

    out = pd.DataFrame({
        "parent_id": parents["parent_id"].to_numpy(),
        "field": parents["field"].to_numpy(),
        "ra_inj": ra, "dec_inj": dec,
        "active": active, "matched": matched, "blend_lost": blend,
        "sep_arcsec": np.where(matched, sep.arcsec, np.nan),
    })
    for f in FILTERS:
        out[f"inj_mag_{f}"] = AB_ZP_NJY - 2.5 * np.log10(np.clip(flux_inj[f], 1e-6, None))
    rec = df.iloc[idx].reset_index(drop=True)
    cut = cuts.iloc[idx].reset_index(drop=True)
    for c in REC_COLS:
        v = rec[c].to_numpy()
        if v.dtype == bool:
            out[f"rec_{c}"] = v & matched
        elif v.dtype.kind == "f":
            out[f"rec_{c}"] = np.where(matched, v, np.nan)
        else:
            out[f"rec_{c}"] = np.where(matched, v, None)
    for c in cut.columns:
        out[f"cut_{c}"] = cut[c].to_numpy().astype(bool) & matched
    good = matched & (~blend)
    out["pass_tier_b"] = good & out["rec_is_pmo_dropout_cand"].to_numpy().astype(bool)
    out["pass_tier_a"] = good & out["rec_is_bd_h2o_cand"].to_numpy().astype(bool)
    on = np.where(active)[0]
    crowded = np.zeros(len(out), dtype=bool)
    i1, i2, _, _ = sky_inj[on].search_around_sky(sky_inj[on], CROWD_ARCSEC * u.arcsec)
    crowded[on[i1[i1 != i2]]] = True
    out["crowded"] = crowded
    return out


# ----------------------------------------------------------------------------------------------------------
# Closure test in the control field
# ----------------------------------------------------------------------------------------------------------
def stage_closure(realizations: int, workers: int) -> None:
    out_dir = FORWARD_DIR / "closure"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctrl = build_control_catalog(workers)
    cm = rc.ColumnMaps()
    parents, _ = select_parents(ctrl, cm)
    gaia = pd.read_parquet(CONTROL_DIR / "gaia_dr3_orion_control.parquet")
    tools = Tools(CONTROL_TILES, ctrl, gaia, ctrl)
    flux = {f: parents[f"flux_{f}"].to_numpy() for f in FILTERS}
    for k in range(realizations):
        path = out_dir / f"real_{k:02d}.parquet"
        if path.exists():
            continue
        t0 = time.time()
        rng = np.random.default_rng(900 + k)
        ra, dec = tools.fp.draw(len(parents), rng)
        res = run_realization(tools, parents, flux, ra, dec, seed=900 + k, workers=workers)
        res.to_parquet(path, index=False)
        print(f"[closure {k}] injected {int(res['active'].sum())} | matched {int(res['matched'].sum())} | Tier B {int(res['pass_tier_b'].sum())} "
              f"(parents that are Tier B in the control catalogue: {int(parents['is_pmo_dropout_cand'].sum())}) | Tier A {int(res['pass_tier_a'].sum())} | "
              f"{time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------
# Forward model through the cloud
# ----------------------------------------------------------------------------------------------------------
class VerifiedArea:
    """Part of the science footprint where every Tier B filter is verified in at least one skycell (script 11)."""

    def __init__(self, fp: Footprint) -> None:
        self.fp, self.p11 = fp, rl.phase("11_coadd_integrity_and_registration")
        self.maps = self.p11.load_validity("science")

    def contains(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        out = np.zeros(len(ra), dtype=bool)
        for t in self.fp.tiles:
            ins = np.where(self.fp.inside(t, ra, dec))[0]
            x, y = self.fp.pixel(t, np.asarray(ra)[ins], np.asarray(dec)[ins])
            out[ins] |= self.p11.status_at(self.maps[t], self.p11.TIER_B_BANDS, x, y) == 1
        return out

    def draw(self, n: int, rng: np.random.Generator) -> tuple:
        ras, decs, got = [], [], 0
        while got < n:
            ra, dec = self.fp.draw(4 * n, rng)
            ok = self.contains(ra, dec)
            ras.append(ra[ok])
            decs.append(dec[ok])
            got += int(ok.sum())
        return np.concatenate(ras)[:n], np.concatenate(decs)[:n]


def stage_forward(families: list[str], realizations: int, workers: int) -> None:
    ctrl = build_control_catalog(workers)
    master = pd.read_parquet(rl.MASTER_PATH)
    gaia = pd.read_parquet(DERIVED_DIR / "gaia_dr3_orion_core.parquet")
    cm = rc.ColumnMaps()
    parents, _ = select_parents(ctrl, cm)
    tools = Tools(TILES, master, gaia, ctrl)
    area = VerifiedArea(tools.fp)
    names = list(NODES)
    for k in range(realizations):
        for name in names:
            fam, scale = NODES[name]
            if (name if name == "NONE" else fam) not in families:
                continue
            path = FORWARD_DIR / name / f"real_{k:02d}.parquet"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            seed = 20000 + 100 * names.index(name) + k
            ra, dec = area.draw(len(parents), np.random.default_rng(seed))
            # the control sources already shine through the small column in front of them
            d_aks = scale * cm.a_ks(FAMILIES[fam]["model"], ra, dec) - parents["aks_ctrl_L14"].to_numpy() if scale else np.zeros(len(parents))
            a_band = rc.BandExtinction(*FAMILIES[fam]["law"]).bands(np.nan_to_num(d_aks, nan=99.0))
            flux = {f: parents[f"flux_{f}"].to_numpy() * 10.0 ** (-0.4 * a_band[f]) for f in FILTERS}
            res = run_realization(tools, parents, flux, ra, dec, seed=seed, workers=workers)
            res["d_aks"] = d_aks
            res.to_parquet(path, index=False)
            print(f"[forward {name} {k}] injected {int(res['active'].sum())}/{len(res)} | matched {int(res['matched'].sum())} | "
                  f"crowded {int(res['crowded'].sum())} | Tier B {int(res['pass_tier_b'].sum())} | Tier A {int(res['pass_tier_a'].sum())} | {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------
# Expected contaminants
# ----------------------------------------------------------------------------------------------------------
QUALITY_CUTS = ("clean_star", "ridge", "snr_f158_f213", "core_intact", "not_sat_halo", "c35")
MAG_EDGES = (18.0, 19.0, 20.0, 20.5, 21.0, 21.5, 22.0, 22.5, 23.0, 24.0)
R_EDGES_PC = (0.0, 0.35, 0.50, 0.65, 0.95)
SKYCELLS = ("083m06x39y56", "083m06x39y57", "083m06x40y56", "083m06x40y57")       # those with verified area
K_MAG, K_C2, K_C1 = 0.5, 0.08, 0.12        # kernels in F213, F158-F213 and F106-F158 (mag)
OUTLIER, U_DET, U_NODET = 0.05, 0.10, 0.20  # share and colour density of sources that the background model does not describe
MULTIPLES = np.geomspace(0.5, 3.0, 37)     # mean multiple of the mapped column in a skycell
SPREADS = (0.0, 0.2, 0.4)                  # scatter of ln(column) about it, for structure below the map resolution
Z_GRID = np.linspace(-2.4, 2.4, 17)


def valid_at(df: pd.DataFrame, maps: dict, p11, tile: str, x: str, y: str) -> np.ndarray:
    """Every Tier B filter verified GOOD (script 11) at the position of each source."""
    out = np.zeros(len(df), dtype=bool)
    for t, idx in df.groupby(tile).indices.items():
        out[idx] = p11.status_at(maps[t], p11.TIER_B_BANDS, df[x].to_numpy()[idx], df[y].to_numpy()[idx]) == 1
    return out


def excess_posterior(n_obs: int, b: np.ndarray) -> dict:
    """Posterior of how many of ``n_obs`` sources are not background, for draws ``b`` of the expected background.

    The background among them is Poisson distributed and cannot exceed ``n_obs``; every number of others is equally
    likely beforehand."""
    from scipy.stats import poisson

    k = np.arange(n_obs + 1)
    p = poisson.pmf(n_obs - k[:, None], np.maximum(b, 0.5)[None, :]).mean(axis=1)
    cdf = np.cumsum(p / p.sum())
    q = lambda x: int(np.searchsorted(cdf, x))  # noqa: E731
    return {"median": q(0.5), "upper_68": q(0.68), "upper_95": q(0.95), "p16_p84": [q(0.16), q(0.84)],
            "probability_that_background_is_the_majority": float(p[k < 0.5 * n_obs].sum() / p.sum())}


def node_weights(mult: float, spread: float) -> np.ndarray:
    """Weights of the simulated multiples (0, *SCALES) that represent a column scattered about ``mult``."""
    grid = np.array([0.0, *SCALES])
    z = Z_GRID if spread > 0 else np.zeros(1)
    pz = np.exp(-0.5 * z ** 2)
    x = np.clip(mult * np.exp(spread * z), 0.0, grid[-1])
    j = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    u_ = (x - grid[j]) / (grid[j + 1] - grid[j])
    w = np.zeros(len(grid))
    np.add.at(w, j, pz / pz.sum() * (1.0 - u_))
    np.add.at(w, j + 1, pz / pz.sum() * u_)
    return w


WEIGHTS = np.array([[node_weights(m, sp) for m in MULTIPLES] for sp in SPREADS])       # spread, multiple, node


def family_nodes(fam: str) -> list[str]:
    return ["NONE"] + [f"{fam}_x{sc:.2f}" for sc in SCALES]


def zone_offsets(cat: pd.DataFrame, p11) -> dict:
    """Measured offset of the photometry (script 11) in zones with several inputs, for every source and filter."""
    health = pd.read_csv(TABLE_DIR / "phase11_zone_health_science.csv")
    zones = p11.build_zones(TILES)
    out = {f: np.zeros(len(cat)) for f in ("F106", "F158", "F213")}
    for t, idx in cat.groupby("tile").indices.items():
        for f, o in out.items():
            h = health[(health["tile"] == t) & (health["filter"] == f) & (health["n_inputs"] > 1)].set_index("zone")["flux_loss_mag"].dropna()
            zid = p11.zone_of(zones[t], f, cat["x_gaia"].to_numpy()[idx], cat["y_gaia"].to_numpy()[idx]).astype(int)
            o[idx] = [h.get(z, 0.0) for z in zid]
    return out


def field_offsets(cat: pd.DataFrame) -> dict:
    """Zero points of the cluster field minus those of the control field (script 10, HAWK-I and VISION, undistorted
    stellar profiles), for the two eastern skycells and for the other four."""
    z = json.loads((TABLE_DIR / "phase10_summary.json").read_text())["d_zero_points"]["stratified_by_tile_group"]
    east = cat["tile"].str.contains("x39").to_numpy()
    out = {}
    for f in ("F106", "F158", "F213"):
        d = [np.mean([z[f][g][c]["pristine_profile"]["median"] for c in ("hawki_drass16", "vision_meingast16")]) - z[f]["control_field"]["weighted_mean_native"]
             for g in ("science_east_x39", "science_other_four")]
        out[f] = np.where(east, d[0], d[1])
    return out


def single_input(tile: np.ndarray, x: np.ndarray, y: np.ndarray, p11) -> np.ndarray:
    """True where F106, F158 and F213 each come from one input image, so that nothing can be misaligned."""
    health = pd.read_csv(TABLE_DIR / "phase11_zone_health_science.csv")
    zones, out = p11.build_zones(TILES), np.ones(len(tile), dtype=bool)
    for t in TILES:
        s = np.where(np.asarray(tile) == t)[0]
        for f in ("F106", "F158", "F213"):
            n = health[(health["tile"] == t) & (health["filter"] == f)].set_index("zone")["n_inputs"]
            zid = p11.zone_of(zones[t], f, np.asarray(x, float)[s], np.asarray(y, float)[s]).astype(int)
            out[s] &= np.array([n.get(z, 0) == 1 for z in zid], dtype=bool)
    return out


class Model:
    """Simulated background sources at every node, and the densities that the colour likelihood needs."""

    def __init__(self, sim: pd.DataFrame, kernel: float = 1.0, outlier: float = OUTLIER) -> None:
        self.sim, self.kernel, self.outlier = {}, kernel, outlier
        for key, g in sim[sim["quality"] & sim["valid"] & sim["rec_mag_F213"].between(18.0, 25.5)].groupby(["node", "rec_tile"]):
            det = (g["rec_snr_F106"] >= 3).to_numpy()
            self.sim[key] = {"m": g["rec_mag_F213"].to_numpy(), "c2": (g["rec_mag_F158"] - g["rec_mag_F213"]).to_numpy(),
                             "c1": np.where(det, (g["rec_mag_F106"] - g["rec_mag_F158"]).to_numpy(), 0.0), "det": det, "w": g["contribution"].to_numpy(),
                             "tb": g["pass_tier_b"].to_numpy(), "av": g["rec_av_nicer"].to_numpy()}

    def densities(self, obs: dict, tile: str, fam: str) -> tuple[np.ndarray, np.ndarray]:
        """Expected colour density and number density at the magnitude of every observed source, per node."""
        n, nodes = len(obs["m"]), family_nodes(fam)
        num, den = np.zeros((n, len(nodes))), np.zeros((n, len(nodes)))
        for j, node in enumerate(nodes):
            s = self.sim.get((node, tile))
            if s is None:
                continue
            k2, k1 = K_C2 * self.kernel, K_C1 * self.kernel
            km = s["w"] * np.exp(-0.5 * ((obs["m"][:, None] - s["m"]) / K_MAG) ** 2)
            g = np.exp(-0.5 * ((obs["c2"][:, None] - s["c2"]) / k2) ** 2) / (k2 * np.sqrt(2 * np.pi))
            g1 = np.exp(-0.5 * ((obs["c1"][:, None] - s["c1"]) / k1) ** 2) / (k1 * np.sqrt(2 * np.pi))
            g = g * np.where(obs["det"][:, None], s["det"] * g1, ~s["det"])
            num[:, j], den[:, j] = (km * g).sum(axis=1), km.sum(axis=1)
        return num, den

    def loglike(self, obs: dict, tile: str, fam: str) -> np.ndarray:
        """ln L of the colours, given the magnitudes, on the grid (spread, multiple)."""
        num, den = self.densities(obs, tile, fam)
        u_ = np.where(obs["det"], U_DET, U_NODET)
        p = np.einsum("smj,ij->smi", WEIGHTS, num) / np.maximum(np.einsum("smj,ij->smi", WEIGHTS, den), 1e-12)
        return np.log((1.0 - self.outlier) * p + self.outlier * u_).sum(axis=-1)

    def per_node(self, tile: str, fam: str, fun) -> np.ndarray:
        return np.array([fun(self.sim[(nd, tile)]) if (nd, tile) in self.sim else 0.0 for nd in family_nodes(fam)])


def colours_of(d: pd.DataFrame, off: dict | None = None) -> dict:
    det = (d["snr_F106"] >= 3).to_numpy()
    m = {f: d[f"mag_{f}"].to_numpy(float) - (off[f] if off is not None else 0.0) for f in ("F106", "F158", "F213")}
    return {"m": m["F213"], "c2": m["F158"] - m["F213"], "c1": np.where(det, m["F106"] - m["F158"], 0.0), "det": det}


def posterior(model: Model, versions: list[dict], tile: str, fam: str) -> tuple[np.ndarray, float]:
    """Posterior on (spread, multiple) and ln evidence, averaged over alternative versions of the photometry."""
    ll = np.array([model.loglike(o, tile, fam) for o in versions])
    top = ll.max()
    p = np.exp(ll - top).mean(axis=0)
    return p / p.sum(), float(top + np.log(p.mean()))


def infer(model: Model, obs: dict, rng: np.random.Generator, n_draw: int = 4000) -> dict:
    """Column multiples per skycell from colours, and draws of the expected number of dropouts.

    ``obs`` maps skycell -> list of versions of the colours of its faint sources."""
    res = {"families": {}, "evidence": {}}
    for fam in FAMILIES:
        tot, lnz, cells = np.zeros(n_draw), 0.0, {}
        for t in SKYCELLS:
            post, z = posterior(model, obs[t], t, fam) if len(obs[t][0]["m"]) else (np.full(WEIGHTS.shape[:2], 1.0 / WEIGHTS[..., 0].size), 0.0)
            lnz += z
            k = rng.choice(post.size, size=n_draw, p=post.ravel())
            b = np.einsum("smj,j->sm", WEIGHTS, model.per_node(t, fam, lambda s: s["w"][s["tb"]].sum())).ravel()[k]
            mult = np.broadcast_to(MULTIPLES, post.shape).ravel()[k]
            cells[t] = {"post": post, "node_weights": np.einsum("sm,smj->j", post, WEIGHTS), "multiple": mult, "dropouts": b}
            tot += b
        res["families"][fam], res["evidence"][fam] = {"cells": cells, "dropouts": tot}, lnz
    return res


def load_forward(weight: np.ndarray, a_valid: float, a_ctl: float, maps: dict, p11) -> pd.DataFrame:
    """All simulated sources with their flags; ``contribution`` = real sources in the verified area they stand for."""
    parts = []
    for node in NODES:
        files = sorted((FORWARD_DIR / node).glob("real_*.parquet"))
        if not files:
            raise FileNotFoundError(f"no simulations for {node}; run --stage forward")
        for k, f in enumerate(files):
            d = pd.read_parquet(f)
            d["node"], d["realization"] = node, k
            alone = 1.0 - d.loc[d["active"], "crowded"].mean()
            d["contribution"] = np.where(d["crowded"], 0.0, weight / alone / len(files) * a_valid / a_ctl)
            parts.append(d)
    al = pd.concat(parts, ignore_index=True)
    al["valid"] = valid_at(al, maps, p11, "rec_tile", "rec_x_gaia", "rec_y_gaia")
    al["quality"] = np.logical_and.reduce([al[f"cut_{c}"].to_numpy() for c in QUALITY_CUTS]) & ~al["blend_lost"].to_numpy()
    al["pass_tier_b"] &= al["valid"]
    return al


def dropout_recovery(al: pd.DataFrame) -> list[dict]:
    """Injected sources that are F062-dropouts by construction: association, selection and colour errors."""
    d = al[al["active"] & ~al["crowded"] & (al["inj_mag_F062"] - al["inj_mag_F213"] > 4.0)]
    sc = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))  # noqa: E731
    rows = []
    for lo, hi in ((20, 21), (21, 22), (22, 23), (23, 24)):
        g = d[d["inj_mag_F213"].between(lo, hi, inclusive="left")]
        m = g[g["matched"] & ~g["blend_lost"] & (g["rec_snr_F158"] >= 10) & (g["rec_snr_F213"] >= 10)]
        h = m[m["rec_snr_F106"] >= 5]
        c2 = (m["rec_mag_F158"] - m["rec_mag_F213"] - m["inj_mag_F158"] + m["inj_mag_F213"]).to_numpy()
        c1 = (h["rec_mag_F106"] - h["rec_mag_F158"] - h["inj_mag_F106"] + h["inj_mag_F158"]).to_numpy()
        rows.append({"injected_F213": [lo, hi], "n_injected": int(len(g)), "associated_fraction": float(g["matched"].mean()), "snr10_in_both_fraction": float(len(m) / max(len(g), 1)),
                     "selected_fraction": float(g["pass_tier_b"].mean()), "median_position_error_mas": float(np.median(m["sep_arcsec"]) * 1000),
                     "F158-F213_bias": float(np.median(c2)), "F158-F213_scatter": sc(c2), "F106-F158_bias": float(np.median(c1)), "F106-F158_scatter": sc(c1), "n_colour": int(len(m))})
    return rows


def prepare() -> dict:
    """Observed faint sources, simulated sources and the calibration of the parent sample."""
    p11 = rl.phase("11_coadd_integrity_and_registration")
    geo = build_geometry()
    a_ctl = geo["control"]["area_geometric_arcmin2"]
    census = json.loads((TABLE_DIR / "phase11_validity_census.json").read_text())
    a_valid = census["science"]["tier_b"]["validated_area_arcmin2"]
    ctrl = pd.read_parquet(CONTROL_DIR / "control_catalog.parquet")
    parents, info = select_parents(ctrl, rc.ColumnMaps())
    maps = p11.load_validity("science")

    # Completeness.  Some control sources are lost on bright stars or scatter out of the cuts.  The loss grows toward the
    # limit of the control field, but the simulated dropouts come from brighter parents, so each parent is weighted by the
    # inverse of the fraction that passes the quality cuts again at its own magnitude.  Parents up to 0.02 below the
    # published concentration window are mostly resolved: half of them are counted, with none and all as limits.
    strict = (parents["c35_F158"].between(0.62, 0.96) & parents["c35_F213"].between(0.60, 0.96)).to_numpy()
    mag = parents["mag_F213"].to_numpy()
    clos = [pd.read_parquet(f) for f in sorted((FORWARD_DIR / "closure").glob("real_*.parquet"))]
    again = np.array([np.logical_and.reduce([c[f"cut_{q}"].to_numpy() for q in QUALITY_CUTS]) & ~c["blend_lost"].to_numpy() for c in clos])
    edges = np.array([16.0, 19.0, 20.0, 21.0, 22.0, 23.0, 23.5, 24.0, 25.0])
    centre, frac = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m_ = strict & (mag >= lo) & (mag < hi)
        centre.append(float(np.median(mag[m_])))
        frac.append(float(again[:, m_].mean()))
    comp = np.interp(mag, centre, frac)
    bright = strict & (mag >= 19.0) & (mag < 22.5)
    calibration = {"n_realizations": len(clos), "parents_inside_window": int(strict.sum()), "parents_marginally_resolved": int((~strict).sum()),
                   "completeness_F213": centre, "completeness": frac, "parents_F213_19_to_22p5": int(bright.sum()), "of_these_pass_again": float(again[:, bright].sum(axis=1).mean()),
                   "weight_of_marginally_resolved_parents": 0.5}
    w_a, w_b = np.where(strict, 1.0, 0.0) / comp, 1.0 / comp
    al = load_forward(0.5 * (w_a + w_b) * info["incomplete_photometry_correction"], a_valid, a_ctl, maps, p11)
    al["w_rel_a"], al["w_rel_b"] = ((w / (0.5 * (w_a + w_b)))[al["parent_id"].to_numpy()] for w in (w_a, w_b))

    obs = pd.read_parquet(rl.MASTER_PATH).reset_index(drop=True)
    obs["valid"] = valid_at(obs, maps, p11, "tile", "x_gaia", "y_gaia")
    cut = rl.tier_b_cut_table(obs)
    obs["quality"] = np.logical_and.reduce([cut[c].to_numpy() for c in QUALITY_CUTS])
    obs["tb"] = obs["is_pmo_dropout_cand"].to_numpy().astype(bool)
    lum = rl.phase("17_independent_catalog_tests").load_luhman()
    lum = lum[lum["list"].isin(["T1_known", "T2_candidate"])]
    sep = SkyCoord(obs["ra"].to_numpy() * u.deg, obs["dec"].to_numpy() * u.deg).match_to_catalog_sky(SkyCoord(lum["ra"].to_numpy() * u.deg, lum["dec"].to_numpy() * u.deg))[1].arcsec
    obs["listed_substellar"] = sep < 0.15
    for v, off in (("zone", zone_offsets(obs, p11)), ("field", field_offsets(obs))):
        for f, o in off.items():
            obs[f"{v}_offset_{f}"] = o
    return {"obs": obs, "al": al, "parents": parents, "info": info, "calibration": calibration, "geo": geo, "census": census, "a_valid": a_valid, "a_ctl": a_ctl, "ctrl": ctrl}


VERSIONS = ("catalogue", "zone", "field")


def faint_by_skycell(obs: pd.DataFrame, versions: tuple = VERSIONS, keep_listed: bool = False, mag: tuple = (MAG_LO, MAG_HI)) -> dict:
    """Colours of the faint point sources that set the column, without known and candidate substellar members.

    ``versions`` of the photometry: catalogue magnitudes; the same after removing the measured offset of each coadd zone;
    and after removing the zero-point difference between the cluster field and the control field."""
    d = obs[obs["quality"] & obs["valid"] & obs["mag_F213"].between(*mag) & (keep_listed | ~obs["listed_substellar"])]
    out = {}
    for t in SKYCELLS:
        g = d[d["tile"] == t]
        off = {v: {f: g[f"{v}_offset_{f}"].to_numpy() for f in ("F106", "F158", "F213")} for v in ("zone", "field")}
        out[t] = [colours_of(g, off.get(v)) for v in versions]
    return out


def wquant(x: np.ndarray, w: np.ndarray, q: float = 0.5) -> float:
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(x[i][min(np.searchsorted(c, q * c[-1]), len(x) - 1)]) if len(x) else float("nan")


def stage_summary() -> dict:
    from scipy.stats import ks_2samp

    P = prepare()
    obs, al, geo = P["obs"], P["al"], P["geo"]
    model, rng = Model(al), np.random.default_rng(9)
    sample = faint_by_skycell(obs)
    res = infer(model, sample, rng)
    fams = list(FAMILIES)
    lnz = np.array([res["evidence"][f] for f in fams])
    pf = np.exp(lnz - lnz.max())
    pf /= pf.sum()

    # every simulated source gets the weight with which the adopted model (mean of the dust models) uses it
    al["adopted"] = 0.0
    for fam in fams:
        for t in SKYCELLS:
            nw = res["families"][fam]["cells"][t]["node_weights"]
            for w, node in zip(nw, family_nodes(fam)):
                m = ((al["node"] == node) & (al["rec_tile"] == t)).to_numpy()
                al.loc[m, "adopted"] += al.loc[m, "contribution"] * w / len(fams)
    east_of = P["parents"]["field"].eq("east").to_numpy()[al["parent_id"].to_numpy()]
    tb, ad = al["pass_tier_b"].to_numpy(), al["adopted"].to_numpy()
    b0 = float(ad[tb].sum())
    east = float(ad[tb & east_of].sum() * P["a_ctl"] / geo["control_east"]["area_geometric_arcmin2"])
    west = float(ad[tb & ~east_of].sum() * P["a_ctl"] / geo["control_west"]["area_geometric_arcmin2"])
    per_parent = np.bincount(al["parent_id"].to_numpy()[tb], weights=ad[tb], minlength=len(P["parents"]))
    cal_a, cal_b = float((ad * al["w_rel_a"].to_numpy())[tb].sum()), float((ad * al["w_rel_b"].to_numpy())[tb].sum())
    draws = np.concatenate([res["families"][f]["dropouts"] for f in fams])            # dust models with equal weight
    comp = {"dust_column": float(draws.std()), "east_west_half_difference": 0.5 * abs(east - west), "parent_sampling": float(np.sqrt((per_parent ** 2).sum())),
            "calibration_half_difference": 0.5 * abs(cal_a - cal_b)}
    rel = np.sqrt(sum(comp[k] ** 2 for k in comp if k != "dust_column")) / b0
    total = draws * (1.0 + rel * rng.normal(size=len(draws)))
    o = obs[obs["quality"] & obs["valid"]]
    n_obs = int(o["tb"].sum())
    out = {"parents": P["info"], "calibration": P["calibration"], "verified_area_arcmin2": P["a_valid"], "footprint_area_arcmin2": geo["science"]["area_geometric_arcmin2"],
           "control_field_direct": {"tier_b": int(P["ctrl"]["is_pmo_dropout_cand"].sum()), "tier_a": int(P["ctrl"]["is_bd_h2o_cand"].sum()), "area_arcmin2": P["a_ctl"]},
           "observed": {"tier_b_total": int(obs["tb"].sum()), "tier_b_verified": n_obs, "tier_b_verified_listed_substellar": int((o["tb"] & o["listed_substellar"]).sum())},
           "adopted": {"definition": "column multiple per skycell inferred from the near-infrared colours of faint point sources; mean of the dust models",
                       "expected": float(total.mean()), "sigma": float(total.std()), "p16_p50_p84": [float(v) for v in np.percentile(total, [16, 50, 84])], "components": comp,
                       "from_east_parents_only": east, "from_west_parents_only": west, "from_calibration_a_b": [cal_a, cal_b], "observed": n_obs, "excess_posterior": excess_posterior(n_obs, total)}}

    pm = P["parents"]["mag_F213"].to_numpy()[al["parent_id"].to_numpy()[tb]]
    out["parents_of_simulated_dropouts_F213_p5_p50_p95"] = [wquant(pm, ad[tb], q_) for q_ in (0.05, 0.5, 0.95)]
    out["sources_that_set_the_column"] = {t: int(len(sample[t][0]["m"])) for t in SKYCELLS}

    # the mapped column taken at face value, and each dust model on its own
    out["dust_models"] = {}
    for fam, p in zip(fams, pf):
        face = {t: float(WEIGHTS[0, int(np.argmin(np.abs(MULTIPLES - 1.0)))] @ model.per_node(t, fam, lambda s: s["w"][s["tb"]].sum())) for t in SKYCELLS}
        d = res["families"][fam]["dropouts"]
        out["dust_models"][fam] = {"label": FAMILIES[fam]["label"], "ln_evidence_relative": float(res["evidence"][fam] - lnz.max()), "expected_for_mapped_column": float(sum(face.values())),
                                   "expected": float(d.mean()), "sd_column": float(d.std()), "excess_posterior": excess_posterior(n_obs, d * (1.0 + rel * rng.normal(size=len(d)))),
                                   "column_multiple_p16_p50_p84": {t: [float(v) for v in np.percentile(res["families"][fam]["cells"][t]["multiple"], [16, 50, 84])] for t in SKYCELLS}}

    # other choices in the inference; each entry is the expected number and its uncertainty from the column alone
    out["variants"] = {}
    for name, mod, kw in (("catalogue magnitudes only", model, {"versions": ("catalogue",)}), ("zone offsets removed", model, {"versions": ("zone",)}), ("field offsets removed", model, {"versions": ("field",)}),
                          ("listed substellar objects kept", model, {"keep_listed": True}), ("F213 < 22 only", model, {"mag": (MAG_LO, 22.0)}), ("F213 > 21 only", model, {"mag": (21.0, MAG_HI)}),
                          ("kernels x 0.7", Model(al, kernel=0.7), {}), ("kernels x 1.4", Model(al, kernel=1.4), {}), ("outliers 2%", Model(al, outlier=0.02), {}), ("outliers 15%", Model(al, outlier=0.15), {})):
        r = infer(mod, faint_by_skycell(obs, **kw), rng, n_draw=1500)
        d = np.concatenate([r["families"][f]["dropouts"] for f in fams])
        out["variants"][name] = [float(d.mean()), float(d.std())]

    # only where every near-infrared filter comes from a single input image
    p11 = rl.phase("11_coadd_integrity_and_registration")
    so, ss = single_input(o["tile"].to_numpy(), o["x_gaia"], o["y_gaia"], p11), single_input(al["rec_tile"].to_numpy(), al["rec_x_gaia"], al["rec_y_gaia"], p11)
    vp = VerifiedArea(Footprint(TILES))
    ra_, dec_ = vp.draw(20000, np.random.default_rng(4))
    ins = np.zeros(len(ra_), dtype=bool)
    for t in TILES:
        x_, y_ = vp.fp.pixel(t, ra_, dec_)
        k_ = np.where(vp.fp.inside(t, ra_, dec_))[0]
        st_ = p11.status_at(vp.maps[t], p11.TIER_B_BANDS, x_[k_], y_[k_]) == 1
        ins[k_] |= st_ & single_input(np.full(len(k_), t), x_[k_], y_[k_], p11)
    out["single_input_zones"] = {"area_arcmin2": float(P["a_valid"] * ins.mean()), "observed": int((o["tb"].to_numpy() & so).sum()), "expected": float(ad[tb & ss].sum())}

    # comparison by skycell: numbers and colours, with the mapped column and with the inferred one
    out["skycells"] = {}
    q = (al["quality"] & al["valid"]).to_numpy()
    sc2, sdet = (al["rec_mag_F158"] - al["rec_mag_F213"]).to_numpy(), (al["rec_snr_F106"] >= 3).to_numpy()
    sc1 = (al["rec_mag_F106"] - al["rec_mag_F158"]).to_numpy()
    for t in (*SKYCELLS, "all"):
        ot = o[o["tb"] & ((o["tile"] == t) | (t == "all"))]
        st = tb & ((al["rec_tile"] == t).to_numpy() | (t == "all"))
        row = {"observed": int(len(ot)), "expected": float(ad[st].sum()),
               "expected_for_mapped_column": {f: float(al.loc[st & (al["node"] == f"{f}_x1.00").to_numpy(), "contribution"].sum()) for f in fams},
               "column_multiple_p16_p50_p84": None if t == "all" else [float(v) for v in np.percentile(np.concatenate([res["families"][f]["cells"][t]["multiple"] for f in fams]), [16, 50, 84])]}
        for name, oc, pc, om, sm in (("F158-F213", (ot["mag_F158"] - ot["mag_F213"]).to_numpy(), sc2, np.ones(len(ot), bool), st),
                                     ("F106-F158", (ot["mag_F106"] - ot["mag_F158"]).to_numpy(), sc1, (ot["snr_F106"] >= 3).to_numpy(), st & sdet)):
            entry = {"median_observed": float(np.median(oc[om])) if om.any() else None, "n": int(om.sum())}
            for lab, wt in (("inferred_column", ad), *((f"mapped_{f}", np.where(al["node"] == f"{f}_x1.00", al["contribution"], 0.0)) for f in ("L14", "S11"))):
                w = np.asarray(wt)[sm]
                if w.sum() > 0 and om.sum() >= 5:
                    pick = rng.choice(pc[sm], size=20000, p=w / w.sum())
                    entry[lab] = {"median": wquant(pc[sm], w), "ks_p": float(ks_2samp(oc[om], pick).pvalue)}
            row[name] = entry
        row["fraction_without_F106"] = {"observed": float((~(ot["snr_F106"] >= 3)).mean()) if len(ot) else None, "expected": float(ad[st & ~sdet].sum() / max(ad[st].sum(), 1e-9))}
        out["skycells"][t] = row
    pv, ov = al[tb], o[o["tb"]]
    out["pooled_distribution_tests"] = {}
    for name, oc, pc in (("mag_F213", ov["mag_F213"], pv["rec_mag_F213"]), ("M_F213_dered", ov["M_F213_dered"], pv["rec_M_F213_dered"]), ("av_nicer", ov["av_nicer"], pv["rec_av_nicer"])):
        pick = rng.choice(pc.to_numpy(float), size=20000, p=(pv["adopted"] / pv["adopted"].sum()).to_numpy())
        st = ks_2samp(oc.dropna(), pick[np.isfinite(pick)])
        out["pooled_distribution_tests"][name] = {"median_observed": float(oc.median()), "median_expected": wquant(pc.to_numpy(float), pv["adopted"].to_numpy()), "ks_p": float(st.pvalue)}

    # faint point sources that pass the quality cuts but not the selection (mostly its luminosity limit)
    fo, fs = o["mag_F213"].between(20.5, 23.5) & ~o["tb"], q & al["rec_mag_F213"].between(20.5, 23.5).to_numpy() & ~tb
    cuts = rl.tier_b_cut_table(obs).loc[o.index[fo]]
    out["other_faint_point_sources"] = {"F213": [20.5, 23.5], "observed": int(fo.sum()), "observed_listed_substellar": int((fo & o["listed_substellar"]).sum()), "expected": float(ad[fs].sum()),
                                        "fail_luminosity_limit": int((~cuts["m_f213_dered"]).sum()), "fail_f062_dropout_or_depth": int((~(cuts["f062_dropout"] & cuts["f062_depth"])).sum())}
    share = out["adopted"]["sigma"] / out["adopted"]["expected"]
    ex = []
    for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
        n = int(o["mag_F213"].between(lo, hi, inclusive="left").sum())
        pb = float(ad[q & al["rec_mag_F213"].between(lo, hi, inclusive="left").to_numpy()].sum())
        ex.append({"mag": [lo, hi], "observed": n, "background": pb, "background_sigma": share * pb, "excess": n - pb, "excess_sigma": float(np.hypot(np.sqrt(max(n, 1)), share * pb))})
    out["point_source_excess_by_magnitude"] = ex
    rt = np.hypot((al["rec_ra"] - 83.8186) * np.cos(np.deg2rad(-5.39)), al["rec_dec"] + 5.3897).to_numpy() * np.deg2rad(1) * 400.0
    out["tier_b_by_projected_radius"] = [{"pc": [lo, hi], "observed": int((o["tb"] & o["r_trap_pc"].between(lo, hi, inclusive="left")).sum()),
                                          "observed_listed_substellar": int((o["tb"] & o["listed_substellar"] & o["r_trap_pc"].between(lo, hi, inclusive="left")).sum()),
                                          "background": float(ad[tb & (rt >= lo) & (rt < hi)].sum())} for lo, hi in zip(R_EDGES_PC[:-1], R_EDGES_PC[1:])]
    rm = al["rec_mag_F213"].to_numpy()
    out["tier_b_by_magnitude"] = [{"mag": [lo, hi], "observed": int((o["tb"] & o["mag_F213"].between(lo, hi, inclusive="left")).sum()),
                                   "observed_listed_substellar": int((o["tb"] & o["listed_substellar"] & o["mag_F213"].between(lo, hi, inclusive="left")).sum()),
                                   "background": float(ad[tb & (rm >= lo) & (rm < hi)].sum())} for lo, hi in ((20.2, 21.0), (21.0, 22.0), (22.0, 24.0))]
    out["injected_dropout_recovery_verified_area"] = dropout_recovery(al)
    keep = al[tb & (ad > 0)].drop(columns=["w_rel_a", "w_rel_b"])
    keep.to_parquet(CONTROL_DIR / "forward_tier_b_passes.parquet", index=False)
    old = TABLE_DIR / "phase9_contamination_summary.json"
    mock = json.loads(old.read_text()).get("mock_validation") if old.exists() else None
    if mock is not None:
        out["mock_validation"] = mock
    old.write_text(json.dumps(out, indent=1, default=float))
    for k in ("adopted", "dust_models", "variants", "single_input_zones", "skycells", "pooled_distribution_tests", "other_faint_point_sources", "tier_b_by_projected_radius", "tier_b_by_magnitude"):
        print(f"--- {k}\n{json.dumps(out[k], default=lambda v: round(float(v), 3))}")
    for e in ex:
        print(f"  F213 {e['mag'][0]:.1f}-{e['mag'][1]:.1f}: observed {e['observed']:3d} background {e['background']:5.1f} +- {e['background_sigma']:.1f} excess {e['excess']:+.0f} +- {e['excess_sigma']:.0f}")
    for r in out["injected_dropout_recovery_verified_area"]:
        print("  injected dropouts", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return out


def stage_mock(n_trials: int = 120, seed: int = 77) -> dict:
    """Inference on samples with known column and known number of added members.

    The samples are drawn from the last realization of every node, the model is built from the others."""
    P = prepare()
    al, rng = P["al"], np.random.default_rng(seed)
    n_real = al.groupby("node")["realization"].transform("max") + 1
    held = al["realization"] == n_real - 1
    if (n_real < 2).any():
        raise RuntimeError("the mock test needs two realizations of every node")
    nature = Model(al[held].assign(contribution=al["contribution"] * n_real))
    model = Model(al[~held].assign(contribution=al["contribution"] * n_real / (n_real - 1)))
    obs = P["obs"]
    mem = obs[obs["quality"] & obs["listed_substellar"] & obs["mag_F213"].between(MAG_LO, MAG_HI)]          # colours and magnitudes of added members
    mc = colours_of(mem)
    rows = []
    for k in range(n_trials):
        fam = list(FAMILIES)[k % len(FAMILIES)]
        n_mem = (0, 10, 20)[(k // len(FAMILIES)) % 3]
        sample, truth, n_tb = {}, 0.0, 0
        cell = rng.choice(len(SKYCELLS), size=n_mem, p=[0.45, 0.2, 0.3, 0.05])
        for i, t in enumerate(SKYCELLS):
            mult, spread = float(np.exp(rng.uniform(np.log(0.75), np.log(2.2)))), float(rng.uniform(0.0, 0.4))
            nw = node_weights(mult, spread)
            parts = {q: [] for q in ("m", "c2", "c1", "det")}
            for w, node in zip(nw, family_nodes(fam)):
                s = nature.sim.get((node, t))
                if s is None or w == 0:
                    continue
                truth += w * s["w"][s["tb"]].sum()
                n = rng.poisson(w * s["w"].sum())
                if n:
                    j = rng.choice(len(s["w"]), size=n, p=s["w"] / s["w"].sum())
                    n_tb += int(s["tb"][j].sum())
                    j = j[(s["m"][j] >= MAG_LO) & (s["m"][j] < MAG_HI)]
                    for q in parts:
                        parts[q].append(s[q][j])
            add = rng.integers(0, len(mem), size=int((cell == i).sum()))
            for q in parts:
                parts[q] = np.concatenate([*parts[q], mc[q][add]]) if parts[q] or len(add) else np.zeros(0)
            parts["det"] = parts["det"].astype(bool)
            sample[t] = [parts]
        r = infer(model, sample, rng, n_draw=1000)
        d = np.concatenate([r["families"][f]["dropouts"] for f in FAMILIES])
        rows.append({"dust_model": fam, "added_members": n_mem, "true_background": truth, "inferred": float(d.mean()), "sd": float(d.std()), "p2p5": float(np.percentile(d, 2.5)), "p97p5": float(np.percentile(d, 97.5))})
    t = pd.DataFrame(rows)
    out = {"n_trials": n_trials, "members_added_from": f"{len(mem)} listed substellar objects with Roman photometry", "by_added_members": {}}
    for n_mem, g in t.groupby("added_members"):
        dlt = g["inferred"] - g["true_background"]
        out["by_added_members"][str(n_mem)] = {"n": int(len(g)), "mean_true_background": float(g["true_background"].mean()), "mean_bias": float(dlt.mean()), "sd_of_error": float(dlt.std()), "mean_quoted_sd": float(g["sd"].mean()),
                                               "inside_95_percent_interval": float(((g["true_background"] >= g["p2p5"]) & (g["true_background"] <= g["p97p5"])).mean())}
    path = TABLE_DIR / "phase9_contamination_summary.json"
    full = json.loads(path.read_text())
    full["mock_validation"] = out
    path.write_text(json.dumps(full, indent=1, default=float))
    print("[mock]", json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="catalog", choices=["catalog", "geometry", "closure", "forward", "summary", "mock"])
    ap.add_argument("--families", nargs="+", default=["NONE", *FAMILIES], choices=["NONE", *FAMILIES])
    ap.add_argument("--realizations", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    ensure_dirs()
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.stage == "catalog":
        ctrl = build_control_catalog(args.workers)
        print(f"[control] {len(ctrl):,} sources in {ctrl['tile'].nunique()} tiles | Tier A {int(ctrl['is_bd_h2o_cand'].sum())} | "
              f"Tier B {int(ctrl['is_pmo_dropout_cand'].sum())} | {time.time() - t0:.0f}s")
    elif args.stage == "geometry":
        build_geometry()
    elif args.stage == "closure":
        stage_closure(args.realizations, args.workers)
    elif args.stage == "forward":
        stage_forward(args.families, args.realizations, args.workers)
    elif args.stage == "summary":
        stage_summary()
    elif args.stage == "mock":
        stage_mock()


if __name__ == "__main__":
    main()
