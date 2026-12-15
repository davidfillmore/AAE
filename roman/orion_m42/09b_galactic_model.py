#!/usr/bin/env python3
"""Phase 9b: a Galactic star-count model next to the control field (review items Valency C11, internal CR3).

The background estimate of script 09 rests on two assumptions that a model of the Galaxy can test:

  counts         the control field contains the stars that the Galaxy has in this direction.  Its point sources are
                 compared, magnitude by magnitude, with TRILEGAL 1.6 (Girardi et al. 2005) at the same coordinates.
                 What the model does not explain at faint magnitudes are compact galaxies.
  interpolation  the mean of the control fields east and west of the cluster stands for the position of the
                 cluster, although star counts fall with Galactic latitude.

Stages: ``fetch`` submits three runs (control east, control west, cluster position; 0.1 deg^2 each, default
parameters, no dust, Roman filters of 2024) to the public web form and stores the simulated stars;
``compare`` writes outputs/tables/phase9b_galactic_model.json.
"""
import argparse
import json
import re
import subprocess
import time

import numpy as np
import pandas as pd

import reanalysis_columns as rc
import reanalysis_lib as rl
from config import REANALYSIS_DIR, TABLE_DIR, ensure_dirs

URL = "https://stev.oapd.inaf.it/cgi-bin/trilegal_1.6"
OUT_DIR = REANALYSIS_DIR / "control" / "trilegal"
FIELD_DEG2 = 0.1
POSITIONS = {"east": (209.037, -18.691), "west": (208.723, -20.115), "cluster": (209.011, -19.384)}     # mean l, b (deg)
# defaults of the public form in December 2026, except the filter set, the limiting band (8 = F213) and no dust
FORM = {
    "trilegal_version": "1.6", "gal_coord": "1", "eq_alpha": "0", "eq_delta": "0", "field": str(FIELD_DEG2),
    "photsys_file": "tab_mag_odfnew/tab_mag_Roman2024.dat", "icm_lim": "8", "mag_lim": "26", "mag_res": "0.1",
    "imf_file": "tab_imf/imf_chabrier_lognormal.dat", "binary_kind": "1", "binary_frac": "0.3", "binary_mrinf": "0.7", "binary_mrsup": "1",
    "output_printbinaries": "0", "extinction_kind": "0", "extinction_h_z": "110", "extinction_h_r": "100000", "extinction_rho_sun": "0.00015",
    "extinction_infty": "0.0378", "extinction_sigma": "0", "r_sun": "8700", "z_sun": "24.2",
    "thindisk_kind": "3", "thindisk_h_z0": "94.6902", "thindisk_hz_tau0": "5.55079e9", "thindisk_hz_alpha": "1.6666", "thindisk_h_r": "2913.36",
    "thindisk_r_min": "0", "thindisk_r_max": "15000", "thindisk_rho_sun": "55.4082", "thindisk_file": "tab_sfr/file_sfr_thindisk_mod.dat",
    "thindisk_a": "0.735097", "thindisk_b": "0",
    "thickdisk_kind": "3", "thickdisk_h_z": "800", "thickdisk_h_r": "2394.07", "thickdisk_r_min": "0", "thickdisk_r_max": "15000",
    "thickdisk_rho_sun": "0.0010", "thickdisk_file": "tab_sfr/file_sfr_thickdisk.dat", "thickdisk_a": "1", "thickdisk_b": "0",
    "halo_kind": "2", "halo_r_eff": "2698.93", "halo_q": "0.583063", "halo_rho_sun": "0.000100397", "halo_file": "tab_sfr/file_sfr_halo.dat",
    "halo_a": "1", "halo_b": "0",
    "bulge_kind": "2", "bulge_am": "2500", "bulge_a0": "95", "bulge_eta": "0.68", "bulge_csi": "0.31", "bulge_phi0": "15", "bulge_rho_central": "406.0",
    "bulge_cutoffmass": "0.01", "bulge_file": "tab_sfr/file_sfr_bulge_zoccali_p03.dat", "bulge_a": "1", "bulge_b": "-2.0e9",
    "object_kind": "0", "object_mass": "1280", "object_dist": "1658", "object_av": "1.504", "object_avkind": "1", "object_cutoffmass": "0.8",
    "object_file": "tab_sfr/file_sfr_m4.dat", "object_a": "1", "object_b": "0", "output_kind": "1", "submit_form": "Submit",
}
MAG_EDGES = np.arange(16.0, 24.01, 1.0)


def curl(args: list[str]) -> str:
    return subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "180", *args], check=True, capture_output=True, text=True).stdout


def stage_fetch(wait: float = 900.0) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (lon, lat) in POSITIONS.items():
        dest = OUT_DIR / f"trilegal_{name}.dat"
        if dest.exists():
            continue
        fields = FORM | {"gc_l": f"{lon:.3f}", "gc_b": f"{lat:.3f}"}
        page = curl([a for k, v in fields.items() for a in ("--form-string", f"{k}={v}")] + [URL])
        link = re.search(r"tmp/output\d+\.dat", page)
        if link is None:
            raise RuntimeError(f"TRILEGAL did not accept the run for {name}")
        t0 = time.time()
        while True:
            text = curl([f"https://stev.oapd.inaf.it/{link.group(0)}"])
            if "TRILEGAL normally terminated" in text:
                break
            if time.time() - t0 > wait:
                raise TimeoutError(f"TRILEGAL run for {name} did not finish in {wait:.0f} s")
            time.sleep(15)
        dest.write_text(text)
        print(f"[fetch] {name}: {text.count(chr(10)) - 2:,} stars", flush=True)


def read_model(name: str) -> pd.DataFrame:
    lines = (OUT_DIR / f"trilegal_{name}.dat").read_text().splitlines()
    cols = lines[0].lstrip("#").split()
    return pd.DataFrame([ln.split() for ln in lines[1:] if ln.strip() and not ln.startswith("#")], columns=cols).astype(float)


def stage_compare() -> dict:
    p09, p10 = rl.phase("09_contamination_control_field"), rl.phase("10_passbands_and_isochrones")
    bands, vega = p10.load_passbands(), p10.load_vega()
    to_ab = {f: float(bands[f].abmag(vega)[0]) for f in ("F062", "F106", "F158", "F213")}                  # AB magnitude of Vega
    zp = json.loads((TABLE_DIR / "phase10_zeropoint_audit.json").read_text())["control_field"]["summary_by_band"]["F213"]["weighted_mean_native"]
    ctrl = pd.read_parquet(p09.CONTROL_DIR / "control_catalog.parquet")
    parents, info = p09.select_parents(ctrl, rc.ColumnMaps())
    geo = p09.build_geometry()
    a_f213 = float(rc.BandExtinction(3.1, "G23").bands(np.array([info["control_aks_L14_median"]]))["F213"][0])

    # share of injected point sources that pass the same quality cuts, by magnitude (script 09, closure runs)
    cl = pd.concat([pd.read_parquet(f) for f in sorted((p09.FORWARD_DIR / "closure").glob("real_*.parquet"))], ignore_index=True)
    ok = np.logical_and.reduce([cl[f"cut_{c}"].to_numpy() for c in p09.QUALITY_CUTS]) & ~cl["blend_lost"].to_numpy()
    strict = (parents["c35_F158"].between(0.62, 0.96) & parents["c35_F213"].between(0.60, 0.96)).to_numpy()
    obs = parents[strict]
    model = {n: read_model(n)["F213"].to_numpy() + to_ab["F213"] + a_f213 + zp for n in POSITIONS}        # on the catalogue scale
    side = {"east": geo["control_east"]["area_geometric_arcmin2"], "west": geo["control_west"]["area_geometric_arcmin2"]}
    per = FIELD_DEG2 * 3600.0
    rows = []
    for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
        j = cl["inj_mag_F213"].between(lo, hi, inclusive="left").to_numpy()
        comp = float(ok[j].mean())
        n = {s: int(((obs["field"] == s) & obs["mag_F213"].between(lo, hi, inclusive="left")).sum()) for s in side}
        seen = sum(n.values()) / sum(side.values()) / comp
        m = {k: float(((v >= lo) & (v < hi)).sum() / per) for k, v in model.items()}
        mean = (m["east"] * side["east"] + m["west"] * side["west"]) / sum(side.values())
        rows.append({"F213_catalogue": [float(lo), float(hi)], "n_observed": sum(n.values()), "recovered_fraction": comp, "observed_per_arcmin2": seen,
                     "observed_error": float(np.sqrt(max(sum(n.values()), 1)) / sum(side.values()) / comp), "model_per_arcmin2": mean, "model_over_observed": mean / seen,
                     "east_over_west_observed": n["east"] / side["east"] / max(n["west"] / side["west"], 1e-9), "east_over_west_model": m["east"] / m["west"],
                     "cluster_over_mean_of_sides_model": m["cluster"] / (0.5 * (m["east"] + m["west"]))})
    t = pd.DataFrame(rows)

    def pooled(lo: float, hi: float) -> dict:
        s = t[[lo <= r[0] and r[1] <= hi for r in t["F213_catalogue"]]]
        m = {k: float(((v >= lo) & (v < hi)).sum()) for k, v in model.items()}
        n = {k: int(((obs["field"] == k) & obs["mag_F213"].between(lo, hi, inclusive="left")).sum()) for k in side}
        ratio = n["east"] / side["east"] / (n["west"] / side["west"])
        return {"F213_catalogue": [lo, hi], "observed_per_arcmin2": float(s["observed_per_arcmin2"].sum()), "model_per_arcmin2": float(s["model_per_arcmin2"].sum()),
                "model_over_observed": float(s["model_per_arcmin2"].sum() / s["observed_per_arcmin2"].sum()), "relative_error": float(np.sqrt(1.0 / sum(n.values()))),
                "east_over_west_observed": ratio, "east_over_west_observed_error": float(ratio * np.sqrt(1.0 / n["east"] + 1.0 / n["west"])), "east_over_west_model": m["east"] / m["west"],
                "cluster_over_mean_of_sides_model": m["cluster"] / (0.5 * (m["east"] + m["west"])), "cluster_ratio_error": float(np.sqrt(1.0 / m["cluster"] + 1.0 / (m["east"] + m["west"])))}

    out = {"model": "TRILEGAL 1.6, default parameters, no dust, Roman filters 2024 (Vega magnitudes converted to AB)", "positions_l_b": POSITIONS, "field_deg2": FIELD_DEG2,
           "ab_minus_vega": to_ab, "added_to_model_F213": {"control_field_extinction": a_f213, "catalogue_zero_point": zp},
           "observed": "control-field point sources that pass the quality and concentration limits, divided by the recovered fraction of injected sources",
           "by_magnitude": rows, "bright": pooled(17.0, 21.0), "faint": pooled(21.0, 23.0)}
    (TABLE_DIR / "phase9b_galactic_model.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print("[compare]", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("[compare] bright", out["bright"], "\n[compare] faint", out["faint"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    if not args.skip_fetch:
        stage_fetch()
    stage_compare()


if __name__ == "__main__":
    main()
