#!/usr/bin/env python3
"""Phase 18: two further published results re-derived from verified photometry.

  benchmark   In-flight colours of the spectroscopically typed ONC brown dwarfs against the Honaker et al. (2026)
              young polynomials (review items CR5, W6, W8), with the colour zero points measured in the control
              field and separately for objects in verified and unverified coadd zones.
  discs       K-band excess fraction against distance from the Trapezium (manuscript Section 7.2).  The excess is
              measured with F158 - F213, so flux lost in F158 imitates a disc.

Product: outputs/tables/phase18_recheck.json.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

import reanalysis_lib as rl
from config import TABLE_DIR, ensure_dirs

NIR = ("F106", "F158", "F213")


def robust(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return {"n": int(len(v)), "values": [round(float(x), 3) for x in v]}
    med = float(np.median(v))
    sd = float(1.4826 * np.median(np.abs(v - med)))
    return {"n": int(len(v)), "median": med, "robust_sd": sd, "standard_error_of_median": float(1.2533 * np.std(v, ddof=1) / np.sqrt(len(v))), "n_positive": int((v > 0).sum())}


def main() -> None:
    ensure_dirs()
    p11 = rl.phase("11_coadd_integrity_and_registration")
    master = pd.read_parquet(rl.MASTER_PATH)
    maps = p11.load_validity("science")
    status = {f: p11.source_status(master, maps, (f,)) for f in NIR}
    master["verified_nir"] = np.logical_and.reduce([status[f] == 1 for f in NIR])
    for f in NIR:
        master[f"status_{f}"] = status[f]
    zp = json.loads((TABLE_DIR / "phase10_summary.json").read_text())["d_zero_points"]["stratified_by_tile_group"]
    band = {f: zp[f]["control_field"]["weighted_mean_native"] for f in NIR}
    shift = {"106_158": band["F106"] - band["F158"], "158_213": band["F158"] - band["F213"]}
    out = {"control_field_colour_zero_points": shift}

    # benchmark
    b = pd.read_csv(TABLE_DIR / "phase6_honaker26_inflight_validation.csv").merge(master[["source_id", "verified_nir", "status_F158", "c35_F158"]], on="source_id")
    b = b[~b["has_disk_irex"] & b["spt_num"].between(6.5, 16.0)]
    res = {}
    for name, s in (("all", b), ("verified", b[b["verified_nir"]]), ("not verified", b[~b["verified_nir"]]), ("NIRSpec all", b[b["sample"] == "JWST_NIRSpec"]),
                    ("NIRSpec verified", b[(b["sample"] == "JWST_NIRSpec") & b["verified_nir"]])):
        res[name] = {c: robust(s[f"res_young_{c}"] - shift[c]) for c in ("106_158", "158_213")}
        print(f"[benchmark] {name:18s} " + " | ".join(f"{c}: {res[name][c]}" for c in res[name]))
    out["honaker_benchmark_control_zero_points"] = res
    out["honaker_synthetic_rms"] = {"106_158": 0.1698, "158_213": 0.1121}

    # disc fraction
    d = master[master["common_depth_feedback_sample"].astype(bool)].copy()
    r, ex = d["r_trap_pc"].to_numpy(), d["is_ir_excess_yso"].to_numpy(bool)
    disc = {}
    for name, m in (("published", np.ones(len(d), bool)), ("verified", d["verified_nir"].to_numpy(bool)), ("not verified", ~d["verified_nir"].to_numpy(bool))):
        inner, mid, outer = m & (r < 0.20), m & (r >= 0.20) & (r < 0.35), m & (r >= 0.35)
        t = [[int((inner & ex).sum()), int((inner & ~ex).sum())], [int((outer & ex).sum()), int((outer & ~ex).sum())]]
        rho = spearmanr(r[m], ex[m].astype(float))
        disc[name] = {"n": int(m.sum()), "inner_lt_0p20pc": [t[0][0], int(inner.sum())], "middle": [int((mid & ex).sum()), int(mid.sum())], "outer_ge_0p35pc": [t[1][0], int(outer.sum())],
                      "fisher_p": float(fisher_exact(t)[1]), "spearman_rho": float(rho.statistic), "spearman_p": float(rho.pvalue)}
        print(f"[discs] {name}: {disc[name]}")
    g = d[d["status_F158"] == 1]
    x = d[d["status_F158"] == -1]
    disc["excess_fraction_by_F158_zone"] = {"good": [int(g["is_ir_excess_yso"].sum()), int(len(g))], "bad": [int(x["is_ir_excess_yso"].sum()), int(len(x))],
                                            "fisher_p": float(fisher_exact([[int(g["is_ir_excess_yso"].sum()), int((~g["is_ir_excess_yso"].astype(bool)).sum())], [int(x["is_ir_excess_yso"].sum()), int((~x["is_ir_excess_yso"].astype(bool)).sum())]])[1])}
    print("[discs] by F158 zone:", disc["excess_fraction_by_F158_zone"])
    out["disc_fraction"] = disc
    (TABLE_DIR / "phase18_recheck.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
