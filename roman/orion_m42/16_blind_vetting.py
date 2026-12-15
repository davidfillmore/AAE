#!/usr/bin/env python3
"""Phase 16: blind visual audit of all 107 unmatched candidates with known stars and artefacts mixed in.

Review items: Valency W2/C2 (46 of the 107 sources were never inspected) and internal CR6 (the published grades
were assigned with the source class in view, and no control objects were included).

  sheets   draws every candidate, 30 control stars (Roman sources of the same brightness that JWST/NIRCam detects
           as point sources) and 30 control artefacts (entries rejected by the published ridge veto with a ridge
           score above 0.30) in one random order, with the same stretch rule and without any other information.
           The key is written to the archive drive and is not shown to the readers.
  score    joins the grades of the independent readers (outputs/tables/phase16_blind_grades.csv, columns number,
           reader, grade) with the key: control-sample performance, agreement between readers, and the
           disposition of every candidate.

Grades: P point-like and isolated; E extended, elongated or blended; A artefact (spike, filament, glare, edge);
U cannot be decided.

Products: contact sheets and key in REANALYSIS_DIR/vetting/, outputs/tables/phase16_vetting_summary.json,
outputs/tables/phase16_candidate_grades.csv.
"""
import argparse
import json

import asdf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import reanalysis_lib as rl
from config import REANALYSIS_DIR, TABLE_DIR, TILES, ensure_dirs, get_l3_path

VET_DIR = REANALYSIS_DIR / "vetting"
HALF, WIDE = 20, 70                      # 41 px = 2.3 arcsec, 141 px = 7.8 arcsec
COLS, ROWS = 2, 10
N_STARS = N_ARTEFACTS = 30


def sample() -> pd.DataFrame:
    master = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    cand = pd.read_csv(TABLE_DIR / "orion_m42_new_roman_substellar_catalog_107.csv")["source_id"]
    mags = master.loc[cand, "mag_F213"]
    rng = np.random.default_rng(16)
    jw = pd.read_parquet(REANALYSIS_DIR / "external_catalogs" / "nircam_forced_photometry.parquet")
    jw = jw[(jw["kind"] == "field") & (jw["snr_F162M"] > 15) & (jw["snr_F182M"] > 15)]
    stars = master.loc[jw["source_id"]]
    stars = stars[stars["mag_F213"].between(mags.min() - 0.7, mags.max())]
    art = master[master["is_spike_artifact"] & (master["ridge_med_det"] > 0.30) & (master["snr_F158"] >= 10) & (master["snr_F213"] >= 10)
                 & master["mag_F213"].between(mags.min() - 0.7, mags.max()) & ~master["sat_F213"] & ~master["sat_F158"]]
    parts = [pd.DataFrame({"source_id": cand, "kind": "candidate"}),
             pd.DataFrame({"source_id": rng.choice(stars.index, N_STARS, replace=False), "kind": "control_star"}),
             pd.DataFrame({"source_id": rng.choice(art.index, N_ARTEFACTS, replace=False), "kind": "control_artefact"})]
    d = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=161).reset_index(drop=True)
    d["number"] = np.arange(1, len(d) + 1)
    return d


def stage_sheets() -> None:
    VET_DIR.mkdir(parents=True, exist_ok=True)
    master = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    d = sample()
    d.to_csv(VET_DIR / "key.csv", index=False)
    stamps: dict = {}
    for t in TILES:
        rows = d[master.loc[d["source_id"], "tile"].to_numpy() == t]
        for f, h in (("F106", HALF), ("F158", HALF), ("F213", HALF), ("F213w", WIDE)):
            band = f[:4]
            with asdf.open(get_l3_path(t, band), lazy_load=True, memmap=True) as af:
                img = np.asarray(af["roman"]["data"], dtype=np.float32)
            for n, sid in zip(rows["number"], rows["source_id"]):
                s = master.loc[sid]
                x, y = int(round(s[f"x_{band}"])), int(round(s[f"y_{band}"]))
                st = np.full((2 * h + 1, 2 * h + 1), np.nan, dtype=np.float32)
                y0, y1, x0, x1 = max(y - h, 0), min(y + h + 1, 5000), max(x - h, 0), min(x + h + 1, 5000)
                st[y0 - y + h: y1 - y + h, x0 - x + h: x1 - x + h] = img[y0:y1, x0:x1]
                stamps[(n, f)] = st
    per = COLS * ROWS
    for k in range(0, len(d), per):
        fig, axs = plt.subplots(ROWS, COLS * 4 + 1, figsize=(11.5, 13.2), gridspec_kw={"wspace": 0.03, "hspace": 0.05, "width_ratios": [1] * 4 + [0.25] + [1] * 4})
        for a in axs.ravel():
            a.axis("off")
        for j in range(per):
            if k + j >= len(d):
                break
            n, r, c = k + j + 1, j % ROWS, j // ROWS
            for q, f in enumerate(("F106", "F158", "F213", "F213w")):
                st = stamps[(n, f)]
                a = axs[r, c * 5 + q]
                fin = st[np.isfinite(st)]
                if len(fin):
                    med = np.median(fin)
                    sd = 1.4826 * np.median(np.abs(fin - med))
                    a.imshow(st, origin="lower", cmap="gray", vmin=med - 2 * sd, vmax=med + 12 * sd, interpolation="nearest")
                if q == 0:
                    a.text(0.04, 0.96, str(n), color="yellow", fontsize=11, weight="bold", transform=a.transAxes, va="top")
                if r == 0:
                    a.set_title({"F213w": "F213 wide"}.get(f, f), fontsize=8)
        fig.savefig(VET_DIR / f"sheet_{k // per + 1:02d}.png", dpi=100, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
    print(f"[sheets] {len(d)} objects on {int(np.ceil(len(d) / per))} sheets in {VET_DIR}")


def stage_score() -> dict:
    key = pd.read_csv(VET_DIR / "key.csv")
    g = pd.read_csv(TABLE_DIR / "phase16_blind_grades.csv")
    w = g.pivot(index="number", columns="reader", values="grade")
    readers = list(w.columns)
    d = key.set_index("number").join(w)
    valid = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id")["status_tier_b_filters"]
    cat = pd.read_csv(TABLE_DIR / "orion_m42_new_roman_substellar_catalog_107.csv").set_index("source_id")
    out: dict = {"readers": readers, "n_objects": int(len(d)), "controls": {}}
    for r in readers:
        out["controls"][r] = {k: {v: int((d.loc[d["kind"] == k, r] == v).sum()) for v in "PEAU"} for k in ("control_star", "control_artefact", "candidate")}
    if len(readers) == 2:
        a, b = d[readers[0]], d[readers[1]]
        pa = float((a == b).mean())
        pe = float(sum((a == v).mean() * (b == v).mean() for v in "PEAU"))
        out["agreement"] = {"fraction": pa, "cohen_kappa": (pa - pe) / (1 - pe), "fraction_point_like_or_not": float(((a == "P") == (b == "P")).mean())}
    d["both_point_like"] = (d[readers] == "P").all(axis=1)
    d["any_artefact"] = (d[readers] == "A").any(axis=1)
    out["both_point_like"] = {k: [int(d.loc[d["kind"] == k, "both_point_like"].sum()), int((d["kind"] == k).sum())] for k in ("control_star", "control_artefact", "candidate")}
    c = d[d["kind"] == "candidate"].reset_index().set_index("source_id")
    c["photometry_verified"] = valid.loc[c.index] == "good"
    c["published_grade"], c["published_vetted"] = cat.loc[c.index, "vet_grade"].fillna(""), cat.loc[c.index, "visual_vetted"].astype(bool)
    c["priority_tier"] = cat.loc[c.index, "priority_tier"]
    out["candidates"] = {
        "previously_inspected": {"n": int(c["published_vetted"].sum()), "both_point_like": int((c["published_vetted"] & c["both_point_like"]).sum()), "any_artefact": int((c["published_vetted"] & c["any_artefact"]).sum())},
        "previously_uninspected": {"n": int((~c["published_vetted"]).sum()), "both_point_like": int((~c["published_vetted"] & c["both_point_like"]).sum()), "any_artefact": int((~c["published_vetted"] & c["any_artefact"]).sum())},
        "published_gold": {"n": int(c["published_grade"].str.contains("Gold").sum()), "both_point_like": int((c["published_grade"].str.contains("Gold") & c["both_point_like"]).sum())},
        "published_visual_rejects": {"n": int(c["priority_tier"].str.contains("Tier2").sum()), "both_point_like": int((c["priority_tier"].str.contains("Tier2") & c["both_point_like"]).sum())},
        "verified_photometry": {"n": int(c["photometry_verified"].sum()), "both_point_like": int((c["photometry_verified"] & c["both_point_like"]).sum())},
        "unverified_photometry": {"n": int((~c["photometry_verified"]).sum()), "both_point_like": int((~c["photometry_verified"] & c["both_point_like"]).sum())}}
    c[["number"] + readers + ["both_point_like", "any_artefact", "photometry_verified", "published_vetted", "published_grade", "priority_tier"]].to_csv(TABLE_DIR / "phase16_candidate_grades.csv")
    (TABLE_DIR / "phase16_vetting_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["sheets", "score"], required=True)
    args = ap.parse_args()
    ensure_dirs()
    stage_sheets() if args.stage == "sheets" else stage_score()


if __name__ == "__main__":
    main()
