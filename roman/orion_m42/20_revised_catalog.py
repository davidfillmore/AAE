#!/usr/bin/env python3
"""Phase 20: revised catalogue of the 142 F062-dropouts, one row per source with every test applied to it.

It replaces the ranked list of 107 "new substellar candidates" (phases 7-8), whose tiers were based on photometry
and classes that scripts 09-18 show to be uninformative or affected by misaligned coadds.

disposition
  water absorption             1.4 micron absorption in archival JWST/NIRCam or HST/WFC3 photometry
  no water absorption          measured in NIRCam or WFC3 without absorption: probably not a late-type object
  untested, verified           Roman photometry verified, no water-band measurement
  untested, not verified       Roman photometry affected by misaligned or missing coadd inputs

Products: outputs/tables/orion_m42_f062_dropouts_revised.csv, outputs/tables/phase20_revised_catalog_summary.json.
"""
import json

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

import reanalysis_lib as rl
from config import FILTERS, TABLE_DIR


def main() -> None:
    master = pd.read_parquet(rl.MASTER_PATH).set_index("source_id")
    fit = pd.read_csv(TABLE_DIR / "phase12_refit_142.csv").set_index("source_id")
    val = pd.read_csv(TABLE_DIR / "phase11_candidate_validity.csv").set_index("source_id").loc[fit.index]
    ext = pd.read_csv(TABLE_DIR / "phase17_tier_b_external_photometry.csv").set_index("source_id").loc[fit.index]
    vet = pd.read_csv(TABLE_DIR / "phase16_candidate_grades.csv").set_index("source_id")
    m = master.loc[fit.index]
    c = SkyCoord(m["ra"].to_numpy() * u.deg, m["dec"].to_numpy() * u.deg)
    d = pd.DataFrame(index=fit.index)
    d["designation"] = [f"Roman-ONC J{a.to_string(unit=u.hourangle, sep='', precision=2, pad=True)}{b.to_string(sep='', precision=1, alwayssign=True, pad=True)}" for a, b in zip(c.ra, c.dec)]
    d["ra_deg"], d["dec_deg"] = m["ra"].round(6), m["dec"].round(6)
    for f in ("F106", "F158", "F213"):
        d[f"mag_{f}"], d[f"snr_{f}"] = m[f"mag_{f}"].round(3), m[f"snr_{f}"].round(1)
    d["lim3_F062"], d["lim3_F106"] = m["lim3_F062"].round(2), m["lim3_F106"].round(2)
    d["photometry_verified"] = val["status_tier_b_filters"] == "good"
    for f in FILTERS:
        d[f"coadd_{f}"] = val[f"status_{f}"]
    d["literature"] = fit["lit_class"].map({"New_Roman_Only_Candidate": "unmatched", "Known_Deep_NIR_PointSource": "known NIR point source",
                                           "Confirmed_JWST_Substellar": "known or JWST-selected substellar", "Confirmed_ONC_YSO_or_Xray": "young-star candidate"})
    d["water_index_nircam"], d["water_index_nircam_err"], d["nircam_result"] = ext["W_nircam"].round(3), ext["W_nircam_err"].round(3), ext["water_nircam"]
    d["F130N_F139M_wfc3"], d["F130N_F139M_err"], d["wfc3_result"] = ext["hst_F130N_F139M"], ext["hst_F130N_F139M_err"], ext["water_hst"]
    nir, hst = ext["water_nircam"], ext["water_hst"]
    # Robberto et al. (2020) classify sources with F130N - F139M < 0 as M and L dwarfs. Their catalogue was not among the ten of phase 5, which had these only as infrared sources.
    d.loc[(hst == "water") & (d["literature"] == "known NIR point source"), "literature"] = "M/L dwarf by HST colour (Robberto et al. 2020)"
    water = (nir == "water") | (hst == "water")
    dry = ~water & ((nir == "no_water") | (hst == "no_water"))
    d["disposition"] = np.select([water, dry, d["photometry_verified"]], ["water absorption", "no water absorption", "untested, verified"], default="untested, not verified")
    # what the Roman colours and brightness allow; this is not a statement on what a source is
    d["roman_photometry_fits"] = fit["interpretation"].map({"either": "reddened star or member", "star_only": "reddened star only", "member_only": "member only", "neither": "neither"})
    d["A_V_if_reddened_star"], d["dust_column_A_V"] = fit["star_av"].round(1), fit["dust_column_av"].round(1)
    for a in ("1", "3"):
        ok = fit[f"member_chi2_{a}Myr"] < 3.84
        d[f"mass_if_member_{a}Myr_mjup"] = fit[f"member_mass_{a}Myr"].where(ok).round(1)
    d["blind_grades"] = (vet["A"] + "/" + vet["B"]).reindex(fit.index)
    d["class_v0.1"], d["tier_v0.1"] = fit["honaker_class"], vet["priority_tier"].reindex(fit.index)
    order = {"water absorption": 0, "untested, verified": 1, "no water absorption": 2, "untested, not verified": 3}
    d = d.assign(_o=d["disposition"].map(order)).sort_values(["_o", "mag_F213"]).drop(columns="_o")
    d.to_csv(TABLE_DIR / "orion_m42_f062_dropouts_revised.csv")
    out = {"n": int(len(d)), "disposition": d["disposition"].value_counts().to_dict(),
           "disposition_by_literature": {k: g["disposition"].value_counts().to_dict() for k, g in d.groupby("literature")},
           "verified": int(d["photometry_verified"].sum()), "verified_by_literature": d.loc[d["photometry_verified"], "literature"].value_counts().to_dict(),
           "verified_by_disposition": d.loc[d["photometry_verified"], "disposition"].value_counts().to_dict(),
           "reason_not_verified": val.loc[~d["photometry_verified"].reindex(val.index), "status_tier_b_filters"].value_counts().to_dict(),
           "dropouts_in_F158_loss_zones": int((val["status_F158"] == "bad").sum()), "dropouts_in_F213_loss_zones": int((val["status_F213"] == "bad").sum()),
           "water_sources": [{"source_id": int(i), "designation": r["designation"], "F213": float(r["mag_F213"]), "verified": bool(r["photometry_verified"]), "literature": r["literature"],
                              "W": None if pd.isna(r["water_index_nircam"]) else float(r["water_index_nircam"]), "F130N_F139M": None if pd.isna(r["F130N_F139M_wfc3"]) else float(r["F130N_F139M_wfc3"])}
                             for i, r in d[d["disposition"] == "water absorption"].iterrows()]}
    (TABLE_DIR / "phase20_revised_catalog_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
