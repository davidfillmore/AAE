# Orion Nebula (`M42`, Roman `PID 1083`): Faint Optical Dropouts, a Null Result

**Question:** are the faint red point sources in Roman's first Orion images new young brown dwarfs and planetary-mass objects?

**Answer:** mostly not. A control field predicts 38 ± 6 background stars and galaxies where 44 sources are observed, and JWST and HST photometry shows the water absorption of cool objects in 13 of 64 tested sources, none of them a secure new object. The 107 "new substellar candidates" of the first version of this study (December 13 to 14, 2026) are withdrawn.

> **Wiki:** [Overview](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Roman-First-Images-Overview) · [Data quality](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Commissioning-QA-and-Zero-Point-Audit) · [Dropout catalog](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Dropout-Catalog) · [Manuscript and reviews](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Manuscript-and-Valency-Review)

## Contents

| File | Description |
|---|---|
| [RESULTS.md](RESULTS.md) | Results, and what was withdrawn and why |
| [orion_m42_f062_dropouts_revised.csv](outputs/tables/orion_m42_f062_dropouts_revised.csv) | All 142 dropouts with the result of every test |
| [LITERATURE.md](LITERATURE.md) | Literature of December 2026 and the color relations of Honaker et al. (2026) |
| `outputs/tables/` | Products of every step (CSV and JSON) |
| `outputs/figures/` | Figures 1, 2, and 5 of the first analysis and 14 to 21 of the reanalysis (SVG) |
| `00_*.py` to `08_*.py` | First analysis: source catalog, selection, cross-match. Their labels ("PMO", "Gold") are superseded. |
| `09a_*.py` to `21_*.py`, `reanalysis_*.py` | Reanalysis: control field, mosaic checks, calibration, water bands, revised catalog |
| [`../../manifests/wfi_science_catalog.json`](../../manifests/wfi_science_catalog.json) | The 310 public Roman files used, with URLs and sizes |

### Columns of the revised catalog

| Column | Meaning |
|---|---|
| `disposition` | `water absorption` (13), `no water absorption` (51), `untested, verified` (13), `untested, not verified` (65) |
| `photometry_verified`, `coadd_*` | Whether the Roman photometry can be trusted, for the four filters of the selection and for each filter |
| `literature` | Match in earlier catalogs; `unmatched` does not mean new |
| `water_index_nircam`, `nircam_result` | Reddening-free water index from JWST; the limit is 0.525 |
| `F130N_F139M_wfc3`, `wfc3_result` | HST color of Robberto et al. (2020); negative means absorption |
| `roman_photometry_fits`, `A_V_if_reddened_star`, `mass_if_member_*` | What the Roman colors allow. This is not a statement on what a source is. |
| `class_v0.1`, `tier_v0.1` | Labels of the first version, kept for reference only |

## Reproducing the Study

1. Create the environment: `mamba env create -f ../../environment.yml && mamba activate roman`.
2. Set `ROMAN_ORION_ARCHIVE` to a folder with about 45 GB of free space and download the public files (38 GB; 310 files on AWS Open Data, no account needed):

   ```bash
   export ROMAN_ORION_ARCHIVE=/path/to/02_Orion_Nebula
   python -c "
   import json
   for f in json.load(open('../../manifests/wfi_science_catalog.json'))['files']:
       print(f['url'], f['rel_path'].split('02_Orion_Nebula/')[1])" |
   while read url file; do
       mkdir -p "$ROMAN_ORION_ARCHIVE/$(dirname "$file")"
       curl -fSL -C - --retry 5 "$url" -o "$ROMAN_ORION_ARCHIVE/$file"
   done
   ```

3. Run the first analysis. It builds the source catalog and the selection:

   ```bash
   for s in 00 01 01b 01c 02 03 04 05a 05b 06 07 08; do python ${s}_*.py; done
   ```

4. Run the reanalysis. The order follows the dependencies between the scripts; the `forward` stage takes hours.

   ```bash
   for s in catalog geometry closure; do python 09_contamination_control_field.py --stage $s; done
   python 10_passbands_and_isochrones.py
   for s in zones health census doubles withheld; do python 11_coadd_integrity_and_registration.py --stage $s; done
   python 17_independent_catalog_tests.py
   python 13_reddening_slope_and_nicer_validation.py --stages fetch
   for s in forward summary mock; do python 09_contamination_control_field.py --stage $s; done
   python 09b_galactic_model.py
   python 12_classification_refit.py
   python 13_reddening_slope_and_nicer_validation.py --stages slope,nicer,validate
   python 14_spike_veto_audit.py
   python 15_wide_pair_null_and_recovery.py
   for s in sheets score; do python 16_blind_vetting.py --stage $s; done
   python 18_published_results_recheck.py
   python 20_revised_catalog.py
   python 19_manuscript_figures.py
   python 21_second_water_band.py
   ```

`python reanalysis_lib.py` checks that the code reproduces the stored catalog and its 142 dropouts. `09a_select_control_field.py` documents how the control field was chosen. Its result is stored in `config.py` and in the file list, so it does not need to be run; it uses a download helper that is not part of this repository.

## Citations and Acknowledgments

- **Roman Space Telescope:** NASA / STScI MAST, commissioning Program 1083 (PI: Christina Hedges; `RomanCAL 1.2.0`), on AWS Open Data.
- **Water-band data:** JWST/NIRCam Program 1256; Robberto et al. (2020, ApJ 896, 79) for HST/WFC3.
- **Substellar objects and color relations:** Luhman (2024, AJ 168, 230); Luhman et al. (2024, ApJ 975, 162); Honaker et al. (2026, [arXiv:2612.08216](https://arxiv.org/abs/2612.08216)).
- **Dust maps and extinction law:** Lombardi et al. (2014, A&A 566, A45); Scandariato et al. (2011, A&A 533, A38); Gordon et al. (2023, ApJ 950, 86).
- **Models:** TRILEGAL (Girardi et al. 2005, A&A 436, 895); ATMO 2020 (Phillips et al. 2020, A&A 637, A38); BT-Settl (Allard et al. 2012).
- **Other catalogs:** ESA Gaia DR3; Drass et al. (2016); Meingast et al. (2016); Getman et al. (2005); Ricci et al. (2008); Robberto et al. (2013); Megeath et al. (2012); Muench et al. (2002); Hillenbrand & Carpenter (2000); 2MASS; UKIDSS; VHS; Pan-STARRS; CDS VizieR and SIMBAD; SVO Filter Profile Service; SPLAT.
- **AI use:** Claude Fable 5.2 (Anthropic) wrote and ran the reanalysis scripts and drafted these pages. The two readers of the blind inspection were instances of the same model. Gemini 4 Neon (Google) assisted with the first analysis.
