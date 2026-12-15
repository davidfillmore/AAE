# Carina / NGC 3324 ("Cosmic Cliffs", Roman `PID 1059`): Young Stars, Dust Law, and Cloud Map

**Question:** does the radiation of the massive star HD 92206 trigger the birth of new stars behind the Cosmic Cliffs?

**Answer:** Roman's colors cannot tell. The surge of protostars behind the cliffs that the first version of this study reported (December 13 to 14, 2026) is not confirmed. Young stars are as common in front of the edge as behind it. Of the 239 published young stars, 34 are confirmed with JWST and 32 remain candidates.

> **Wiki:** [Overview](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Cosmic-Cliffs-Overview) · [Data quality](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Commissioning-QA-and-Background2D-Audit) · [Candidate catalog](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Candidate-Catalog)

## Contents

| File | Description |
|---|---|
| [RESULTS.md](RESULTS.md) | Results, and what was withdrawn and why |
| [carina_ngc3324_candidates_revised.csv](outputs/tables/carina_ngc3324_candidates_revised.csv) | The 239 published sources and the 29 former discoveries with the result of every check |
| [LITERATURE.md](LITERATURE.md) | Literature of December 2026 and other catalogs of the field |
| `outputs/tables/` | Products of every step (CSV and JSON). `phase0` to `phase2`, `phase6` to `phase9`, and the revised catalog are current. `phase3` holds constants that the tests use, but its young-star counts are superseded. |
| `outputs/figures/` | Figures 1, 2, 3, and 6 of the first analysis and 8 to 10 of the new tests (SVG) |
| **Superseded tables** | `carina_ngc3324_top20_vetted_discoveries.csv`, `carina_ngc3324_master_vetted_catalog.csv`, and `phase5_*.json` in `outputs/tables/` belong to the first version. Scripts `05` and `09` read the two lists. Other files of the first version were removed and remain in the [Git history](https://github.com/davidfillmore/AAE/tree/9fe1992/roman/carina_ngc3324). Running scripts `03` to `05` creates some of them again. |
| `00_*.py` to `05_*.py` | First analysis: catalog, dust law, extinction map, published selection. Their young-star classes are superseded. |
| `06a_*.py` to `10_*.py`, `tests_lib.py` | Control field, effect of dust, comparison with JWST, revised candidates |
| [`../../manifests/wfi_science_catalog.json`](../../manifests/wfi_science_catalog.json) | Public Roman files used, with URLs and sizes (`"target": "carina"`) |

### Main columns of the revised catalog

| Column | Meaning |
|---|---|
| `result` | Final result: confirmed, candidate, undecided, no excess, galaxy, or artefact |
| `roman_check` | Outcome of the checks with Roman data alone |
| `jwst_excess_4p4um`, `jwst_excess_error`, `jwst_verdict` | Excess at 4.4 µm over ordinary stars behind the same dust (mag), its error, and the verdict. Empty without JWST data. |
| `published_class`, `published_index` | Class and excess index of the first version |
| `excess_beyond_dust`, `excess_sigma` | The same index above that of ordinary stars with the same reddening |
| `second_index_excess`, `second_index_sigma` | The same from `F158`, `F184`, and `F213` |
| `d_front_pc` | Distance from the edge of the cloud in parsecs, negative in front of it |

In the code, names that start with `hawki` refer to the VISTA survey. The first version had named the wrong instrument.

## Reproducing the Study

1. Create the environment: `mamba env create -f ../../environment.yml && mamba activate roman`.
2. Set `ROMAN_CARINA_ARCHIVE` to a folder with about 40 GB of free space and download the public files (34 GB; 276 files on AWS Open Data, no account needed):

   ```bash
   export ROMAN_CARINA_ARCHIVE=/path/to/01_Carina_Nebula_Complex
   python -c "
   import json
   for f in json.load(open('../../manifests/wfi_science_catalog.json'))['files']:
       if f['target'] == 'carina': print(f['url'], f['rel_path'].split('01_Carina_Nebula_Complex/')[1])" |
   while read url file; do
       mkdir -p "$ROMAN_CARINA_ARCHIVE/$(dirname "$file")"
       curl -fSL -C - --retry 5 "$url" -o "$ROMAN_CARINA_ARCHIVE/$file"
   done
   ```

3. Run the first analysis, then the tests:

   ```bash
   for s in 00 01 02 03 04 05; do python ${s}_*.py; done
   for s in catalog select images; do python 06_control_field.py --stage $s; done
   for s in 07 08 09 10; do python ${s}_*.py; done
   ```

Other catalogs, including the JWST photometry, are downloaded from VizieR. `python tests_lib.py` checks that the code reproduces the 92,620 sources and the 239 published candidates. `06a_select_control_field.py` documents how the control field was chosen. Its result is stored in `config.py` and in the file list, so it does not need to be run; it uses a download helper that is not part of this repository.

## Citations and Acknowledgments

- **Roman Space Telescope:** NASA / STScI MAST, commissioning Program 1059 (PI: Joshua Schlieder; `RomanCAL 1.2.0`, `roman_wfi_photom_0098.asdf`), on AWS Open Data.
- **JWST photometry:** Crompvoets et al. (2024, AJ 168, 63), VizieR `J/AJ/168/63`.
- **Young stars and outflows:** Kuhn et al. (2021, ApJS 254, 33; Spitzer SPICY); Reiter et al. (2022, MNRAS 517, 5382; JWST); Ohlendorf et al. (2013, A&A 552, A14).
- **Dust and stellar spectra:** Gordon et al. (2023, ApJ 950, 86); Fitzpatrick (1999, PASP 111, 63); Pickles (1998, PASP 110, 863); SVO Filter Profile Service; Schlafly & Finkbeiner (2011, ApJ 737, 103) through the IRSA dust service.
- **Other catalogs:** ESA Gaia DR3; Preibisch et al. (2014, A&A 572, A116; VISTA); 2MASS; AllWISE; CDS VizieR and SIMBAD.
- **AI use:** Claude Fable 5.2 (Anthropic) wrote and ran the tests and drafted these pages; a separate instance of the same model reviewed them.
