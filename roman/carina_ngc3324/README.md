# Carina Nebula Complex / NGC 3324 ("Cosmic Cliffs", Roman `PID 1059`) — 8-Band Dust Extinction Law, Triggered Star Formation & Embedded Protostars

> **Wiki Atlas:** [Overview: Dust Law & Triggered SF](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Cosmic-Cliffs-Overview) · [Commissioning QA & Background2D Audit](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Commissioning-QA-and-Background2D-Audit) · [29-Source Master Discovery Catalog](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Master-Discovery-Catalog) · [Visual Cutout Vetting Galleries](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Visual-Vetting-Galleries)

## Key Products in This Folder

| File | Description |
|---|---|
| [NEW_CARINA_DISCOVERIES_CATALOG.md](NEW_CARINA_DISCOVERIES_CATALOG.md) | Complete visually vetted Master Discovery Catalog of **29 Grade A/A+ Roman discoveries** (`16` Embedded Class I Protostars, `4` JWST MHO Outflow Hosts/Orphan-Outflow Candidates, `9` Optical-Dropout VLM/Substellar Disk YSOs; `29 PASS / 1 REJECT`) |
| [outputs/tables/carina_ngc3324_master_vetted_catalog.csv](outputs/tables/carina_ngc3324_master_vetted_catalog.csv) | Machine-readable CSV of all 30 visually audited candidates (`29 PASS / 1 REJECT`) |
| [outputs/tables/carina_ngc3324_yso_8band_full.csv](outputs/tables/carina_ngc3324_yso_8band_full.csv) | Machine-readable CSV of all **239 local-annulus L3-verified 8-band YSOs** (`146` Class II + `93` Class I) |
| [RESULTS.md](RESULTS.md) | Full 8-band science, `photom_0098` & `Background2D` commissioning QA, dust law, and triggered star-formation report |
| [LITERATURE.md](LITERATURE.md) | December 2026 arXiv audit + Spitzer (`SPICY`), JWST (`Reiter+2022`), and VLT/HAWK-I cross-match summary |
| [carina_ngc3324_walkthrough.ipynb](carina_ngc3324_walkthrough.ipynb) | Executed interactive Jupyter walkthrough (`Python (roman)` kernel) verifying all summary tables and figures |
| `outputs/figures/fig01`–`fig07c` | All 9 diagnostic figures, 8-band outflow/core close-ups, and 6-column visual cutout vetting galleries |
| `00_fetch_gaia_and_calib.py` → `05_expand_vetting_and_master_catalog.py` | End-to-end reproducible analysis pipeline |

## Data Source & Reproducibility

This study analyzes the contiguous **2×2 central skycell grid** (`160m57x55y30`, `x55y31`, `x56y30`, `x56y31`; `9.08′ × 9.08′` $\approx 6.2 \times 6.2\text{ pc}$ at $d = 2.35\text{ kpc}$, drizzled to `0.0550″/px`, 100% pixel coverage) of Roman Space Telescope WFI commissioning program **`PID 1059`** (PI: J. Schlieder, observed `2026-10-23`, processed with `RomanCAL 1.2.0` / `roman_wfi_photom_0098.asdf`, publicly released `2026-12-07`) across **all 8 Roman WFI imaging bands**: **`F062`, `F087`, `F106`, `F129`, `F146`, `F158`, `F184`, `F213`** (`32` L3 `_coadd.asdf` + `32` L4 `_cat.parquet` + `32` L4 `_segm.asdf` files).

1. Download the public L3/L4 files for the 4 core skycells from NASA/STScI AWS Open Data (`s3://stpubdata/roman/public/1059/`, anonymous `--no-sign-request`) or MAST (`https://mast.stsci.edu/search/roman_wfi/api/v0.1/`), organized under `$ROMAN_CARINA_ARCHIVE/Science_Data/{L3_Core_Skycells,L4_Core_Catalogs,L4_Core_Segmentation}/<FILTER>/`.
2. Export `ROMAN_CARINA_ARCHIVE=/path/to/01_Carina_Nebula_Complex` (or place data in `./data/`) and activate the `roman` environment (`mamba env create -f ../../environment.yml && mamba activate roman`).
3. Run the modular pipeline scripts in sequence:
   ```bash
   python 00_fetch_gaia_and_calib.py
   python 01_build_8band_master_catalog.py
   python 02_dust_extinction_law_and_nicer.py
   python 03_yso_census_and_triggered_sf.py
   python 04_embedded_protostars_and_cutouts.py
   python 05_expand_vetting_and_master_catalog.py
   ```

## Citations & Acknowledgments

- **Roman Space Telescope:** NASA / STScI MAST Commissioning Program `PID 1059` (`CAR 169.1: Mosaics and Dithers - BOXGAP6`, PI: Joshua Schlieder; `RomanCAL 1.2.0`, `roman_wfi_photom_0098.asdf`).
- **Astrometric & Archival Benchmarks:** ESA Gaia DR3 (`I/355/gaiadr3`); Preibisch et al. (2014, *A&A* 572, A116, `J/A+A/572/A116` VLT/HAWK-I); Reiter et al. (2022, *MNRAS* 517, 5382, [`arXiv:2210.01101`](https://arxiv.org/abs/2210.01101) JWST Cosmic Cliffs outflows); Kuhn et al. (2021, *ApJS* 254, 33, `J/ApJS/254/33` Spitzer `SPICY`); Ohlendorf et al. (2013, *A&A* 552, A14); Gordon et al. (2023, *ApJ* 950, 86, `G23` dust extinction law); Honaker, Gizis & Rothermich et al. (2026, [`arXiv:2612.08216`](https://arxiv.org/abs/2612.08216)); 2MASS; AllWISE; CDS VizieR & SIMBAD.
