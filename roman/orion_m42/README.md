# Orion Nebula (`M42` / Roman `PID 1083`) — Substellar Hunt, Honaker+2026 Validation & Trapezium Feedback

> **Wiki Atlas:** [Overview](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Roman-First-Images-Overview) · [Commissioning QA](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Commissioning-QA-and-Zero-Point-Audit) · [Honaker+2026 Benchmark](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Honaker-2026-In-Flight-Benchmark) · [107-Candidate Catalog](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Substellar-Candidate-Catalog) · [60-Candidate Visual Galleries](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Visual-Vetting-Galleries)

## Key Products in This Folder

| File | Description |
|---|---|
| [NEW_SUBSTELLAR_CATALOG.md](NEW_SUBSTELLAR_CATALOG.md) | Complete ranked catalog of all **107 brand-new Roman-only substellar candidates** (IAU designations, RA/Dec, native & ZP-anchored mags, Honaker+26 SpT, FWHM/ellipticity, vetting grades & notes) |
| [outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv](outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv) | Machine-readable CSV of the complete 107-candidate discovery catalog |
| [RESULTS.md](RESULTS.md) | Full 8-phase science, commissioning QA, and methodology report |
| [LITERATURE.md](LITERATURE.md) | December 2026 arXiv & VizieR literature audit + verbatim Honaker+2026 polynomial coefficients |
| [orion_m42_walkthrough.ipynb](orion_m42_walkthrough.ipynb) | Executed interactive Jupyter walkthrough (`Python (roman)` kernel) with on-demand 5-band L3 cutout inspector |
| `outputs/figures/fig01`–`fig13c` | All 17 diagnostic figures and 7-column visual cutout vetting galleries |
| `00_fetch_gaia_and_calib.py` → `08_vet_f106drop_and_build_catalog.py` | End-to-end reproducible analysis pipeline |

## Data Source & Reproducibility

This study analyzes the contiguous **3×2 central skycell grid** (`083m06x39..41, y56..57`, `13.39′ × 9.00′`, drizzled to `0.0550″/px`) of Roman Space Telescope WFI commissioning program **`PID 1083`** (PI: C. Hedges, observed `2026-10-08`, processed with `RomanCAL 1.2.0`, publicly released `2026-12-07`) across all 5 available bands: **`F062`, `F106`, `F146`, `F158`, `F213`** (`30` L3 `_coadd.asdf` + `30` L4 `_cat.parquet` files).

1. Download the public L3/L4 files for the 6 core skycells from NASA/STScI AWS Open Data (`s3://stpubdata/roman/public/1083/`, anonymous `--no-sign-request`) or MAST (`https://mast.stsci.edu/search/roman_wfi/api/v0.1/`), organized under `$ROMAN_ORION_ARCHIVE/Science_Data/{L3_Core_Skycells,L4_Core_Catalogs,L4_Core_Segmentation}/<FILTER>/`.
2. Export `ROMAN_ORION_ARCHIVE=/path/to/02_Orion_Nebula` and activate the `roman` environment (`mamba env create -f ../../environment.yml && mamba activate roman`).
3. Run the modular pipeline scripts in sequence:
   ```bash
   python 00_fetch_gaia_and_calib.py
   python 01_astrometry_and_catalog.py
   python 01b_spike_and_artifact_veto.py
   python 01c_recenter_and_rephot.py
   python 02_cmd_yso_populations.py
   python 03_extinction_and_rv.py
   python 04_substellar_candidates.py
   python 05a_fetch_literature_catalogs.py
   python 05b_crossmatch_substellar_and_proplyds.py
   python 06_honaker26_spectral_typing.py
   python 07_vet_young_pmo_cutouts.py
   python 08_vet_f106drop_and_build_catalog.py
   ```

## Citations & Acknowledgments

- **Roman Space Telescope:** NASA / STScI MAST Commissioning Program `PID 1083` (`CAR-916.5: Orion Nebula/Trapezium Cluster`, PI: Christina Hedges; `RomanCAL 1.2.0`).
- **Substellar Color Relations:** Honaker, E., Gizis, J., Rothermich, A. et al. (2026-12-04), *Empirical Color–Spectral Type Relations for M, L, and T Dwarfs in Roman WFI Filters*, [`arXiv:2612.08216`](https://arxiv.org/abs/2612.08216).
- **Astrometric & Literature Benchmarks:** ESA Gaia DR3; Luhman (2024, AJ 168, 230, `J/AJ/168/230`); Luhman et al. (2024, ApJ 975, 162, `J/ApJ/975/162`); Drass et al. (2016, MNRAS 461, 1734, `J/MNRAS/461/1734`); Meingast et al. (2016, A&A 587, A153, `J/A+A/587/A153`); Getman et al. (2005, ApJS 160, 319); Ricci et al. (2008, AJ 136, 2136); Robberto et al. (2013, ApJS 207, 10); Megeath et al. (2012, AJ 144, 192); Muench et al. (2002); Hillenbrand & Carpenter (2000); Gordon et al. (2023, G23 dust extinction law); CDS VizieR (Harvard CfA mirror) & SIMBAD.
