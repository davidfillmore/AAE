# Orion Nebula (`M42`, Roman `PID 1083`): Results

> **Status (December 15, 2026): a null result.** We searched Roman commissioning images of the Orion Nebula Cluster for new young brown dwarfs and planetary-mass objects and found none that we can claim. Most of the faint red sources that the search selects are background stars and galaxies seen through the cloud.
>
> The first version of this study (December 13 to 14, 2026) listed 107 of these sources as new substellar candidates. Reviews asked for tests that it lacked, and those tests reversed the conclusion. This report replaces it. [Section 8](#8-withdrawn-results) lists what was withdrawn. The earlier text, catalog, and figures remain in the Git history ([commit `e5ca55a`](https://github.com/davidfillmore/AAE/tree/e5ca55a/roman/orion_m42)).

**Contents:** [1. The search](#1-the-search) · [2. Misaligned mosaics](#2-parts-of-the-mosaics-are-misaligned) · [3. Brightness calibration](#3-brightness-calibration) · [4. Background test](#4-how-many-dropouts-are-background-sources) · [5. Water absorption](#5-water-absorption) · [6. What the colors tell](#6-what-the-roman-colors-tell) · [7. Other results](#7-other-results) · [8. Withdrawn results](#8-withdrawn-results) · [9. What still holds](#9-what-still-holds-from-the-first-version) · [10. Scripts and tables](#10-scripts-and-tables)

---

## 1. The Search

The images are the public Level 3 mosaics of the Nancy Grace Roman Space Telescope (Wide Field Instrument, Program 1083, observed October 8, 2026, `RomanCAL 1.2.0`). Six skycells cover 13.4′ × 9.0′ around the Trapezium (119 arcmin²) in five filters from 0.6 to 2.1 µm: `F062`, `F106`, `F146`, `F158`, and `F213`. The adopted distance is 400 pc.

The search selects **dropouts**: point sources that are clearly detected in `F158` and `F213` (S/N ≥ 10, `F213` ≥ 20.2 AB) but not in `F062`. A young planetary-mass object looks like this. So does an ordinary star behind enough dust. The selection finds 142 sources. Ten published catalogs and SIMBAD contain 35 of them; the other 107 are unmatched.

## 2. Parts of the Mosaics Are Misaligned

Each Level 3 skycell combines one to three detector images. In the cluster field some of these images are misaligned by up to 1.7″. A star then appears blurred or twice, and it loses 0.5 to 4 mag in that filter. No flag in the catalogs marks this.

We mapped the affected areas with the `context` array of each mosaic, which records the images that contribute to each pixel, and with stars of known brightness. The photometry is verified in all four filters of the selection in **33.9 of 119 arcmin² (28%)** and for **44 of the 142 dropouts**. In the off-cloud control field the verified fraction is 80%.

[![Verified area of the cluster mosaics and the flux lost in misaligned zones](outputs/figures/fig14_coadd_integrity.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig14_coadd_integrity.svg)

*Left: where the photometry is verified, with the 142 dropouts. Right: flux lost in each zone of constant input images. Zones with a single input agree with each other; zones that combine two or three lose up to 4.3 mag.*

Examples: [misaligned stars next to intact ones](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig15_misalignment_cutout_gallery.svg). Tables: [validity of each dropout](outputs/tables/phase11_candidate_validity.csv), [double images](outputs/tables/phase11_double_images.csv), [zones](outputs/tables/phase11_zone_health_science.csv).

## 3. Brightness Calibration

Catalog magnitudes are fainter than ground-based surveys by the following amounts, measured in the uncrowded control field:

| | `F062` | `F106` | `F146` | `F158` | `F213` |
|---|---:|---:|---:|---:|---:|
| Offset (mag) | 0.26 | 0.37 | 0.42 | 0.33 | 0.33 |
| of which our own aperture correction | 0.06 | 0.11 | 0.13 | 0.11 | 0.11 |

The rest (0.20 to 0.29 mag) belongs to the flux scale of `RomanCAL 1.2.0`. The colors `F106 − F158` and `F158 − F213` are correct to 0.04 mag in the control field and to 0.1 to 0.2 mag in the cluster field. Figure: [zero points and isochrones](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig16_zero_points_isochrones.svg).

## 4. How Many Dropouts Are Background Sources

Eight skycells of the same program lie 0.5° to 0.95° from the Trapezium, off the cloud. We passed them through the identical pipeline, dimmed and reddened each of their sources by the dust behind the cluster, inserted them into the cluster images, and repeated the selection. The number that passes is the number of background dropouts to expect.

That number depends strongly on the amount of dust, which published maps do not give well enough. We therefore measured the dust column from the near-infrared colors of the faint sources themselves. Only the colors enter this step, so the number of dropouts remains an independent test.

| Skycell | Observed | Expected, mapped dust | Measured dust / mapped dust | Expected, measured dust |
|---|---:|---:|---:|---:|
| `x39y56` | 18 | 22 | 1.7 (1.5–2.0) | 15 |
| `x39y57` | 9 | 15 | 1.5 (1.2–1.9) | 8 |
| `x40y56` | 16 | 17 | 1.0 (0.9–1.2) | 15 |
| `x40y57` | 1 | 0 | 1.6 (1.0–2.5) | 0 |
| **Verified area** | **44** | 54 | | **38 ± 6** |

[![Observed sources and the background predicted from the control field](outputs/figures/fig18_background_model.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig18_background_model.svg)

*Blue: observed. Orange: background predicted from the control field. (a) All point sources; the cluster appears as an excess at `F213` < 21. (b, c) Dropouts by magnitude and color. (d) Dropouts by skycell.*

- Background sources are the majority of the 44 with a probability of 96%.
- About 9 of the 44 are not background sources (at most 21 at 95% confidence). They lie among the brighter dropouts (9 observed at `F213` < 21 where 5 are expected) and near the Trapezium (5 observed within 0.35 pc where about one is expected). Several of these were known before.
- A model of the Galaxy (TRILEGAL) supports the control field: its star density at the position of the cluster equals the mean of the two control sides within 3%.

Tables: [background model](outputs/tables/phase9_contamination_summary.json), [Galactic model](outputs/tables/phase9b_galactic_model.json).

## 5. Water Absorption

Dwarfs of type M6.5 and later absorb light in water bands near 1.4 and 1.9 µm. Dust cannot imitate this. Archival JWST and HST images measure it without relying on Roman photometry.

| Data | Measured | With absorption | Late-type fraction |
|---|---:|---:|---|
| JWST/NIRCam, Program 1256 | 44 | 8 | 11% (5–23%) |
| HST/WFC3 ([Robberto et al. 2020](https://doi.org/10.3847/1538-4357/ab911e)) | 30 | 7 | 17% (7–33%) |
| Either | 64 | 13 | |

[![Water absorption of the dropouts in JWST and HST photometry](outputs/figures/fig19_water_band_tests.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig19_water_band_tests.svg)

*Sources in the shaded region show absorption. Triangles are sources that the first version selected on `F146` (its "Tier A").*

**None of the 13 is a secure new object.** Six are in the JWST lists of [Luhman (2024)](https://doi.org/10.3847/1538-3881/ad812a), two of them with spectra. Five have the negative HST color by which Robberto et al. (2020) identify M and L dwarfs. The other two are close to the limit: #2947 lies 1.3σ above it and #1719 0.9σ. JWST measured 37 dropouts that Luhman (2024) does not list. About four ordinary stars among them should pass the limit by chance, and only these two did.

**A second water band (added December 15, 2026).** JWST images at longer wavelengths cover the water band near 2.8 µm. There, #2947 shows a weak signal as well. Together, the two bands give a probability of 10 to 50% that it is a cool object, depending on the comparison sources. #1719 does not pass this test. #2705, a star just above our brightness limit, looks similar to #2947. Ice on dust can imitate the band, so only a spectrum can decide. Table: [second water band](outputs/tables/phase21_second_water_band.json).

Of the 107 sources once listed as new, 41 have been tested. One of them, #2947, shows absorption.

## 6. What the Roman Colors Tell

- **Classes and types carry no information about membership.** Simulated background sources receive the same mix of classes as the observed dropouts (χ² = 2.5 for 4 degrees of freedom, p = 0.61). For 22 known brown dwarfs the type estimated from Roman colors is unrelated to the true one.
- **Ordinary stars fit.** 41 of the 44 verified dropouts have the colors of a star behind at most 1.5 times the measured dust column.
- **Masses hold only for members**, and most dropouts are not members.
- **The sources are real.** Two readers inspected all 107 unmatched sources blind, mixed with 30 known stars and 30 known artifacts. Both graded 94 as isolated point sources, and neither graded any as an artifact. This does not show what they are. Both readers were instances of an AI model (Claude Fable 5.2).

Figure: [classes of real and simulated sources](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig20_classification_test.svg). Tables: [refit of the 142 dropouts](outputs/tables/phase12_refit_142.csv), [blind inspection](outputs/tables/phase16_vetting_summary.json).

## 7. Other Results

- **Known brown dwarfs.** For 11 objects with JWST spectra and verified photometry, `F158 − F213` is 0.21 ± 0.06 mag redder than the relation of [Honaker et al. (2026)](https://arxiv.org/abs/2612.08216) for young dwarfs. `F106 − F158` agrees (0.01 ± 0.11 mag). Part of the offset may be photometric.
- **Dust law.** The reddening slope allows `R_V` from 3.2 to 5.6 (68%) and does not decide between the values 3.1 and 5.5. Figure: [reddening slope and extinction map](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig17_reddening_and_extinction_map.svg).
- **Wide pairs.** The 142 dropouts contain no pair. The search recovers 24% of injected companions, so the limit is weak (9% of the sources at 95% confidence). Figure: [pair recovery](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig21_pair_recovery.svg).
- **Disks near the Trapezium.** With verified photometry, 7% of the stars within 0.20 pc (3 of 42) and 8% beyond 0.35 pc (5 of 59) show excess emission in `F213`. There is no trend (p = 1.0).

## 8. Withdrawn Results

| Claim of the first version | Why it was withdrawn |
|---|---|
| 107 new substellar candidates, 54 of them "Tier 1 Gold" | Most dropouts are background sources (Sections 4 to 6). |
| Spectral types, classes, and masses of the dropouts | Background sources receive the same values (Section 6). |
| 18 "Tier A" sources with water absorption in `F146` | All 18 lie where the `F146` images are misaligned. |
| #262 and #1183 as a 369 AU pair | Neither has verified photometry, and #262 has the HST color of a field star. |
| Disk fraction falling from 33.6% to 9.1% toward the Trapezium (p = 0.0016) | Light lost in `F158` looks like a disk. In zones with misaligned `F158` images 65% of the stars show an "excess", in verified zones 8%. |
| `R_V` = 5.39, 6σ from 3.1 | The method does not measure reddening. In the control field, which has no reddening sequence, it returns the slope of the intrinsic star colors. |
| Zero points off by 0.45 to 0.67 mag | 0.26 to 0.42 mag (Section 3). |
| In-flight agreement with Honaker et al. to +0.08 ± 0.10 mag | Replaced by 0.21 ± 0.06 mag (Section 7). |

A low p-value did not protect any of these claims. The statistics were correct, but the photometry behind them was not.

## 9. What Still Holds from the First Version

- **Depth.** The 3σ point-source limit in `F213` falls from 24.7–25.2 AB in the outskirts to 20.5–21.1 near the Trapezium because of nebular light ([figure](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig02_photometric_depth_and_qa.svg)).
- **Registration.** In verified zones, 96 to 99% of withheld stars are found at the predicted position in `F106`, `F158`, and `F213`, with median residuals of 22 to 29 mas ([figure](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig01_footprint_and_astrometry_qa.svg), [table](outputs/tables/phase11_withheld_registration.csv)).
- **Rejection of diffraction spikes.** The filter removes 2,930 of 6,227 entries and wrongly rejects 1.6% of injected stars. Spikes narrower than the stellar profile can escape it (7 to 34% of injected ones); none of the 44 verified dropouts is affected ([table](outputs/tables/phase14_spike_veto_audit.json)).
- **Proplyds.** The [cutouts](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig05_proplyd_cutout_gallery.svg) show compact objects near the Trapezium, among them the known proplyds 180-331 (#1399) and 112-152 (#230). The reanalysis did not test the other entries of this list.

## 10. Scripts and Tables

The [README](README.md) explains how to run them. Scripts `00` to `08` are the first analysis. They still define the source catalog and the selection; the interpretation in their output is superseded.

| Script | Purpose | Main output in `outputs/tables/` |
|---|---|---|
| `09a`, `09` | Control field, background model | `phase9_contamination_summary.json` |
| `09b` | Galactic star-count model | `phase9b_galactic_model.json` |
| `10` | Passbands, zero points, isochrones | `phase10_*` |
| `11` | Misaligned zones, double images, withheld stars | `phase11_*` |
| `12` | Test of the classification | `phase12_*` |
| `13` | Reddening slope, extinction map | `phase13_*` |
| `14` | Test of the spike filter | `phase14_spike_veto_audit.json` |
| `15` | Wide pairs | `phase15_*` |
| `16` | Blind inspection | `phase16_*` |
| `17` | JWST and HST water bands | `phase17_*` |
| `18` | Disk fraction, known brown dwarfs | `phase18_recheck.json` |
| `19` | Figures 14 to 21 | |
| `20` | Revised catalog of the 142 dropouts | [`orion_m42_f062_dropouts_revised.csv`](outputs/tables/orion_m42_f062_dropouts_revised.csv) |
| `21` | Second water band of #2947, #1719, and #2705 | [`phase21_second_water_band.json`](outputs/tables/phase21_second_water_band.json) |

## What Would Settle the Open Cases

Corrected mosaics could add the 72% of the field without verified photometry. Spectra, or photometry in and out of a water band, would settle single sources. The best targets are #2947, #1719, and the 13 dropouts with verified photometry that no water-band data cover (`disposition` = `untested, verified` in the revised catalog).
