# Carina / NGC 3324 (Roman `PID 1059`): Results

> **Status (December 15, 2026).** The first version of this study (December 13 to 14) reported 239 young stars, 29 "flagship discoveries", and a surge of protostars behind the Cosmic Cliffs as evidence of triggered star formation. We tested these claims with a control field and with published JWST photometry at longer wavelengths.
>
> - **Many of the young stars are real.** JWST measured 72 of the 239. Of these, 40 have a clear infrared excess, 20 have none, and 12 are unclear.
> - **The surge is not confirmed.** About half of the "protostars" behind the cliffs with a clear JWST result are ordinary stars behind dust. Young stars are as common in front of the edge as behind it.
> - **Of the 29 discoveries, 3 are confirmed and 3 remain candidates.** Another 19 are undecided, and 4 are withdrawn.
>
> This report replaces the first one. [Section 7](#7-withdrawn-results) lists what was withdrawn. The earlier text, catalog, and figures remain in the Git history ([commit `a6be36e`](https://github.com/davidfillmore/AAE/tree/a6be36e/roman/carina_ngc3324)).

**Contents:** [1. Data](#1-data) · [2. The mosaics are well aligned](#2-the-mosaics-are-well-aligned) · [3. Dust imitates protostars](#3-dust-imitates-protostars) · [4. What JWST shows](#4-what-jwst-shows) · [5. Which sources remain](#5-which-sources-remain) · [6. The 29 discoveries](#6-the-29-discoveries) · [7. Withdrawn results](#7-withdrawn-results) · [8. What was not tested](#8-what-was-not-tested-again) · [9. Scripts and tables](#9-scripts-and-tables)

---

## 1. Data

The images are public Level 3 mosaics of the Nancy Grace Roman Space Telescope (Wide Field Instrument, Program 1059, observed October 23, 2026, `RomanCAL 1.2.0`). Four skycells cover 9.1′ × 9.1′ (6.2 × 6.2 pc at 2.35 kpc) in all eight filters from 0.6 to 2.1 µm. They show the cluster NGC 3324 with the massive star HD 92206, the cavity that it has blown into the cloud, and the bright edge of the cloud, the Cosmic Cliffs. The catalog holds 92,620 sources.

The new tests add two data sets:

- **A control field:** four skycells of the same mosaic at the same Galactic latitude that show plain star fields without a visible cluster or nebula. They went through the identical selection. The Spitzer catalog of young stars ([Kuhn et al. 2021](https://doi.org/10.3847/1538-4365/abe465)) has 1 entry there, against 43 in the Carina field. The skycells lie at least 11′ from the clusters NGC 3293 and Bochum 10, so a few of their stars could still belong to those.
- **JWST photometry:** magnitudes of 19,497 point sources at 2.0, 3.35, and 4.4 µm in a third of the field, including most of the edge ([Crompvoets et al. 2024](https://doi.org/10.3847/1538-3881/ad51fc)). We use their photometry, not their classification. Their stars match ours within 0.02″.

## 2. The Mosaics Are Well Aligned

In our [Orion study](../orion_m42/RESULTS.md), misaligned input images inside the mosaics caused several false results. The same test finds nothing of this kind here. The Carina mosaics combine 2 to 6 images at every point tested. Between areas with different sets of images, stars shift by at most 0.05 pixels (30 pixels in Orion), and their sharpness changes by at most 5%. These areas hold 85 to 93% of the sources. The control field passes as well. Table: [mosaic test](outputs/tables/phase6_mosaic_test.json).

## 3. Dust Imitates Protostars

Young stars with warm disks are too bright at 2.1 µm. The first version looked for this excess with an index that combines `F129`, `F158`, and `F213` and was meant to cancel the effect of dust. It does not cancel it.

[![Dust raises the index of ordinary stars, and JWST shows which sources have warm dust](outputs/figures/fig08_carina_dust_effect.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@acc8c3e/roman/carina_ngc3324/outputs/figures/fig08_carina_dust_effect.svg)

*Markers in (a) and (c): published "Class I" sources behind the edge of the cloud.*

- **(a) The index of ordinary stars rises with dust.** Its median is 0.11, 0.19, and 0.24 mag at `F158 − F213` = 1.0, 1.4, and 1.8. Real stellar spectra behind dust, observed through the real filters, predict the same. The published limit was 0.28 mag, so that behind thick dust a small scatter is enough to pass it.
- **(b) A field without a young cluster produces "protostars".** We placed the control field behind uniform dust. Without dust, 0.1 of 1,000 sources pass as "Class I" protostars. Behind 40 magnitudes of dust, 102 to 127 do. At 20 magnitudes it is 17 or 87, depending on the dust law.

Table: [dust effect](outputs/tables/phase7_dust_effect.json).

## 4. What JWST Shows

Roman data alone could not tell how many of the sources behind the edge are real. JWST can. At 4.4 µm, the warm dust around a young star is much brighter, and dust along the line of sight reddens less. We compare each source with ordinary stars behind the same amount of dust (panel c above). A source has an excess if it is at least 0.5 mag and 3σ brighter at 4.4 µm than expected from them, and none if the difference is below 0.3 mag.

- **About half of the "protostars" behind the edge are ordinary stars.** JWST measured 27 published "Class I" sources within 0.9 pc behind the edge. Of these, 11 have an excess, 10 have none, and 6 are unclear. The selection did find young stars: among stars there with `F129 − F158` ≥ 1.5, 8 of 21 published sources have an excess, but only 4 of 125 unpublished ones.
- **There is no surge among the stars that Roman can measure.** We counted all sources with an excess above 1 mag, published or not, at equal brightness after correction for dust. There are 5.0 ± 1.6 and 7.1 ± 1.7 per pc² in the two zones in front of the edge, 5.7 ± 1.4 directly behind it, and 0.4 ± 0.4 and 0.0 ± 0.4 farther in (panel b below). The density in the first 0.45 pc behind the edge is 0.9 times that in the 0.9 pc in front of it, with a 95% range of 0.5 to 1.8. This excludes the published five- to six-fold surge, but not a modest increase.
- **The label "Class I" followed the dust.** The first version gave it mainly to very red sources. Of its sources with a confirmed excess, 4 of 25 in front of the edge had this label, but 11 of 15 behind it. Their excess is not larger there (median 1.2 mag, against 1.5 mag in front). This does not show that none of them is a protostar; that needs longer wavelengths.
- **JWST alone shows the same.** Roman misses many sources with an excess, more of them behind the edge. We therefore also counted all JWST sources that are much redder than their neighbors, which lie behind the same dust. There are 33 in the 0.9 pc in front of the edge (7 per pc²), 23 in the first 0.45 pc behind it (8 per pc²), and 4 farther in (0.8 per pc²). Roman measured 18, 7, and 1 of them.
- **The reddest sources hug the edge.** JWST lists 18 sources that are at least 2 mag redder than their neighbors. Of these, 13 lie within 0.23 pc of the edge, and 6 are proposed driving stars of outflows ([Reiter et al. 2022](https://doi.org/10.1093/mnras/stac2820)). Roman measured only 4 of them.

So stars do form at the edge, as JWST had already shown. Roman's colors add no evidence that the radiation of HD 92206 triggered their birth.

[![Where the young stars are, and how they compare with the first version and the control field](outputs/figures/fig09_carina_revised_candidates.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@acc8c3e/roman/carina_ngc3324/outputs/figures/fig09_carina_revised_candidates.svg)

*(a) Positions. (b) Sources per pc² by distance from the edge, in the JWST field. (c) Sources that pass all Roman checks (Section 5) in both fields.*

Table: [JWST comparison](outputs/tables/phase8_jwst_comparison.json).

## 5. Which Sources Remain

Where JWST measured a source, its result decides. For the others we rely on stricter checks of the Roman data. The excess must lie clearly above that of ordinary stars with the same reddening, the images must look like a star, and the source must be neither too bright (`F158` < 18) nor too faint (`F213` > 22.5). JWST shows how reliable these checks are:

| Roman check | Published sources | Measured by JWST | Excess | None | Unclear |
|---|---:|---:|---:|---:|---:|
| Passes all checks | 52 | 22 | 19 | 1 | 2 |
| Passes without `F129` | 3 | 1 | 1 | 0 | 0 |
| No significant excess beyond dust | 92 | 29 | 13 | 9 | 7 |
| Extended, probably a galaxy | 30 | 2 | 1 | 1 | 0 |
| Too faint to exclude the background | 26 | 5 | 3 | 1 | 1 |
| `F129` not usable | 16 | 4 | 1 | 2 | 1 |
| Too bright for reliable photometry | 12 | 7 | 2 | 4 | 1 |
| Central pixels too bright (artefact) | 7 | 2 | 0 | 2 | 0 |
| Blended with a brighter star | 1 | 0 | 0 | 0 | 0 |

- **The strict checks work.** Of the 22 sources that pass all of them and have JWST data, 19 have an excess and 1 has none.
- **They miss many real young stars,** because the excess at 2.1 µm is small. Sources that fail are therefore undecided, not refuted.
- **The control field confirms this.** 52 published sources pass in Carina and 4 in the control field. About 5 background sources would pass behind Carina's dust.
- **Many of them vary.** Of 20 passing sources with good data in the VISTA survey ([Preibisch et al. 2014](https://doi.org/10.1051/0004-6361/201424045)), 6 have changed their brightness since then, against 4% of ordinary stars. This is typical of young stars.
- **They surround the cluster.** Their share falls from 4.9 of 1,000 sources within 1 pc of HD 92206 to 0.2 beyond 4 pc.

| Result | Of the 239 published sources |
|---|---:|
| **Infrared excess confirmed with JWST** | 34 |
| **Candidate:** passes the Roman checks, no JWST data | 32 |
| Infrared excess with JWST, but fainter than `F213` = 22: may be a galaxy | 5 |
| Undecided | 113 |
| No infrared excess with JWST: ordinary star | 19 |
| Extended in Roman images: probably a galaxy | 30 |
| Image artefact or blend | 6 |

Two of the confirmed sources are the stars of candidate jets that Reiter et al. (2022) found in Hubble and JWST images: source 16947 of HH c-3 and source 4147 of HH c-4. By chance, 0.08 such matches are expected.

The selection was also far from complete. It contains 25 of the 62 sources with an excess above 1 mag (`F213` < 21.5), and 3 of the 25 Spitzer young stars that Roman could measure.

An excess is strong evidence for a young star, but spectra are needed to confirm one. Fainter than `F213` = 22, sources with an excess are as common deep in the cloud as around the cluster, so they may be galaxies. We list them separately.

Table: [all sources with the result of every check](outputs/tables/carina_ngc3324_candidates_revised.csv), [summary](outputs/tables/phase9_revised_candidates.json).

## 6. The 29 Discoveries

| Result | Number | Objects |
|---|---:|---|
| **Infrared excess confirmed with JWST** | 3 | `CAR-CI-05`, `-06`, `-10` |
| **Candidate:** passes the Roman checks, no JWST data | 3 | `CAR-CI-11`, `-12`, `-13` |
| Infrared excess with JWST, but fainter than `F213` = 22: may be a galaxy | 1 | `CAR-OUT-04` |
| Undecided | 18 | `CAR-CI-01`, `-02`, `-03`, `-04`, `-07`, `-08`, `-09`, `-14`, `-15`, `-16`, `CAR-OUT-01`, `-03`, `CAR-VLM-04`, `-05`, `-06`, `-08`, `-09`, `-10` |
| No infrared excess with JWST: ordinary star | 1 | `CAR-OUT-02` |
| Extended in Roman images: probably a galaxy | 2 | `CAR-VLM-01`, `-02` |
| Image artefact or blend | 1 | `CAR-VLM-07` |

[![Two former brown-dwarf candidates next to stars of the same brightness](outputs/figures/fig10_carina_extended_candidates_cutout_gallery.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@acc8c3e/roman/carina_ngc3324/outputs/figures/fig10_carina_extended_candidates_cutout_gallery.svg)

*`CAR-VLM-01` and `-02`, presented as brown dwarfs with disks, are more extended than stars of the same brightness in every filter. They are also missing from the JWST list of point sources, although it covers their positions. `CAR-CI-12`, which remains a candidate, looks like a star. Each image is 1.6″ wide.*

## 7. Withdrawn Results

| Claim of the first version | What the tests show |
|---|---|
| Protostars are 5.0 to 6.4 times more common directly behind the Cosmic Cliffs | Not confirmed. Dust added ordinary stars and changed the class of real young stars (Section 4). |
| This confirms triggered star formation | Withdrawn. Outflows and very red sources in JWST data show that stars form at the edge, but not what triggered them. |
| An age sequence that ends with Roman's Class II and Class I sources | Withdrawn. The two classes differ mainly in the amount of dust in front of them. |
| 239 "high-purity" young stars | 34 are confirmed, 32 remain candidates, 118 are undecided, and 55 are withdrawn. |
| 9 disks around very low-mass stars or brown dwarfs | None is confirmed. Two are probably galaxies, one is blended with a brighter star, and six are undecided. |
| 4 hosts of JWST outflows | None coincides with a proposed driving star of an outflow. One has an infrared excess but may be a galaxy (`CAR-OUT-04`), and one has no excess (`CAR-OUT-02`). |
| Two pairs of protostars | No evidence. In this crowded field, a random position has another catalogued source within 0.8″ in 47% of cases. |
| Comparison with "VLT/HAWK-I" | The catalog used is the VISTA Carina Nebula Survey ([Preibisch et al. 2014](https://doi.org/10.1051/0004-6361/201424045)). |

## 8. What Was Not Tested Again

These results of the first version do not depend on the young-star selection. We did not repeat them:

- **Astrometry and depth:** 7.9 to 18.6 mas relative to *Gaia* DR3; 5σ depth of 25.3 to 26.6 AB. Figures: [footprint](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig01_carina_footprint_and_astrometry_qa.svg), [depth and zero points](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@acc8c3e/roman/carina_ngc3324/outputs/figures/fig02_carina_photometry_and_zp_audit.svg).
- **Dust law and extinction map:** `R_V` = 3.05 ± 0.21 from seven filters, and a map with 15″ resolution that peaks at `A_V` = 28.6 mag. The dust trend of Section 3 agrees with a normal law (`R_V` = 3.1). Figure: [extinction law and map](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig03_carina_8band_extinction_law_and_nicer.svg).
- **A bias in the official catalog:** next to bright nebulosity, the coarse background model of `RomanCAL 1.2.0` subtracts too much light from dark clouds and makes faint `F184` magnitudes 0.3 to 0.8 mag too faint. Photometry with a local background avoids this.
- **Images** of the known outflows HH 1002 and HH 1003A and of the dense cores: [close-ups](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig06_carina_outflows_and_cores_8band.svg). Their titles still carry the interpretation of the first version.

## 9. Scripts and Tables

The [README](README.md) explains how to run them. Scripts `00` to `05` are the first analysis. They still define the catalog, the extinction map, and the published selection; their young-star classes are superseded.

| Script | Purpose | Main output in `outputs/tables/` |
|---|---|---|
| `06a`, `06` | Control field; test of the mosaics | `phase6_control_field.json`, `phase6_mosaic_test.json` |
| `07` | Effect of dust on the selection | `phase7_dust_effect.json` |
| `08` | Comparison with JWST | `phase8_jwst_comparison.json` |
| `09` | Revised candidates | `phase9_revised_candidates.json`, [`carina_ngc3324_candidates_revised.csv`](outputs/tables/carina_ngc3324_candidates_revised.csv) |
| `10` | Figures 8 to 10 | |
| `tests_lib.py` | Shared code; run by itself it checks that the published 239 sources are reproduced | |
