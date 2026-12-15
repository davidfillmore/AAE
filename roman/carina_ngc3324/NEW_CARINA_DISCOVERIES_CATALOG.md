# Master Visually Vetted Discovery Catalog — Carina / NGC 3324 ("Cosmic Cliffs", Roman `PID 1059`)

> **Superseded (December 15, 2026).** This list belongs to the first version of the study. Tests with a control field and with JWST confirm an infrared excess for 3 of these 29 sources (`CAR-CI-05`, `-06`, `-10`) and leave 3 as candidates (`CAR-CI-11`, `-12`, `-13`). Another 19 are undecided, and 4 are withdrawn. Use [carina_ngc3324_candidates_revised.csv](outputs/tables/carina_ngc3324_candidates_revised.csv), and see [RESULTS.md](RESULTS.md#6-the-29-discoveries).

This catalog compiles all **29 eyeball-vetted flagship Roman Space Telescope discoveries** (`29 PASS / 1 REJECT` out of `30` inspected across Visual Vetting Galleries A, B, and C) selected from our `239` local-annulus L3-verified YSOs and `36` extreme `F129`-dropout embedded sources in **NGC 3324 / Gum 31 (`PID 1059`)**.

- **Machine-Readable Catalog:** [`carina_ngc3324_master_vetted_catalog.csv`](outputs/tables/carina_ngc3324_master_vetted_catalog.csv)
- **Full 239-Source 8-Band YSO Table:** [`carina_ngc3324_yso_8band_full.csv`](outputs/tables/carina_ngc3324_yso_8band_full.csv)
- **Vetting Galleries:** [Gallery A (Class I)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07a_carina_vetting_class1_protostars.svg) · [Gallery B (VLM/BD Disks)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07b_carina_vetting_vlm_substellar_ysos.svg) · [Gallery C (Extra Class I & JWST MHO Hosts)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07c_carina_vetting_extra_protostars_and_outflows.svg)
- **Photometry:** Direct local-annulus aperture-corrected L3 AB magnitudes (`r_ap = 3.5 px = 0.19″`, `r_bg = 8–12 px = 0.44″–0.66″`), eliminating `RomanCAL 1.2.0` coarse `Background2D` dark-pillar bias; `>XX.X` indicates exact forced 3σ optical/NIR upper limits.
- **Novelty Verification:** Zero (`0 / 29`) are cataloged in **SIMBAD** or **SPICY** (Kuhn et al. 2021), and `26 / 29` (`90%`) were undetected even in deep **Preibisch et al. (2014) VISTA** imaging.

---

## 1. Deeply Embedded Class I Protostars (`16 / 16 PASS` — Galleries A & C)

| ID | Grade | RA (J2000) | Dec (J2000) | `F062` (3σ) | `F129` | `F158` | `F184` | `F213` | `F158−F213` | `ex_JHK` | $d_{\rm front}$ (pc) | $A_V^{\rm loc}$ | Visual & Scientific Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CAR-CI-01`** | **A+** | 159.22391 | -58.61424 | >26.3 | 25.14 | 22.71 | 21.05 | **19.76** | +2.94 | +1.22 | +0.01 | 9 | Knife-edge JWST Cosmic Cliffs rim (`8.9″` from `HH 1221`); isolated crisp Class I; NEW |
| **`CAR-CI-02`** | **A+** | 159.24879 | -58.57552 | >26.9 | 23.93 | 20.20 | 18.36 | **17.00** | +3.20 | +0.41 | +0.12 | 22 | Bright Class I (`F129−F213=+6.93`) with resolved bipolar/reflection cavity in North Rim |
| **`CAR-CI-03`** | **A+** | 159.22155 | -58.61270 | >27.2 | >26.8 | 24.44 | 22.33 | **20.65** | **+3.79** | — | +0.06 | 11 | `F129`-dropout Class 0/I + `0.8″` SW companion tucked in dark Cosmic Cliffs dust lane; NEW |
| **`CAR-CI-04`** | **A+** | 159.24294 | -58.55009 | >28.1 | 25.40 | 21.69 | 19.96 | **18.69** | +3.01 | +0.24 | +0.86 | 17 | Isolated crisp pinpoint Class I in $A_V=17$ North Rim wall; NEW |
| **`CAR-CI-05`** | **A+** | 159.24622 | -58.57158 | >27.6 | 25.23 | 22.68 | 21.34 | **20.21** | +2.47 | +0.65 | +0.26 | 23 | Isolated pinpoint Class I deep inside $A_V=23$ North Rim pillar core; NEW |
| **`CAR-CI-06`** | **A+** | 159.23712 | -58.59016 | >26.7 | 24.46 | 21.65 | 20.30 | **19.25** | +2.40 | +0.36 | +0.09 | 13 | Crisp Class I tucked `0.09 pc` behind glowing ionization front; NEW |
| **`CAR-CI-07`** | **A+** | 159.24594 | -58.58088 | >27.2 | 26.30 | 23.52 | 22.09 | **20.93** | +2.58 | +0.56 | +0.10 | 12 | Isolated Class I `8.6″` E of orphan JWST outflow `MHO 1648`; NEW |
| **`CAR-CI-08`** | **A** | 159.26135 | -58.55241 | >26.9 | 26.05 | 22.15 | 20.56 | **19.37** | +2.79 | -0.15 | +0.49 | 21 | `4″` N of `CAR-CI-12` (`fig06`); ultra-red $A_V\approx38$ core member or bg star; NEW |
| **`CAR-CI-09`** | **A** | 159.22687 | -58.53614 | >27.4 | >25.7 | 22.87 | 21.25 | **20.10** | +2.76 | -0.03 | +1.49 | 17 | Crisp `F129`-dropout behind $A_V=17$ wall; ultra-red $A_V\approx35$ source; NEW |
| **`CAR-CI-10`** | **A+** | 159.25411 | -58.57208 | >26.9 | 23.85 | 21.43 | 20.30 | **19.37** | +2.06 | +0.34 | +0.12 | 21 | Completely isolated Class I inside $A_V=21$ North Rim core; NEW |
| **`CAR-CI-11`** | **A+** | 159.25245 | -58.54474 | 27.7 | 24.22 | 20.91 | 19.04 | **17.30** | **+3.61** | **+1.16** | +0.85 | 13 | Blazing Class I (`F129−F213=+6.92`, `fig06` Row 6) `4.8″` from `[OPG2013] J103700.9` |
| **`CAR-CI-12`** | **A+** | 159.26122 | -58.55351 | 27.6 | 23.68 | 20.90 | 19.36 | **18.02** | +2.87 | +0.85 | +0.46 | 21 | Isolated Class I; southern member of `4″` (`~9,400 AU`) North Rim pair (`fig06` Row 5) |
| **`CAR-CI-13`** | **A+** | 159.25723 | -58.55151 | >27.3 | 23.17 | 21.17 | 20.01 | **19.02** | +2.15 | +0.78 | +0.58 | 20 | Isolated pinpoint Class I inside $A_V=20$ North Rim wall; NEW |
| **`CAR-CI-14`** | **A+** | 159.23148 | -58.59503 | 26.7 | 25.24 | 23.68 | 22.42 | **21.19** | +2.49 | **+1.48** | +0.08 | 12 | **Textbook RDI globulette!** Class I emerging from `2.5″` dark elephant-trunk head; NEW |
| **`CAR-CI-15`** | **A+** | 159.21197 | -58.63554 | >27.8 | 26.40 | 24.18 | 22.88 | **21.94** | +2.24 | +0.69 | +0.14 | 20 | Optical-dropout Class I tucked in dark curving Southern Ridge lane; NEW |
| **`CAR-CI-16`** | **A+** | 159.23910 | -58.56037 | >28.1 | 25.82 | 23.59 | 22.32 | **21.36** | +2.23 | +0.68 | +0.70 | 21 | Isolated optical-dropout Class I inside $A_V=21$ North Rim pillar core; NEW |

---

## 2. JWST Cosmic Cliffs MHO Outflow Host & Orphan-Outflow Candidates (`4 / 4 PASS` — Gallery C)

Directly cross-matched against **Reiter et al. (2022; `MNRAS 517, 5382`, `arXiv:2210.01101`)** JWST/NIRCam outflows (`MHO 1631–1654`):

| ID | Grade | RA (J2000) | Dec (J2000) | `F062` (3σ) | `F129` | `F158` | `F184` | `F213` | `ex_JHK` | JWST Outflow Assoc. | Visual & Scientific Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`CAR-OUT-01`** | **A+** | 159.22015 | -58.62745 | 26.8 | 23.71 | 22.05 | 20.93 | **20.09** | **+0.87** | **`MHO 1650` (`2.9″`)** | Embedded Class I with **visible collimated NE/NW jet cavity** (`J103653.1-583737`) |
| **`CAR-OUT-02`** | **A+** | 159.24475 | -58.57865 | >27.0 | 23.90 | 22.08 | 21.15 | **20.56** | +0.31 | **`MHO 1648` (`7.6″`)** | Optical-dropout Class I in dark dust pocket near **orphan** `MHO 1648` ("no obvious driving source" in Reiter+22); candidate host! |
| **`CAR-OUT-03`** | **A+** | 159.27234 | -58.62439 | >27.8 | 23.79 | 23.41 | 23.22 | **22.93** | +0.44 | **`MHO 1631` (`4.1″`)** | Isolated optical-dropout VLM/BD disk YSO (`M_F213≈10.6`) near **orphan** H II-region outflow `MHO 1631` |
| **`CAR-OUT-04`** | **A+** | 159.25525 | -58.62340 | >27.3 | 24.01 | 23.64 | 23.40 | **23.12** | +0.49 | **`MHO 1654` (`1.9″`)** | Isolated optical-dropout VLM/BD disk YSO (`M_F213≈10.7`) `1.9″` from **orphan** `MHO 1654`; substellar outflow host candidate! |

---

## 3. Optical-Dropout Very Low-Mass / Substellar Disk YSO Candidates (`9 / 10 PASS` — Gallery B)

> **Follow-Up Note:** `CAR-VLM-01, 02, 07, 09` (`F213 = 22.09–23.52`, `M_F213 ≈ 8.9–10.6`, `~20–75 M_Jup` at `1–2 Myr`, `d = 2.35 kpc`) sit directly on or inside the compressed Cosmic Cliffs rim. For fainter `F213 = 23.5–23.8` candidates (`CAR-VLM-04, 05, 06, 08, 10`), compact high-redshift dusty starburst galaxies/AGN remain an alternative interpretation pending JWST/NIRSpec or Roman G150 Grism spectroscopy.

| ID | Grade | Status | RA (J2000) | Dec (J2000) | `F062` (3σ) | `F129` | `F158` | `F184` | `F213` | `ex_JHK` | $M_{F213}$ | $d_{\rm front}$ (pc) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CAR-VLM-01`** | **A+** | **PASS** | 159.27838 | -58.56803 | >27.1 | 24.04 | 23.10 | 22.58 | **22.09** | +0.51 | 9.69 | -0.15 | Flagship `~25–75 M_Jup` BD disk right on ionization front |
| **`CAR-VLM-02`** | **A+** | **PASS** | 159.14587 | -58.63151 | >26.5 | 25.24 | 23.94 | 23.18 | **22.59** | +0.55 | 8.88 | +1.14 | Flagship embedded `~35–75 M_Jup` BD disk in $A_V=10$ wall |
| `CAR-VLM-03` | `R` | `REJECT` | 159.16553 | -58.53972 | >27.9 | 25.52 | 24.89 | 24.47 | 24.04 | +0.61 | 11.20 | +2.42 | **REJECTED:** bright star diagonal diffraction spike crosses aperture |
| **`CAR-VLM-04`** | **A** | **PASS** | 159.16265 | -58.54999 | >28.0 | 24.66 | 24.13 | 23.90 | **23.47** | +0.49 | 10.86 | +2.20 | Isolated compact PSF; `<25 M_Jup` BD disk or faint dusty galaxy |
| **`CAR-VLM-05`** | **A** | **PASS** | 159.21903 | -58.54972 | >28.1 | 25.10 | 24.52 | 24.12 | **23.82** | +0.50 | 10.93 | +1.31 | Isolated compact PSF in $A_V=10$ wall; BD disk or red galaxy |
| **`CAR-VLM-06`** | **A** | **PASS** | 159.25302 | -58.52566 | >28.1 | 24.94 | 24.33 | 24.07 | **23.76** | +0.35 | 11.04 | +1.17 | Isolated compact PSF in $A_V=8$ wall; BD disk or red galaxy |
| **`CAR-VLM-07`** | **A+** | **PASS** | 159.27789 | -58.52514 | >27.7 | 24.93 | 24.12 | 23.59 | **23.24** | +0.48 | 10.05 | +0.78 | Crisp `~25–50 M_Jup` BD disk inside compressed $A_V=12$ North Rim |
| **`CAR-VLM-08`** | **A** | **PASS** | 159.32865 | -58.60782 | >27.1 | 24.71 | 24.37 | 23.98 | **23.84** | +0.53 | 11.60 | -1.99 | Crisp PSF in low-$A_V$ cavity; `<25 M_Jup` BD or compact dusty galaxy |
| **`CAR-VLM-09`** | **A+** | **PASS** | 159.27220 | -58.52746 | >27.8 | 24.87 | 24.20 | 23.96 | **23.52** | +0.40 | 10.56 | +0.80 | Crisp `~20–40 M_Jup` BD disk inside compressed $A_V=10$ North Rim |
| **`CAR-VLM-10`** | **A** | **PASS** | 159.20482 | -58.53356 | >27.4 | 25.04 | 24.44 | 24.12 | **23.76** | +0.47 | 10.85 | +1.92 | Isolated compact PSF behind wall; BD disk or faint red galaxy |

[![Gallery C: Additional High-Excess Class I Protostars & JWST MHO Outflow Candidates](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07c_carina_vetting_extra_protostars_and_outflows.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07c_carina_vetting_extra_protostars_and_outflows.svg)
