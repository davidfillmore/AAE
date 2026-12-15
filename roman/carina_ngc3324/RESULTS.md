# 8-Band Optical-to-NIR Astrophysics of Carina / NGC 3324 ("Cosmic Cliffs") with the Nancy Grace Roman Space Telescope (`PID 1059`)

**Target:** NGC 3324 / Gum 31 H II Cavity & "Cosmic Cliffs" Ionization Rim ($d = 2.35\text{ kpc}$, $DM = 11.86\text{ mag}$)  
**Dataset:** Roman Space Telescope WFI Commissioning Program **`PID 1059`** (`CAR 169.1: Mosaics and Dithers - BOXGAP6`, PI: J. Schlieder; observed 2026-10-23, `1,290.8 s` coadds, `RomanCAL 1.2.0`, `roman_wfi_photom_0098.asdf`)  
**Coverage:** Contiguous `2×2` core skycell grid (`160m57x55y30`, `x55y31`, `x56y30`, `x56y31`; `9.08′ × 9.08′` $\approx 6.2 \times 6.2\text{ pc}$) at 100% finite pixel coverage across **all 8 Roman WFI imaging filters** (`F062, F087, F106, F129, F146, F158, F184, F213` = `0.62–2.13 µm`; `32` L3 coadds + `32` L4 catalogs + `32` L4 segmentation maps, `18.35 GiB`).

---

## Executive Summary

1. **Major Commissioning Calibration Leap (`PID 1059` / `photom_0098` vs. Orion `PID 1083` / `photom_0097`) + Critical PDR Pipeline Discovery:**
   - Across `92,620` unique `F213`-anchored sources (`47,927` clean point sources; `10,004` detected in all 8 bands), raw `RomanCAL 1.2.0` astrometry vs. `2,337` Gaia DR3 anchors is already `12–28 mas` (zero Orion-style `0.35″` per-SCA jumps), tightening to **`7.9–18.6 mas` (`<0.35 px`)** across all 8 bands after a single per-tile shift.
   - Direct L3 PSF cores scale smoothly from `0.193″` (`F062`) to `0.239″` (`F213`) with zero medium-star core `NaN` holes, reaching **`25.3–26.6 AB` 5σ depth** (`4.4×` more clean stars revealed at `2.13 µm` than `0.62 µm`, and `~4.5 mag` deeper than VLT/HAWK-I).
   - Benchmarked against `7,135` Preibisch et al. (2014) VLT/HAWK-I stars and `916` Gaia DR3 stars (`19.0–21.5 AB`, binned on Roman magnitude to avoid Eddington bias), `photom_0098` gives smaller zero-point offsets than Orion's `photom_0097` in the infrared (`+0.33 mag` in `F158` and `F213` after the Orion reanalysis of December 15): `ΔZP = +0.26 ± 0.11` (`F062`), `+0.21 ± 0.24` (`F129`), `+0.13 ± 0.22` (`F158`), and `+0.13 ± 0.22 mag` (`F213`), with faint NIR colors flat to `<0.06 mag` (`d(F158 − F213) = -0.008 mag`). A subtle `+0.10–+0.15 mag` bump across `16.5–19.0 AB` traces the `RomanCAL` IVM/PSF core-weight transition.
   - **Critical H II-Region PDR Pipeline Pitfall (`Background2D` Dark-Pillar `F184` Over-Subtraction):** Inside opaque `A_V = 18–28 mag` silhouette dust pillars adjacent to bright `Paα` (`1.875 µm`) PDR rims, `RomanCAL 1.2.0`'s coarse `Background2D` over-subtracts bright nebular `F184` emission onto dark pillar interiors, artificially depressing faint L4 `F184` fluxes by `0.3–0.8 mag` and turning **`92.5%` (`185 / 200`)** of naive L4 dark-pillar Tier-2 detections into false positives (`L4 med ex_H18K = +0.482` → **`-0.003 mag`** under tight local-annulus L3 photometry!). Local-annulus L3 re-measurement (`r_ap = 3.5 px`, `r_bg = 8–12 px`) eliminates 100% of this artifact and tightens `Q_H18K` precision by nearly `2×` (`0.098 → 0.052 mag`).

2. **First Full 7-Band Roman Optical-to-NIR Dust Extinction Law (`0.62–2.13 µm`) & `15″` NICER Extinction Map:**
   - Measuring all 6 adjacent narrow/medium color-excess slopes across `36,856` clean stars yields internal NIR closure `(129-158) + (158-184) + (184-213) = 1.0099` (`ideal = 1.0000`) and a global Gordon et al. (2023; `G23`) fit of **`R_V = 3.05 ± 0.21`** (`68% CI: [2.88, 3.30]`) with a steep NIR power-law index **`α = 1.90`** (`A_λ ∝ λ^{-1.90}` across `1.06–2.13 µm`).
   - A completeness-matched (`>95%` `F062`-complete, `16.5 < F213 < 19.2`, `N = 3,223`) **zero-dilution spatial instrumental-variable test** across six NICER `A_V` bins (`3.0–13.0 mag`) confirms **`E(F062 − F087) / E(F129 − F213) = 1.802`** and **`E(F087 − F106) / E(F129 − F213) = 1.040`** across the Cosmic Cliffs wall (`A_V = 5.2–13.0`), matching standard Milky Way `R_V ≈ 3.1` dust (`G23: 1.73, 1.00`) and ruling out central-Carina (`Tr 14/16`) anomalous `R_V = 4.2–5.0` grain-growth dust (`1.33, 1.19`) by `>6σ`.
   - Our adaptive 4-color NIR NICER map (`36,522` probes; median FWHM **`15.3″` = `0.17 pc`**) resolves the razor-sharp Cosmic Cliffs dust cliff jumping from `A_V ≈ 3.9–4.5 mag` inside Gum 31 to **`A_V = 20–28.6 mag`** in the compressed North Rim and Southern Ridges, enclosing **`M_gas ≈ 3,511 M_sun`** total cloud gas (`1,849 M_sun` at `A_V ≥ 10 mag`).

3. **Artifact-Free Triggered Star Formation & Sequential Age Stratification Across the Cosmic Cliffs Ionization Front:**
   - Re-measuring all `14,781` broad pre-candidates directly on L3 coadds yields **`239` high-purity L3-verified YSO candidates** (`146` Class II disk + `93` Class I / deeply embedded protostars; `99.2%` not in SIMBAD, `70.3%` undetected by VLT/HAWK-I).
   - Measuring surface density at **matched depth (`F213 ≤ 22.0`)** as a function of signed perpendicular distance `d_front` from the `A_V = 6.5 mag` ionization front reveals a dramatic triggered star-formation peak directly behind the Hα PDR rim (`0.00` to `+0.90 pc`):
     - Total YSO surface density jumps from **`3.56 ± 0.59 pc⁻²`** (`f_YSO = 0.51%`) in the Gum 31 cavity to **`8.79 ± 1.39 pc⁻²`** (`f_YSO = 1.96%`) at `d_front = [0.00, +0.45] pc`, then crashes to **`1.37 ± 0.29 pc⁻²`** (`f_YSO = 0.24%`) in the undisturbed deep cloud (`d_front ≥ +0.90 pc`) **despite identical median extinction (`A_V = 8.6–9.4 mag`)**.
     - Embedded Class I protostars show a **`5.0–6.4×` overdensity** in the compressed rim (`4.31 ± 0.59 pc⁻²`, peaking at `6.37 ± 1.18 pc⁻²` right at `[0.00, +0.45] pc`) compared to both the cavity (`0.67 ± 0.25 pc⁻²`) and the deep molecular cloud (`0.87 ± 0.23 pc⁻²`).
   - Four independent stellar populations exhibit a **strictly monotonic evolutionary age gradient** marching from `HD 92206` into the Cosmic Cliffs wall:
     1. **Chandra X-ray young stars** (`N = 110`): median `d_front = -1.64 pc`
     2. **Gaia DR3 kinematic NGC 3324 members** (`N = 569`, `μ = (-6.85, +2.86) mas yr⁻¹`, `ϖ = 0.392 mas`): median `d_front = -0.70 pc`
     3. **Roman L3-verified Class II disk YSOs** (`N = 146`): median `d_front = -0.02 pc` (`p = 1.0 × 10⁻⁶` vs. Gaia)
     4. **Roman L3-verified Class I protostars** (`N = 93`): median `d_front = +0.45 pc` (`p = 2.3 × 10⁻¹⁵` vs. Gaia; `p = 2.9 × 10⁻³` vs. Class II).

4. **8-Band Close-Ups of Cosmic Cliffs Outflows/Cores, Triple-Telescope Validation & Visually Vetted Discovery Catalog (`29 / 30` Passed):**
   - Full 8-band L3 cutouts resolve shocked `F062` Hα bow shocks in **`HH 1002`** and **`HH 1003A`**, the massive embedded Class I protostar **`id = 1533`** (`F129 = 21.82 → F213 = 14.52`, `W1 − W2 = +1.50`) driving **`AGAL G286.118-00.114`**, the opaque `A_V = 28 mag` **`AGAL G286.153-00.146`** protocluster core, and the newly resolved `4″` (`~9,400 AU`) embedded Class I pair **`CAR-CI-12 + CAR-CI-08` (`id = 2873 + 6437`)**.
   - Cross-matching against **Kuhn et al. (2021) Spitzer `SPICY`** (`43` YSOs in core) and **Reiter et al. (2022; `arXiv:2210.01101`) JWST Cosmic Cliffs outflows** (`24` MHOs in core) delivers **triple-telescope confirmation** of the triggered age sequence: Chandra X-ray (`-1.64 pc`) & Spitzer `SPICY` Class II (`-1.49 pc`) → Gaia DR3 (`-0.70 pc`) → Spitzer `SPICY` Flat-Spectrum (`-0.19 pc`) & Roman Class II (`-0.02 pc`) → JWST `MHO` outflows (`+0.07 pc`) & Spitzer `SPICY` Class I (`+0.13 pc`) → Roman deeply embedded Class I (`+0.45 pc`).
   - Direct eyeball vetting of **30 novel Roman-only candidates** across Galleries A, B, and C confirms **`29 / 30` genuine discoveries** (`16` embedded Class I protostars including RDI globulette `CAR-CI-14` and Cosmic Cliffs rim binary `CAR-CI-03`, `4` JWST MHO outflow hosts/orphan-outflow candidates including collimated jet source `CAR-OUT-01`/`MHO 1650` and substellar outflow candidate `CAR-OUT-04`/`MHO 1654`, plus `9` optical-dropout substellar disk candidates), rejecting `CAR-VLM-03` for a diagonal diffraction spike. Zero (`0 / 29`) are in SIMBAD or SPICY, and `26 / 29` were undetected even by VLT/HAWK-I. See [`LITERATURE.md`](LITERATURE.md) and [`NEW_CARINA_DISCOVERIES_CATALOG.md`](NEW_CARINA_DISCOVERIES_CATALOG.md).

---

## 1. Phase 0 & 1: 8-Band Astrometry, Kinematics & `photom_0098` Commissioning Audit

| Filter | Pivot $\lambda$ (µm) | Clean Point Sources | Median 5σ Depth (AB) | Direct L3 PSF FWHM | L4 Catalog FWHM | Raw Gaia Sep (mas) | Post-Shift Residual (mas) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F062` | 0.620 | 10,809 | 26.60 | `0.193″` | `0.256″` | 12.0 | **7.9** |
| `F087` | 0.869 | 23,542 | 26.27 | `0.203″` | `0.265″` | 16.5 | **9.8** |
| `F106` | 1.060 | 33,194 | 26.26 | `0.211″` | `0.274″` | 18.4 | **12.0** |
| `F129` | 1.293 | 39,837 | 26.25 | `0.222″` | `0.288″` | 19.4 | **11.8** |
| `F146` | 1.464 | 40,784 | 26.32 | `0.227″` | `0.298″` | 21.6 | **12.1** |
| `F158` | 1.577 | 43,233 | 26.08 | `0.233″` | `0.307″` | 24.8 | **12.7** |
| `F184` | 1.842 | 42,214 | 25.32 | `0.245″` | `0.323″` | 28.3 | **14.3** |
| `F213` | 2.125 | 47,927 | 25.31 | `0.239″` | `0.325″` | 25.7 | **18.6** |

[![Figure 1: Carina RGB Mosaic, 8-Band Astrometry & Gaia Kinematic Cluster](outputs/figures/fig01_carina_footprint_and_astrometry_qa.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig01_carina_footprint_and_astrometry_qa.svg)

[![Figure 2: 8-Band Completeness, photom_0098 ZP Audit & PSF Sharpness](outputs/figures/fig02_carina_photometry_and_zp_audit.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig02_carina_photometry_and_zp_audit.svg)

---

## 2. Phase 2: First 7-Band Roman Dust Extinction Law & Adaptive `15″` NICER Map

| Adjacent Color Ratio | $N_{\rm stars}$ | Empirical Slope | G23 ($R_V=3.1$) | G23 ($R_V=4.0$) | G23 ($R_V=5.0$) |
|---|---:|---:|---:|---:|---:|
| $E(F062-F087)\,/\,E(F129-F213)$ | 7,468 | **1.790 ± 0.033** | 1.839 | 1.454 | 1.238 |
| $E(F087-F106)\,/\,E(F129-F213)$ | 18,597 | **1.040 ± 0.006** | 1.011 | 0.859 | 0.776 |
| $E(F106-F129)\,/\,E(F129-F213)$ | 27,072 | **0.735 ± 0.005** | 0.675 | 0.653 | 0.642 |
| $E(F129-F158)\,/\,E(F129-F213)$ | 31,346 | **0.554 ± 0.005** | 0.491 | 0.487 | 0.485 |
| $E(F158-F184)\,/\,E(F129-F213)$ | 30,725 | **0.251 ± 0.005** | 0.292 | 0.292 | 0.292 |
| $E(F184-F213)\,/\,E(F129-F213)$ | 30,920 | **0.205 ± 0.005** | 0.216 | 0.221 | 0.224 |
| *Wide Cross-Check:* $E(F129-F146)\,/\,E(F129-F213)$ | 31,870 | **0.443 ± 0.005** | 0.401 | — | — |

- **Global 7-Band Fit:** $R_V = 3.05 \pm 0.21$ (68% CI `[2.88, 3.30]`); NIR power law $A_\lambda \propto \lambda^{-1.90}$ (`1.06–2.13 µm`), closely matching modern Galactic-plane measurements (Wang & Chen 2019; Decleir et al. 2022).
- **Methodological Warning for Optical-to-NIR Grain-Growth Tests:** Naive faint-star color-color regressions in dense molecular walls (`A_V ≥ 6.5`) artificially flatten `E(F062 − F087) / E(F129 − F213)` from `1.75` to `1.43` (mimicking $R_V \approx 4.0$ grain growth) purely via `F062` faint-end Malmquist dropout above `F129 − F213 > 1.0`, while naive cavity fits suffer regression dilution. Eliminating both biases via spatial NICER grouping on `>95%`-complete stars (`16.5 < F213 < 19.2`, `N = 3,223`) recovers a clean standard $R_V \approx 3.1$ slope (`1.802` across `A_V = 5.2–13.0 mag`).

[![Figure 3: First 7-Band Roman Extinction Law, Zero-Dilution Spatial Test & 15" NICER Map](outputs/figures/fig03_carina_8band_extinction_law_and_nicer.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig03_carina_8band_extinction_law_and_nicer.svg)

---

## 3. Phase 3: L3-Verified 8-Band YSO Census & Triggered Star Formation Across Cosmic Cliffs

| Physical Zone (`d_front` from $A_V = 6.5$ Rim) | Area ($\text{pc}^2$) | Med $A_V$ | Matched YSOs ($F213 \le 22$) | $\Sigma_{\rm YSO}$ ($\text{pc}^{-2}$) | $f_{\rm YSO}$ (%) | Class I $\Sigma_{\rm I}$ ($\text{pc}^{-2}$) | Gaia Members ($\text{pc}^{-2}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gum 31 Ionized Cavity** ($d < -0.45\text{ pc}$) | 10.39 | 5.0 | 37 | 3.56 ± 0.59 | 0.51% | 0.67 ± 0.25 | **31.75** |
| **Compressed Cosmic Cliffs Rim** ($-0.45 \le d < +0.90\text{ pc}$) | 12.54 | 7.8 | 85 | **6.78 ± 0.74** | **1.28%** | **4.31 ± 0.59** | 11.40 |
| *— Peak Compressed Shell* ($0.00 \le d < +0.45\text{ pc}$) | *4.55* | *9.4* | *40* | ***8.79 ± 1.39*** | ***1.96%*** | ***6.37 ± 1.18*** | *5.28* |
| **Deep Undisturbed Cloud** ($d \ge +0.90\text{ pc}$) | 16.05 | 8.6 | 22 | 1.37 ± 0.29 | 0.24% | 0.87 ± 0.23 | 5.98 |

[![Figure 4: Local-Annulus L3-Verified YSO Color-Color Planes & 8-Band SEDs](outputs/figures/fig04_carina_8band_yso_ccds.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig04_carina_8band_yso_ccds.svg)

[![Figure 5: Triggered Star Formation & Sequential Age Stratification Across the Cosmic Cliffs Rim](outputs/figures/fig05_carina_triggered_star_formation.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig05_carina_triggered_star_formation.svg)

---

## 4. Phase 4: Iconic Outflows, Sub-mm Cores & Visually Vetted Discovery Catalog

[![Figure 6: Roman 8-Band Close-Ups of Cosmic Cliffs Herbig-Haro Jets, ATLASGAL Cores & Protostars](outputs/figures/fig06_carina_outflows_and_cores_8band.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig06_carina_outflows_and_cores_8band.svg)

### Visually Vetted Novel Discovery Catalog (`19 / 20` Passed Eyeball Vetting)

All magnitudes below are direct local-annulus aperture-corrected L3 AB photometry (`r_ap = 3.5 px`, `r_bg = 8–12 px`); `>XX.X` denotes exact forced 3σ AB upper limits. Full machine-readable table: [`carina_ngc3324_top20_vetted_discoveries.csv`](outputs/tables/carina_ngc3324_top20_vetted_discoveries.csv).

#### Group A — Top 10 Novel Deeply Embedded Class I Protostars (`10 / 10 PASS`)

| ID | Grade | RA (deg) | Dec (deg) | `F062` (3σ) | `F129` | `F158` | `F184` | `F213` | `F158−F213` | `ex_JHK` | $d_{\rm front}$ (pc) | $A_V^{\rm loc}$ | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CAR-CI-01`** | **A+** | 159.22391 | -58.61424 | >26.3 | 25.14 | 22.71 | 21.05 | **19.76** | +2.94 | +1.22 | +0.01 | 9 | Knife-edge JWST Cosmic Cliffs rim; isolated crisp Class I; NEW |
| **`CAR-CI-02`** | **A+** | 159.24879 | -58.57552 | >26.9 | 23.93 | 20.20 | 18.36 | **17.00** | +3.20 | +0.41 | +0.12 | 22 | Bright Class I with resolved bipolar/reflection cavity in North Rim core |
| **`CAR-CI-03`** | **A+** | 159.22155 | -58.61270 | >27.2 | >26.8 | 24.44 | 22.33 | **20.65** | **+3.79** | — | +0.06 | 11 | `F129`-dropout Class 0/I + `0.8″` SW companion in dark Cliffs lane; NEW |
| **`CAR-CI-04`** | **A+** | 159.24294 | -58.55009 | >28.1 | 25.40 | 21.69 | 19.96 | **18.69** | +3.01 | +0.24 | +0.86 | 17 | Isolated crisp pinpoint Class I in North Rim wall; NEW |
| **`CAR-CI-05`** | **A+** | 159.24622 | -58.57158 | >27.6 | 25.23 | 22.68 | 21.34 | **20.21** | +2.47 | +0.65 | +0.26 | 23 | Isolated pinpoint Class I deep inside $A_V=23$ pillar core; NEW |
| **`CAR-CI-06`** | **A+** | 159.23712 | -58.59016 | >26.7 | 24.46 | 21.65 | 20.30 | **19.25** | +2.40 | +0.36 | +0.09 | 13 | Crisp Class I tucked `0.09 pc` behind glowing ionization front; NEW |
| **`CAR-CI-07`** | **A+** | 159.24594 | -58.58088 | >27.2 | 26.30 | 23.52 | 22.09 | **20.93** | +2.58 | +0.56 | +0.10 | 12 | Isolated compact Class I `0.10 pc` behind rim; NEW |
| **`CAR-CI-08`** | **A** | 159.26135 | -58.55241 | >26.9 | 26.05 | 22.15 | 20.56 | **19.37** | +2.79 | -0.15 | +0.49 | 21 | `4″` N of `id=2873` (`fig06`); ultra-red $A_V\approx38$ core source or bg star |
| **`CAR-CI-09`** | **A** | 159.22687 | -58.53614 | >27.4 | >25.7 | 22.87 | 21.25 | **20.10** | +2.76 | -0.03 | +1.49 | 17 | Crisp `F129`-dropout behind $A_V=17$ wall; ultra-red $A_V\approx35$ source |
| **`CAR-CI-10`** | **A+** | 159.25411 | -58.57208 | >26.9 | 23.85 | 21.43 | 20.30 | **19.37** | +2.06 | +0.34 | +0.12 | 21 | Completely isolated Class I inside $A_V=21$ North Rim core; NEW |

[![Figure 7a: Visual Vetting Gallery A — Top 10 Novel Embedded Class I Protostars](outputs/figures/fig07a_carina_vetting_class1_protostars.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07a_carina_vetting_class1_protostars.svg)

#### Group B — Top Optical-Dropout Very Low-Mass / Substellar Disk YSO Candidates (`9 / 10 PASS`; `CAR-VLM-03` Rejected for Diffraction Spike)

> **Scientific Caveat on `F213 > 23.3 AB` Candidates:** At `2.35 kpc`, our four bright/rim-embedded flagship substellar disk candidates (`CAR-VLM-01, 02, 07, 09`; `F213 = 22.09–23.52`, `M_F213 ≈ 8.9–10.6`, `~20–75 M_Jup`) sit directly on or inside the compressed Cosmic Cliffs rim, making them prime young brown dwarf disk members. For the fainter `F213 = 23.5–23.8` candidates located farther behind the wall or inside the low-$A_V$ cavity (`CAR-VLM-04, 05, 06, 08, 10`), compact high-redshift dusty starburst galaxies or obscured AGN can mimic red `F158 − F213` excesses; JWST/NIRSpec or Roman G150 Grism spectroscopy is required for definitive substellar confirmation.

| ID | Grade | RA (deg) | Dec (deg) | `F062` (3σ) | `F129` | `F158` | `F184` | `F213` | `ex_JHK` | $M_{F213}$ | $d_{\rm front}$ (pc) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CAR-VLM-01`** | **A+** | 159.27838 | -58.56803 | >27.1 | 24.04 | 23.10 | 22.58 | **22.09** | +0.51 | 9.69 | -0.15 | Flagship `~25–75 M_Jup` BD disk right at ionization front |
| **`CAR-VLM-02`** | **A+** | 159.14587 | -58.63151 | >26.5 | 25.24 | 23.94 | 23.18 | **22.59** | +0.55 | 8.88 | +1.14 | Flagship embedded `~35–75 M_Jup` BD disk in $A_V=10$ wall |
| `CAR-VLM-03` | **R** | 159.16553 | -58.53972 | >27.9 | 25.52 | 24.89 | 24.47 | 24.04 | +0.61 | 11.20 | +2.42 | **REJECTED:** bright star diagonal diffraction spike crosses aperture |
| **`CAR-VLM-04`** | **A** | 159.16265 | -58.54999 | >28.0 | 24.66 | 24.13 | 23.90 | **23.47** | +0.49 | 10.86 | +2.20 | Isolated compact PSF; `<25 M_Jup` BD disk or faint dusty galaxy |
| **`CAR-VLM-05`** | **A** | 159.21903 | -58.54972 | >28.1 | 25.10 | 24.52 | 24.12 | **23.82** | +0.50 | 10.93 | +1.31 | Isolated compact PSF in $A_V=10$ wall; BD disk or red galaxy |
| **`CAR-VLM-06`** | **A** | 159.25302 | -58.52566 | >28.1 | 24.94 | 24.33 | 24.07 | **23.76** | +0.35 | 11.04 | +1.17 | Isolated compact PSF in $A_V=8$ wall; BD disk or red galaxy |
| **`CAR-VLM-07`** | **A+** | 159.27789 | -58.52514 | >27.7 | 24.93 | 24.12 | 23.59 | **23.24** | +0.48 | 10.05 | +0.78 | Crisp `~25–50 M_Jup` BD disk inside compressed $A_V=12$ North Rim |
| **`CAR-VLM-08`** | **A** | 159.32865 | -58.60782 | >27.1 | 24.71 | 24.37 | 23.98 | **23.84** | +0.53 | 11.60 | -1.99 | Crisp PSF in low-$A_V$ cavity; `<25 M_Jup` BD or compact dusty galaxy |
| **`CAR-VLM-09`** | **A+** | 159.27220 | -58.52746 | >27.8 | 24.87 | 24.20 | 23.96 | **23.52** | +0.40 | 10.56 | +0.80 | Crisp `~20–40 M_Jup` BD disk inside compressed $A_V=10$ North Rim |
| **`CAR-VLM-10`** | **A** | 159.20482 | -58.53356 | >27.4 | 25.04 | 24.44 | 24.12 | **23.76** | +0.47 | 10.85 | +1.92 | Isolated compact PSF behind wall; BD disk or faint red galaxy |

[![Figure 7b: Visual Vetting Gallery B — Top 10 Optical-Dropout VLM / Substellar Disk YSOs](outputs/figures/fig07b_carina_vetting_vlm_substellar_ysos.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07b_carina_vetting_vlm_substellar_ysos.svg)

[![Figure 7c: Visual Vetting Gallery C — 6 Additional High-Excess Class I Protostars & 4 JWST MHO Outflow Candidates](outputs/figures/fig07c_carina_vetting_extra_protostars_and_outflows.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig07c_carina_vetting_extra_protostars_and_outflows.svg)

> See the complete **29-source visually vetted Master Discovery Catalog** (`16` Embedded Class I Protostars + `4` JWST MHO Outflow Hosts + `9` VLM/Substellar Disk YSOs) in [`NEW_CARINA_DISCOVERIES_CATALOG.md`](NEW_CARINA_DISCOVERIES_CATALOG.md) (`carina_ngc3324_master_vetted_catalog.csv`) and the full Dec 2026 arXiv + Spitzer/JWST cross-match audit in [`LITERATURE.md`](LITERATURE.md).

---

## 5. Reproducibility & Pipeline Artifacts

Run all six scripts sequentially from the repository root using the `roman` Conda environment (set `ROMAN_CARINA_ARCHIVE` to your local `PID 1059` data directory; defaults to `./data/`):

1. `00_fetch_gaia_and_calib.py` — External literature caching (`Gaia DR3`, `2MASS`, `Preibisch+2014 VLT/HAWK-I`, `AllWISE`, `SIMBAD`) & 8-band commissioning QA.
2. `01_build_8band_master_catalog.py` — Gaia-locked 8-band `F213`-anchored master catalog (`92,620` sources), `photom_0098` ZP audit, `fig01`, `fig02`.
3. `02_dust_extinction_law_and_nicer.py` — 7-band dust extinction law ($R_V = 3.05 \pm 0.21$, $\alpha = 1.90$), zero-dilution spatial test, adaptive `15″` NICER map (`carina_ngc3324_nicer_av_map.npz`), `fig03`.
4. `03_yso_census_and_triggered_sf.py` — Local-annulus L3 photometry verification of `14,781` pre-candidates, `Background2D` dark-pillar bug audit, `239` verified YSOs, triggered SF & evolutionary stratification across `d_front`, `fig04`, `fig05`.
5. `04_embedded_protostars_and_cutouts.py` — Iconic Cosmic Cliffs outflows/cores (`fig06`), full 8-band forced L3 photometry & substellar mass estimates, visual vetting galleries (`fig07a`, `fig07b`), and Top 20 vetting tables.
6. `05_expand_vetting_and_master_catalog.py` — Spitzer `SPICY` (Kuhn+21) & JWST Cosmic Cliffs (Reiter+22) cross-match, triple-telescope front validation, Gallery C (`fig07c`), and 30-source master vetted catalog.
7. `carina_ngc3324_walkthrough.ipynb` — Interactive executed Jupyter walkthrough verifying all tables and displaying all figures.
