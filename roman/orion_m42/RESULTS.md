# Orion Nebula (`M42` / `PID 1083`) — Stellar Astrophysics Study Summary

> **Headline Focus:** **Trapezium Radiative Feedback** & **Deep Brown Dwarf / Planetary-Mass Candidate Hunt**
> **Data:** Roman Space Telescope WFI First Images (`PID 1083`, PI: C. Hedges, 8 Oct 2026, `RomanCAL 1.2.0`) — 3×2 core grid (`13.39′ × 9.00′`, `~1.56 × 1.05 pc` at $d = 400\text{ pc}$) across `F062, F106, F146, F158, F213` + **Gaia DR3** (epoch `2026.77`).
> **Interactive Walkthrough:** [orion_m42_walkthrough.ipynb](orion_m42_walkthrough.ipynb) (`Python (roman)` kernel)

---

## 1. Commissioning Flight-Data QA & Pipeline Calibration (Phases 1, 1b, 1c)

Four real `RomanCAL 1.2.0` commissioning properties were identified and corrected before science extraction:

1. **Piecewise Inter-Band WCS Offsets (`0.05″–0.35″`):** `F062` is locked to Gaia DR3 to `< 12 mas`, whereas `F106/F146/F158/F213` carry coherent per-SCA shifts (up to `5.3 px` in southern `F146`). Chained local K-NN warping (`01_astrometry_and_catalog.py`) + sub-pixel peak snapping (`01c_recenter_and_rephot.py`) reduced residuals to `16–57 mas` (`< 1 px`), locked **376 Gaia DR3 matches** at **`31.4 mas` median separation** (`175` kinematically confirmed ONC members), and recovered **>10× more multi-band stars** than naive L4 cross-matching (`6,227` total unique detections → `3,261` ultra-clean spike-vetoed stars).
2. **Exact Flux & Aperture Calibration:** Verified L3 units `MJy/sr` (`1 MJy/sr·px = 71.080 nJy` matching L4 apertures to `< 0.005 mag`). Global empirical encircled energy `EE(r = 0.165″)` across all 6 tiles follows diffraction smoothly: **`F062: 0.789`, `F106: 0.753`, `F146: 0.696`, `F158: 0.652`, `F213: 0.525`**.
3. **Azimuthal Diffraction-Spike Veto (`01b_spike_and_artifact_veto.py`):** A 6-pair opposite-wedge azimuthal metric achieved a **`150×` separation** between real Gaia ONC stars (`median = 0.003`, 95th percentile `0.008`) and Trapezium O-star spider spikes (`median = 0.452` inside `r < 0.06 pc`), surgically removing `2,930` spike/filament false positives.
4. **Photometric Depth & `outlier_detection` Core Holes:** 3σ point-source depth rises from **`20.6–21.1 AB`** inside the blazing Trapezium core (`52 MJy/sr`) to **`24.7–25.7 AB`** in the quiet western outskirts (`083m06x41y56`). Stars with `RomanCAL` cosmic-ray-clipped central pixels (`173` in `F158`, `201` in `F213`) were flagged and excluded from color analyses.

- Figures: [fig01_footprint_and_astrometry_qa.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig01_footprint_and_astrometry_qa.svg), [fig02_photometric_depth_and_qa.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig02_photometric_depth_and_qa.svg)
- Summary table: [phase1_qa_summary.json](outputs/tables/phase1_qa_summary.json)

---

## 2. Trapezium Radiative Feedback, YSO Disks & Proplyds (Phase 2)

- **Overall NIR Disk-Excess Fraction:** Among `618` clean spike- and core-hole-vetoed 3-band NIR stars (`F106, F158, F213`), **`124` (`20.1%`)** show K-band (`F213`) circumstellar-disk excess rightward of the $R_V = 5.5$ reddening band.
- **Radial Disk-Fraction Suppression Near $\theta^1$ Ori C (Common-Depth Control):** Restricting strictly to a uniform brightness threshold reachable even in the Trapezium glare (`F213 <= 19.2 AB`, `N = 272`):
  - **Inner Trapezium ($r < 0.20\text{ pc}$):** **`9.1%`** (`4 / 44` stars; bright control `F213 <= 18.0`: **`10.3%`**, `4 / 39`)
  - **Outer ONC ($r \ge 0.35\text{ pc}$, shielded beyond Orion Bar / Dark Bay):** **`33.6%`** (`46 / 137` stars; bright control `F213 <= 18.0`: **`32.1%`**, `26 / 81`)
  - **Statistical Significance:** Fisher exact test **`p = 0.0016`** (`3.2σ`); continuous Spearman correlation of projected radius `r_trap_pc` vs. `delta_ir_55`: **`ρ = +0.276, p = 3.9 × 10⁻⁶`** (`4.6σ`), consistent with external FUV/EUV photoevaporation of inner disks by $\theta^1$ Ori C.
- **Orion Bar PDR Ionization Cliff:** Along PA `120°–165°` SE of $\theta^1$ Ori C, nebular `F062` (`Hα`), `F106`, and `F213` peak sharply at `r = 0.20–0.24 pc` before plunging an order of magnitude into the shielded molecular wall.
- **Vetted Proplyds:** **`14`** compact ionized/disk candidates within `0.38 pc`, including visually confirmed cometary teardrops (**`#1399`** at `0.05 pc` and **`#230`** at `0.23 pc`) whose ionization tails point directly away from $\theta^1$ Ori C!

- Figures: [fig03_cmds_and_nir_ccd.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig03_cmds_and_nir_ccd.svg), [fig04_trapezium_feedback.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig04_trapezium_feedback.svg), [fig05_proplyd_cutout_gallery.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig05_proplyd_cutout_gallery.svg)
- Tables: [phase2_yso_feedback_summary.json](outputs/tables/phase2_yso_feedback_summary.json), [phase2_yso_ir_excess_candidates.csv](outputs/tables/phase2_yso_ir_excess_candidates.csv), [phase2_proplyd_candidates_top50.csv](outputs/tables/phase2_proplyd_candidates_top50.csv)

---

## 3. High-Resolution Dust Extinction ($A_V$) & Grain-Growth ($R_V$) Test (Phase 3)

- **Independent Roman Detection of Orion Dust Grain Growth ($R_V \approx 5.4$):** Across `95` clean disk-free stars outside the Hα-contaminated inner cavity ($r \ge 0.30\text{ pc}$), the optical-to-NIR reddening slope `E(F062 − F106) / E(F106 − F213)` is **`1.181 ± 0.094`**, implying **$R_V = 5.39$** under Gordon et al. (2023) — within `0.13σ` of Orion's classic $R_V = 5.5$ (`1.169`) and **`6.0σ` flatter than diffuse Milky Way ISM dust ($R_V = 3.1$, `1.749`)**!
- **Adaptive NICER 2D Extinction Map:** Constructed from `1,529` disk-free stellar tracers (`median FWHM ≈ 49″`, sharper in the dense core), cleanly anti-correlated with `F062` ionized gas:
  - Trapezium blister cavity (`083m06x40y57`): `median A_V = 5.9 mag` (dropping to `~2 mag` in front of the Orion Bar, jumping sharply to `7–9.5 mag` behind `r = 0.24 pc`, and up to `43 mag` toward embedded OMC-1 / BN-KL stars).
  - Dark Bay / Main Chasm (`083m06x39y57`): **`median A_V = 12.6 mag`**, **`P90 = 22.4 mag`**, **`map peak = 23.3 mag`**.
  - Western Outskirts (`083m06x41y56`): `median A_V = 4.7 mag` (`P90 = 11.4 mag`).

- Figure: [fig06_nicer_extinction_and_rv.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig06_nicer_extinction_and_rv.svg)
- Summary: [phase3_extinction_rv_summary.json](outputs/tables/phase3_extinction_rv_summary.json)

---

## 4. Deep Substellar, Brown Dwarf & Planetary-Mass Hunt (Phase 4)

- **Tier B Ultra-Deep `F062`-Dropout Point-Source Candidates:** **`142`** strictly point-like, spike- and hole-vetoed NIR sources (`SNR >= 10` in both `F158` and `F213`, `< 3σ` undetected in `F062`) spanning `F213 = 20.2–23.94 AB` (**$M_{\rm F213} \approx 12.2\text{–}15.9$**, reaching **`~2–13 M_Jup`** planetary-mass regimes at 400 pc!). Visual inspection of 5-band `3.0″ × 3.0″` cutouts confirms crisp, round, isolated NIR point sources (`#2080`, `#3407`, `#1769`, `#1453`, `#946`, `#3427`) completely absent at `0.62 µm`.
- **Wide-Pair (`100–1000 AU`) Test:** Directly imaged a crisp **`0.92″` (`369 AU`) wide pair** (`#262` at `F213 = 18.97` + faint optical-dropout companion `#1183` at `F213 = 22.29`, `~5 M_Jup` regime; visible in `fig08` Row 5). However, 300 local-jitter Monte Carlo trials predict **`1.01 ± 1.02` pairs** by chance alignment ($p = 0.62$), so we do not claim a statistical JuMBO excess over chance projection in this footprint.
- **Radial Glare Selection & `F146` $Q_{\rm H_2O}$ Commissioning Caveat:** Faint substellar candidates lie preferentially outside the blazing Trapezium glare (`median r = 0.66 pc` vs. `0.43 pc` for bright stars, KS $p = 4.2 \times 10^{-6}$), driven by the 4-mag radial sensitivity gradient shown in `fig02`. Furthermore, visual vetting of Tier A (`Q_H2O`) cutouts reveals that commissioning `F146` L3 dither-smearing along the southern overlap strip (`~0.31 mag` scatter) exceeds the subtle `~0.04–0.15 mag` steam absorption dip across the ultra-wide `F146` (`0.93–2.00 µm`) passband; definitive 1.4 µm $\text{H}_2\text{O}$ confirmation is best performed via single-exposure L2 `F146` PSF fitting or Roman `G150` grism spectroscopy on our 142 vetted Tier B targets.

- Figures: [fig07_substellar_hunt_and_pairs.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig07_substellar_hunt_and_pairs.svg), [fig08_substellar_cutout_gallery.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig08_substellar_cutout_gallery.svg)
- Tables: [phase4_substellar_summary.json](outputs/tables/phase4_substellar_summary.json), [phase4_tier_a_h2o_brown_dwarfs.csv](outputs/tables/phase4_tier_a_h2o_brown_dwarfs.csv), [phase4_tier_b_dropout_pmos.csv](outputs/tables/phase4_tier_b_dropout_pmos.csv)

---

## 5. Multi-Catalog Literature & JWST Cross-Match Validation (Phase 5)

We cross-matched our **142 Tier B `F062`-dropout substellar candidates**, **14 proplyd candidates**, **wide pair `#262 + #1183`**, and **entire `3,261`-star clean catalog** against **10 authoritative VizieR Orion catalogs** (Harvard CfA mirror) plus **4,022 SIMBAD objects**: Luhman (2024) JWST/NIRCam (`J/AJ/168/230`), Luhman et al. (2024) JWST/NIRSpec (`J/ApJ/975/162`), Drass et al. (2016) VLT/HAWKI (`J/MNRAS/461/1734`), VISION VISTA (`J/A+A/587/A153`), COUP Chandra X-ray (`J/ApJS/160/319`), Ricci et al. (2008) HST Proplyds (`J/AJ/136/2136`), Robberto et al. (2013) HST Treasury (`J/ApJS/207/10`), Megeath et al. (2012) Spitzer (`J/AJ/144/192`), MLLA (`J/ApJ/573/366`), and HC2000 (`J/ApJ/540/236`).

### 5.1 Full-Catalog JWST Recovery & Astrometric Verification
- **Luhman (2024) Known Substellar ONC Members (`table_1`):** **`74 / 79` (`93.7%`)** recovered at **`33.8 mas`** median separation.
- **Luhman (2024) JWST/NIRCam Substellar Candidates (`table_2`):** **`170 / 242` (`70.2%`)** recovered at **`26.9 mas`** median separation.
- **Pearson & McCaughrean / Luhman (2024) JuMBO Components (`table_3`):** **`57 / 64` (`89.1%`)** recovered at **`29.2 mas`** median separation.
- **Luhman et al. (2024) JWST/NIRSpec Confirmed Brown Dwarfs:** **`15 / 22` (`68.2%`)** recovered at **`29.4 mas`** median separation.

### 5.2 Breakdown of Our 142 Roman Tier B `F062`-Dropout Substellar Candidates
Only **`44 / 142` (`31%`)** lie inside the JWST/NIRCam survey bounding box (`98 / 142 = 69%` lie outside JWST's mosaic across Roman's wider `13.4′ × 9.0′` footprint):

| Literature Classification | Count | Fraction | Median `F213` (AB) | Notes |
|---|---:|---:|---:|---|
| **Confirmed JWST Substellar** | **8** | `5.6%` | `20.83` | Includes `[OW94] 188-658` (`>M9`), JWST/NIRSpec `[LAB2024] 113` (`M8`, `22 mas`), and 6 Luhman (2024) JWST/NIRCam candidates (`16–103 mas`) |
| **Confirmed ONC / YSO** | **1** | `0.7%` | `20.86` | `MLLA 39` (HST/ACS + MLLA) |
| **Known Deep NIR Point Source** | **26** | `18.3%` | `21.34` | Confirmed point sources in Drass+2016 VLT/HAWKI (`17`), VISION (`13`, `ClassSex = 0.74–1.0`), HST/NICMOS (`7`), or HST/ACS (`7`) |
| **Known Galaxy / AGN** | **0** | `0.0%` | — | Zero matches to SIMBAD galaxies/AGN or hard COUP X-ray AGN |
| **Brand-New Roman-Only Candidates** | **107** | `75.4%` | `22.34` | **Zero prior catalog counterparts** (`72` outside JWST box, `35` inside); pushes down to `F213 = 23.94 AB` (`~2–5 M_Jup` regime), where ground-based VLT/HAWKI & VISTA run out of depth |

- **Newly Resolved Wide Companion Candidate (`#1183`):** The brighter primary `#262` (`F213 = 18.97`) of our imaged `0.92″` (`369 AU`) pair is known star `[H97b] 20443` (Drass+2016 `Ks = 16.83`, VISION `ClassCog = 1`, HST/ACS `7517`), whereas `#1183` (`F213 = 22.29`, `0.92″` due North) has **no resolved counterpart** in HST/ACS, VLT/HAWKI, or VISION — making `#1183` a brand-new Roman-resolved planetary-mass wide companion candidate!
- **Note on Background-Galaxy Prior:** While `0` candidates matched known galaxies and all `107` new candidates are strictly PSF-like (`c35_F158, c35_F213 ∈ [0.60, 0.96]`), at `F213 = 22–24 AB` compact high-redshift galaxies can mimic point sources; narrow-band `1.4 µm H₂O` or Roman `G150` / JWST spectroscopy + multi-epoch proper motion is required for definitive cluster-member confirmation.

### 5.3 Proplyd Cross-Match Validation
Our Phase 2 automated proplyd gallery directly recovered iconic Hubble/O'Dell & Wen Orion proplyds:
- **`#1399`** (`r = 0.05 pc`, Row 1 cometary teardrop in `fig05`) = **`[OW94] 180-331`** (`Ricci+ 2008` `180-331`, Type `i` ionized proplyd!)
- **`#230`** (`r = 0.23 pc`, Row 7 sweeping bow-shock teardrop in `fig05`) = **`[OW94] 112-152`**
- **`#778`** = **`Ricci 177-541`** (`MLLA 43`), **`#480`** = **`Ricci 255-512`** (`MLLA 87`), **`#448`** = **`Ricci 046-245`**, **`#603`** = **`[L2024] ONC J083.77943-05.38514`** (JWST low-mass YSO/proplyd), **`#752`** = **`COUP 562`**, **`#433`** = **`[FRM2016] 239`** (VLA radio proplyd/star), and **`#376`** (`r = 0.31 pc`, `F213 = 18.0`) has **no prior SIMBAD or Ricci+08 match** (new compact ionized disk candidate).

- Figures: [fig09_literature_crossmatch_validation.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig09_literature_crossmatch_validation.svg), [fig10_new_roman_pmo_and_jwst_cutouts.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig10_new_roman_pmo_and_jwst_cutouts.svg)
- Tables: [phase5_crossmatch_summary.json](outputs/tables/phase5_crossmatch_summary.json), [phase5_substellar_142_crossmatch.csv](outputs/tables/phase5_substellar_142_crossmatch.csv), [phase5_new_roman_only_pmo_candidates.csv](outputs/tables/phase5_new_roman_only_pmo_candidates.csv), [phase5_proplyds_crossmatch.csv](outputs/tables/phase5_proplyds_crossmatch.csv)

---

## 6. Dec 2026 Literature Audit, Commissioning Zero-Point Check & First In-Flight Honaker+2026 Spectral Typing (Phase 6)

A live December 13, 2026 arXiv/NASA literature audit (tracked in [LITERATURE.md](LITERATURE.md)) confirmed that **zero preprints have yet announced Roman `PID 1083` Orion substellar catalogs or proplyds** (6 days post-release), while **Honaker, Gizis & Rothermich et al. (Dec 4, 2026; `arXiv:2612.08216`, Table `tab:polyfits`)** published synthetic Roman WFI AB color–spectral type polynomials (`F106, F129, F158, F213`) for young (`M7–L6`), field (`M0–T9`), and subdwarf brown dwarfs explicitly awaiting in-flight calibration. We implemented their exact polynomials in [astro_models.py](astro_models.py) and ran [06_honaker26_spectral_typing.py](06_honaker26_spectral_typing.py).

### 6.1 Commissioning `PID 1083` (`RomanCAL 1.2.0`) Zero-Point Audit
Cross-checking both our aperture photometry and official STScI L4 `psf_flux` (plus direct `r = 12–16 px` total L3 pixel sums) against log-$\lambda$-interpolated AB reference catalogs reveals a systematic commissioning flux offset in `PID 1083` (`roman_wfi_photom_0097.asdf`), compounded on stars brighter than `F213 ≈ 18.5` by `RomanCAL 1.2.0` `outlier_detection` weight depression (`w_core/w_ann → 0.0–0.4`) across misaligned dithers:
- **VLT/HAWK-I (Drass+2016, `N = 200`):** `ΔZP(F106) = +0.580`, `ΔZP(F158) = +0.674`, `ΔZP(F213) = +0.447 mag` (faint unclipped `18.5–20.5 mag`, `N = 81`: `+0.543`, `+0.644`, `+0.428 mag`).
- **VISION VISTA (Meingast+2016, `N = 132`):** `ΔZP(F106) = +0.616`, `ΔZP(F158) = +0.795`, `ΔZP(F213) = +0.459 mag`.
- **JWST/NIRCam (Luhman 2024 T2, `N = 131`, `<100 mas`):** `F158 − F162M_AB = +0.683 ± 0.234 mag` (`+0.626 ± 0.094 mag` on clean unclipped `19.5–21.0 mag` stars).
- **Differential Color Impact:** Because the overall `+0.45–0.67 mag` shift affects all three NIR bands together, differential colors largely cancel: **`Δ(F106 − F158) = −0.137 mag`**, **`Δ(F158 − F213) = +0.108 mag`** (`+0.061 mag` at faint unclipped mags) vs. VLT/HAWK-I.

### 6.2 First In-Flight Benchmark of Honaker et al. (2026) Roman Substellar Relations
Benchmarking `22` clean, disk-free spectroscopically typed ONC brown dwarfs (`12` `JWST/NIRSpec` exact `A_K` + `10` `Luhman24 T1 < 70 mas` with `F115W − F162M` calibrated to `NIRSpec A_K` at `0.090 mag` RMS):
- **Gold-Standard `JWST/NIRSpec` (`N = 12`, `M6.5–L2`, `14–36 mas`):** In-flight `F158 − F213` tracks Honaker+2026's young polynomial with **`+0.189 ± 0.104 mag`** native offset → **`+0.081 ± 0.104 mag`** after anchoring to VLT/HAWK-I (`+0.108 mag`) — matching Honaker+2026's published synthetic scatter (**`0.112 mag`**) to `0.008 mag`! (`F106 − F158`: `+0.077 ± 0.348 mag` native; `F106 − F213`: `+0.316 ± 0.274 mag` native vs. `0.262 mag` synthetic RMS.)
- **Combined Clean ONC Benchmark (`N = 22`):** `F158 − F213` = `+0.140 ± 0.203 mag` native → **`+0.032 ± 0.203 mag`** HAWK-I ZP-anchored (zero systematic bias within `<0.2σ`).

### 6.3 Honaker+2026 Spectral Typing of All 142 Tier B Candidates (`107` Brand-New Roman-Only)
Jointly fitting `(SptN, A_V)` against Honaker+2026 Young (`M6.5–L6.5`) and Field T-dwarf (`L9–T8`) tracks with the independent Phase 3 2D NICER cloud extinction prior (`median A_V,cloud = 6.88 mag`, `median fitted A_V = 3.1 mag`) cleanly partitions all `142` candidates (`111` 3-band detected + `31` `F106`-dropouts):

| Honaker+2026 Class | All 142 | **New Roman-Only (107)** | New Outside JWST (72) | New Inside JWST (35) | Physical Interpretation |
|---|---:|---:|---:|---:|---|
| **`Young_L0_L6_PMO`** | 39 | **30** | 18 | 12 | Highest-priority 3-band young `L0–L6` planetary-mass candidates ($\sim 3\text{--}12\,M_{\rm Jup}$) |
| **`Young_M7_M9_BD`** | 33 | **20** | 13 | 7 | 3-band young late-M brown dwarfs (includes `#1183`) |
| **`F106_Dropout_Red_PMO`** | 31 | **30** | 18 | 12 | Ultra-red `F158 + F213` (`F106` dropout) deeply embedded / cool `L/T` PMO candidates |
| **`T_PMO_or_CompactGal`** | 25 | **19** | 15 | 4 | Blue `F158 − F213`, red `F106 − F158` wedge (`Q_YHK > 0.90`) — methane `T0–T5` PMOs or compact Balmer-break galaxies |
| **`Embedded_YSO_or_RedBG`** | 14 | **8** | 8 | 0 | Extreme `K`-band excess (`F158 − F213 > 0.85`) — embedded YSO disks or dusty background galaxies |

- **Refined Analysis of Wide Companion `#1183` (`0.92″ = 369 AU` N of `#262 = [H97b] 20443`):** Comparing `#1183` (`F213 = 22.29`, `F106 − F158 = 0.891`, `F158 − F213 = 0.314`) directly against its host `#262` (`F213 = 18.97`, `0.754`, `0.334`, `A_V,NICER = 2.94`) reveals nearly identical NIR colors despite being `3.32 mag` fainter (`M_F213,0 = 13.65` native / `13.20` ZP-anchored). This yields **`L1.3`** if unreddened ($A_V \approx 0$) vs. **`M7.3`** at host extinction ($A_V \approx 2.94$), cleanly framing three testable hypotheses: (a) `~5–8 M_Jup` `L1–L2` wide companion if low-$A_V$, (b) edge-on disk / scattered-light `M7–M8` brown dwarf at host extinction, or (c) chance-aligned background M dwarf requiring second-epoch proper motion or spectroscopy.

- Literature review: [LITERATURE.md](LITERATURE.md)
- Figure: [fig11_honaker26_spectral_typing.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig11_honaker26_spectral_typing.svg)
- Tables: [phase6_honaker26_summary.json](outputs/tables/phase6_honaker26_summary.json), [phase6_honaker26_inflight_validation.csv](outputs/tables/phase6_honaker26_inflight_validation.csv), [phase6_substellar_142_honaker26_typed.csv](outputs/tables/phase6_substellar_142_honaker26_typed.csv), [phase6_top_young_L_pmo_candidates.csv](outputs/tables/phase6_top_young_L_pmo_candidates.csv)

---

## 7. Full Visual & Quantitative Cutout Vetting of All 30 Brand-New `Young_L0_L6_PMO` Candidates (Phase 7)

All **30** brand-new Roman-only `Young_L0_L6_PMO` candidates (`F213 = 20.93–23.88 AB`; `18` outside JWST, `12` inside JWST) were systematically audited using `3.3″ × 3.3″` stamps across all 5 bands (`F062, F106, F146, F158, F213`), NIR RGB (`213/158/106`), and `11.0″ × 11.0″` wide-context `F213` frames ([07_vet_young_pmo_cutouts.py](07_vet_young_pmo_cutouts.py)):

- **`27 / 30` (`90%`) — `Tier1_Gold` Visually Verified Point Sources:** Crisp, round diffraction-limited PSFs (`median FWHM_F213 = 0.24″`, `median ellip = 0.03`), cleanly absent in `F062` (`peak_snr_F062 < 3.0`), aligned across `F158` and `F213` to `4–74 mas`, and free of diffraction spikes or mosaic artifacts (`16` outside JWST, `11` inside JWST). Standout targets include **`#1157`** (`L1.5`, `F213 = 21.73`, `χ² = 6×10⁻⁵`), **`#1576`** (`L6.5`, `21.83`, `FWHM = 0.21″`), **`#2069`** (`L4.4`, `21.70`, `FWHM = 0.22″`, visibly stellar right next to a resolved SW spiral galaxy), **`#3419`** (`L6.2`, `22.54`, `~4–5 M_Jup`, `FWHM = 0.21″`), **`#1807`** (`L0.2`, `23.32`, `~3–4 M_Jup`, `F106 SNR = 13.4`, `e = 0.02`, `dpos = 5 mas`), and **`#3431`** (`L5.3`, `23.88`, `~2–3 M_Jup`, crisp point source centered in a dark dust pocket).
- **`1 / 30` — `Tier1b_Silver` (`#3486`):** Real deep `23.48 AB` point source in an isolated dark pocket with mild noise elongation (`e = 0.20`).
- **`2 / 30` (`6.7%`) — `Tier2_Caution` (Caught & Demoted by Visual Inspection):**
  - **`#1033`** (`F213 = 21.15`, `e = 0.21`): visibly elongated NE–SW in `F158/F213` — possible tight `~0.15″` binary BD or compact background galaxy.
  - **`#2961`** (`F213 = 23.18`): sits directly on the tip of a linear filament/jet/spike visible in `F146/F158/F213` and `Wide F213` despite passing automated metrics.
- **Note on Unresolved High-z Galaxies:** While zero candidates show resolved galaxy halos or spikes, ultra-compact `z ~ 1–3` galaxies can appear PSF-like at `0.22″` FWHM; spectroscopic confirmation (`G150` grism / JWST NIRSpec `1.4 µm H₂O` steam band) or second-epoch proper motion remains required for definitive ONC membership.

- Galleries: [fig12a_young_L_pmo_vet_01_10.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig12a_young_L_pmo_vet_01_10.svg), [fig12b_young_L_pmo_vet_11_20.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig12b_young_L_pmo_vet_11_20.svg), [fig12c_young_L_pmo_vet_21_30.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig12c_young_L_pmo_vet_21_30.svg)
- Tables: [phase7_young_L_pmo_30_vetted.csv](outputs/tables/phase7_young_L_pmo_30_vetted.csv), [phase7_vetting_summary.json](outputs/tables/phase7_vetting_summary.json)

---

## 8. Visual Vetting of All 30 `F106`-Dropout Red PMOs & Ranked 107-Candidate Master Discovery Catalog (Phase 8)

We extended our 7-column visual cutout audit (`F062, F106, F146, F158, F213`, `NIR RGB 213/158/146`, `11.0″` Wide `F213`) to all **30 brand-new Roman-only `F106_Dropout_Red_PMO` candidates** (`F213 = 21.59–23.76 AB`; `18` outside JWST, `12` inside JWST), computed uniform L3 PSF/morphology metrics across all **107** brand-new candidates, and assembled the unified ranked discovery catalog ([08_vet_f106drop_and_build_catalog.py](08_vet_f106drop_and_build_catalog.py)):

### 8.1 Visual Vetting of the 30 `F106`-Dropout Red PMOs (`fig13a`–`fig13c`)
- **`27 / 30` (`90%`) — `Tier1_Gold`:** Crisp, round, isolated `F146/F158/F213` point sources with clean `F062` & `F106` dropouts (`17` outside JWST, `10` inside JWST). Extreme-red highlights include **`#2921`** (`F158 − F213 = +1.76`, `SNR 36`, `FWHM = 0.23″`, `dpos = 10 mas`), **`#3107`** (`+1.54`, `23.47 AB`, `~3–4 M_Jup`), **`#3519`** (`+1.53`, `22.89 AB`), **`#4479`** (`+1.44`, `23.44 AB`), **`#2713`** (`+1.30`, Dark Bay), **`#3440`** (`+1.16`, `SNR 54`), and **`#3451`** (`+1.06`, centered in a black dust trench).
- **`1 / 30` — `Tier1b_Silver` (`#3084`):** Crisp `0.23″` PSF (`e = 0.02`) across `F146/F158/F213` with patchy `NaN` background pixels in the `F158` outer wing.
- **`2 / 30` (`6.7%`) — `Tier2_Caution` (Caught & Demoted by Visual Inspection):**
  - **`#3347`** (`F213 = 21.89`, `e = 0.21`): `1.8″` SE of a blazing bright star with wing/glare risk.
  - **`#3407`** (`F213 = 23.76`): `4.2″` N of a bright star whose diagonal diffraction spike crosses `F146` and grazes `F158/F213`.

### 8.2 Complete Ranked 107-Candidate Discovery Catalog
Combining Phases 5–8 produces a single, IAU-designated (`Roman-ONC JHHMMSS.ss±DDMMSS.s`), Gaia-anchored master catalog of all **107 brand-new Roman-only substellar candidates** (`72` outside JWST, `35` inside JWST; `61` visually vetted):
- **Ranks 1–28 (`Tier1A`):** `27` Gold + `1` Silver visually vetted 3-band young `L0–L6` PMOs (`~2–12 M_Jup`).
- **Ranks 29–56 (`Tier1B`):** `27` Gold + `1` Silver visually vetted ultra-red `F106`-dropout PMOs.
- **Ranks 57–76 (`Tier1C`):** `20` young `M7–M9` brown dwarfs, led by visually vetted `0.92″ = 369 AU` wide companion **`#1183`** (`Roman-ONC J053534.93-052716.1`).
- **Ranks 77–80 (`Tier2_Visual_Caution`):** `4` visually demoted objects (`#1033, #3347, #2961, #3407`).
- **Ranks 81–99 (`Tier3A_T_PMO_or_CompactGal`):** `19` blue `F158 − F213` / red `F106 − F158` wedge sources (`T0–T5` methane PMOs or compact Balmer-break galaxies).
- **Ranks 100–107 (`Tier3B_KExcess_YSO_or_RedBG`):** `8` extreme `K`-band excess embedded YSOs or dusty background galaxies.

- Full Master Catalog (Markdown): [NEW_SUBSTELLAR_CATALOG.md](NEW_SUBSTELLAR_CATALOG.md)
- Master CSV & Summary: [orion_m42_new_roman_substellar_catalog_107.csv](outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv), [phase8_f106drop_red_pmo_30_vetted.csv](outputs/tables/phase8_f106drop_red_pmo_30_vetted.csv), [phase8_catalog_summary.json](outputs/tables/phase8_catalog_summary.json)
- `F106`-Dropout Galleries: [fig13a_f106drop_red_pmo_vet_01_10.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig13a_f106drop_red_pmo_vet_01_10.svg), [fig13b_f106drop_red_pmo_vet_11_20.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig13b_f106drop_red_pmo_vet_11_20.svg), [fig13c_f106drop_red_pmo_vet_21_30.svg](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig13c_f106drop_red_pmo_vet_21_30.svg)
