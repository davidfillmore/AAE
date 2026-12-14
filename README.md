# AAE — Astronomy and Astrophysics Explorer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25174034.svg)](https://doi.org/10.5281/zenodo.25174034)

Open-source citizen-science astrophysics analyses, reproducible pipelines, catalogs, and visual atlases built from public space-telescope and all-sky archival datasets.

> **Full Illustrated Atlas & Deep-Dive Notes:** Browse the **[AAE Wiki](https://github.com/davidfillmore/AAE/wiki)** for full-resolution cutout galleries, commissioning diagnostics, literature benchmarks, and searchable discovery tables.

---

## Published Studies

### 1. Orion Nebula (`M42` / `NGC 1976`) — Nancy Grace Roman Space Telescope First Images (`PID 1083`)
**Focus:** Deep Substellar / Planetary-Mass Candidate Hunt, First In-Flight Validation of Honaker et al. (2026) Roman Color Relations, Trapezium Radiative Feedback, and Orion Dust Grain Growth ($R_V \approx 5.4$).

- **Master Discovery Catalog (107 Brand-New Roman-Only Candidates):**
  - Human-readable ranked table: [roman/orion_m42/NEW_SUBSTELLAR_CATALOG.md](roman/orion_m42/NEW_SUBSTELLAR_CATALOG.md)
  - Machine-readable CSV: [orion_m42_new_roman_substellar_catalog_107.csv](roman/orion_m42/outputs/tables/orion_m42_new_roman_substellar_catalog_107.csv)
- **Full 8-Phase Science & Commissioning Report:** [roman/orion_m42/RESULTS.md](roman/orion_m42/RESULTS.md)
- **Interactive Walkthrough Notebook:** [roman/orion_m42/orion_m42_walkthrough.ipynb](roman/orion_m42/orion_m42_walkthrough.ipynb)
- **Study Overview & Reproducibility Guide:** [roman/orion_m42/README.md](roman/orion_m42/README.md)
- **Dec 2026 Literature Tracker:** [roman/orion_m42/LITERATURE.md](roman/orion_m42/LITERATURE.md)
- **Wiki Deep Dives:**
  - [Orion M42 Overview](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Roman-First-Images-Overview)
  - [Commissioning QA & Zero-Point Audit](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Commissioning-QA-and-Zero-Point-Audit)
  - [Honaker+2026 In-Flight Benchmark](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Honaker-2026-In-Flight-Benchmark)
  - [107-Candidate Substellar Catalog](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Substellar-Candidate-Catalog)
  - [60-Candidate Visual Cutout Vetting Atlas](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Visual-Vetting-Galleries)

[![First In-Flight Benchmark of Honaker+2026 and Substellar H-R Diagram](roman/orion_m42/outputs/figures/fig11_honaker26_spectral_typing.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/orion_m42/outputs/figures/fig11_honaker26_spectral_typing.svg)

#### Headline Findings (`PID 1083`, Observed 8 Oct 2026, Released 7 Dec 2026)
- **107 Brand-New Roman-Only Substellar Candidates (`72` Outside JWST's NIRCam Footprint, `35` Inside):** Zero prior matches within `0.50″` across 10 VizieR Orion catalogs (`JWST/NIRCam`, `JWST/NIRSpec`, `VLT/HAWK-I`, `VISION VISTA`, `COUP`, `Ricci+08`, `HST`, `Spitzer`, `MLLA`, `HC2000`) and `4,022` SIMBAD objects.
- **54 Visually Vetted `Tier1_Gold` Planetary-Mass Point Sources (`F213 = 20.93–23.88 AB`, $\sim 2\text{--}12\,M_{\rm Jup}$):** `27 / 30` 3-band young `L0–L6` PMOs + `27 / 30` ultra-red `F106`-dropout PMOs verified pixel-by-pixel across 7-column cutouts (`F062`–`F213`, NIR RGB, `11″` wide `F213`), plus visually vetted `0.92″` (`369 AU`) wide companion candidate **`#1183`** (`Roman-ONC J053534.93-052716.1`) north of `[H97b] 20443`.
- **First In-Flight Benchmark of Honaker, Gizis & Rothermich et al. (Dec 4, 2026; `arXiv:2612.08216`):** Across `12` disk-free `JWST/NIRSpec` ONC brown dwarfs (`M6.5–L2`), in-flight Roman `F158 − F213` reproduces Honaker+2026's young polynomial with **`+0.08 ± 0.10 mag`** offset after VLT/HAWK-I commissioning zero-point anchoring — matching their published synthetic scatter (`0.11 mag`).
- **Commissioning `RomanCAL 1.2.0` Audit:** Documented piecewise inter-band WCS offsets (`0.05″–0.35″`, solved to `31.4 mas` vs. Gaia DR3 and `27–34 mas` vs. JWST), 6-pair azimuthal diffraction-spike veto (`150×` separation), `outlier_detection` bright-core clipping, and a systematic **`+0.45 to +0.67 mag`** AB zero-point offset vs. VLT/HAWK-I, VISTA, and JWST.
- **Trapezium Radiative Feedback & Dust Grain Growth:** Common-depth (`F213 ≤ 19.2 AB`) inner NIR disk fraction drops from **`33.6%`** ($r \ge 0.35\text{ pc}$) to **`9.1%`** ($r < 0.20\text{ pc}$, Fisher $p = 0.0016$, Spearman $\rho = +0.276, p = 3.9 \times 10^{-6}$); `14` proplyds recovered including cometary teardrops `[OW94] 180-331` and `112-152`; optical-to-NIR reddening slope yields **$R_V = 5.39$** (`6.0σ` flatter than diffuse Milky Way $R_V = 3.1$).

---

### 2. Carina Nebula Complex / NGC 3324 ("Cosmic Cliffs") — Roman Space Telescope 8-Band First Images (`PID 1059`)
**Focus:** First 7-Band Roman Optical-to-NIR Dust Extinction Law ($R_V = 3.05 \pm 0.21$), `15″` Multi-Band NICER Mapping, `RomanCAL 1.2.0` `Background2D` Dark-Pillar Audit, Triple-Telescope Triggered Star Formation, and 29 Eyeball-Vetted Embedded Protostars & Substellar Disk Candidates.

- **Master Visually Vetted Discovery Catalog (29 Grade A/A+ Roman Discoveries):**
  - Human-readable ranked table: [roman/carina_ngc3324/NEW_CARINA_DISCOVERIES_CATALOG.md](roman/carina_ngc3324/NEW_CARINA_DISCOVERIES_CATALOG.md)
  - Machine-readable 30-source vetted CSV (`29 PASS / 1 REJECT`): [carina_ngc3324_master_vetted_catalog.csv](roman/carina_ngc3324/outputs/tables/carina_ngc3324_master_vetted_catalog.csv)
  - Full 239-source local-annulus L3-verified YSO CSV: [carina_ngc3324_yso_8band_full.csv](roman/carina_ngc3324/outputs/tables/carina_ngc3324_yso_8band_full.csv)
- **Full 8-Band Science & Commissioning Report:** [roman/carina_ngc3324/RESULTS.md](roman/carina_ngc3324/RESULTS.md)
- **Interactive Walkthrough Notebook:** [roman/carina_ngc3324/carina_ngc3324_walkthrough.ipynb](roman/carina_ngc3324/carina_ngc3324_walkthrough.ipynb)
- **Study Overview & Reproducibility Guide:** [roman/carina_ngc3324/README.md](roman/carina_ngc3324/README.md)
- **Dec 2026 Literature & Spitzer/JWST Cross-Match:** [roman/carina_ngc3324/LITERATURE.md](roman/carina_ngc3324/LITERATURE.md)
- **Wiki Deep Dives:**
  - [Carina / Cosmic Cliffs Overview](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Cosmic-Cliffs-Overview)
  - [Commissioning QA & Background2D Audit](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Commissioning-QA-and-Background2D-Audit)
  - [29-Source Master Discovery Catalog](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Master-Discovery-Catalog)
  - [Outflow Close-Ups & Visual Vetting Atlas](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Visual-Vetting-Galleries)

[![Carina / NGC 3324 Triggered Star Formation and Sequential Age Stratification Across the Cosmic Cliffs Ionization Front](roman/carina_ngc3324/outputs/figures/fig05_carina_triggered_star_formation.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@16ff781/roman/carina_ngc3324/outputs/figures/fig05_carina_triggered_star_formation.svg)

#### Headline Findings (`PID 1059`, Observed 23 Oct 2026, Released 7 Dec 2026)
- **92,620-Source 8-Band Master Catalog (`7.9–18.6 mas` Astrometry) & `photom_0098` Leap:** Zero Orion-style `0.35″` per-SCA jumps; `569` Gaia DR3 kinematic NGC 3324 members (`μ = (-6.85, +2.86) mas yr⁻¹`); `photom_0098` cuts Orion's AB zero-point offset more than in half (`+0.12–+0.26 mag`, NIR colors flat to `<0.06 mag`) at `25.3–26.6 AB` 5σ depth.
- **Critical `RomanCAL 1.2.0` PDR Pipeline Discovery (`Background2D` Dark-Pillar `F184` Bias):** Coarse `Background2D` over-subtracts bright `Paα` PDR emission onto adjacent opaque `A_V = 18–28 mag` silhouette dust pillars, turning **`92.5%` (`185 / 200`)** of naive L4 dark-pillar Tier-2 detections into false positives (`+0.482 → -0.003 mag`). Tight local-annulus L3 photometry (`r_ap = 3.5 px`, `r_bg = 8–12 px`) removes 100% of this bias and tightens `Q_H18K` precision by nearly `2×` (`0.098 → 0.052 mag`).
- **First Full 7-Band Roman Extinction Law (`0.62–2.13 µm`) & `15″` NICER Map:** Global Gordon+2023 fit yields **$R_V = 3.05 \pm 0.21$** (NIR $A_\lambda \propto \lambda^{-1.90}$, closure `1.0099`), confirmed via a completeness-matched (`>95%`), zero-dilution spatial NICER test (`slope = 1.802` across `A_V = 5.2–13.0 mag`), ruling out central-Carina `Tr 14/16` anomalous `R_V = 4.2–5.0` dust by `>6σ`. The `15.3″` NICER map peaks at `A_V = 28.6 mag` (`~3,511 M_sun` cloud gas mass).
- **Triple-Telescope Confirmation of Triggered Star Formation:** Among **`239` L3-verified YSOs** (`146` Class II + `93` Class I; `99.2%` not in SIMBAD, `70.3%` undetected by VLT/HAWK-I), matched-depth Class I density jumps **`5.0–6.4×`** directly behind the Cosmic Cliffs rim (`4.31 ± 0.59 pc⁻²`, peaking at `6.37 pc⁻²`) before plunging to `0.87 pc⁻²` in the undisturbed cloud at identical `A_V = 8.6–9.4 mag`, matching a 6-stage evolutionary sequence across Chandra (`-1.64 pc`), Spitzer `SPICY` (`-1.49 / -0.19 / +0.13 pc`), Gaia (`-0.70 pc`), JWST `Reiter+22` MHO outflows (`+0.07 pc`), and Roman Class II / I (`-0.02 / +0.45 pc`, $p = 2.3 \times 10^{-15}$).
- **29 Visually Vetted Flagship Discoveries (`29 / 30 PASS`, `0` in SIMBAD/SPICY, `26 / 29` Undetected by VLT/HAWK-I):** `16` embedded Class I protostars (including Cosmic Cliffs rim binary `CAR-CI-03` and textbook RDI globulette `CAR-CI-14`), `4` JWST MHO outflow hosts/orphan-outflow candidates (collimated jet host `CAR-OUT-01`/`MHO 1650`, substellar outflow candidate `CAR-OUT-04`/`MHO 1654`), and `9` optical-dropout very low-mass / substellar disk YSOs (`CAR-VLM-01, 02, 07, 09` at `~20–75 M_Jup`).

---

## Astrophysics Tutorial Series

A five-part illustrated companion course in the **[AAE Wiki](https://github.com/davidfillmore/AAE/wiki/Astrophysics-Tutorial-Index)** introduces every physical concept, observational technique, and complete mathematical derivation used across our Orion and Carina Roman studies — progressing smoothly from conceptual amateur astronomy to advanced undergraduate derivations:

1. **[Light, Telescopes, Magnitudes & Photometry](https://github.com/davidfillmore/AAE/wiki/Tutorial-01-Light-Magnitudes-and-Photometry)** — AB magnitudes, distance modulus, Planck blackbody, Wien & Stefan–Boltzmann laws, Roman WFI filters
2. **[Detectors, Optics, PSFs, Signal-to-Noise & Astrometry](https://github.com/davidfillmore/AAE/wiki/Tutorial-02-Detectors-PSF-SNR-and-Astrometry)** — Airy diffraction, CCD/CMOS S/N equation, optimal aperture ($`R_{\rm opt} = 0.673\,\mathrm{FWHM}`$), local sky annuli, Gaia proper-motion astrometry
3. **[Interstellar Dust, Extinction Laws ($`R_V`$) & NICER Mapping](https://github.com/davidfillmore/AAE/wiki/Tutorial-03-Interstellar-Dust-Extinction-and-NICER)** — radiative transfer, Rayleigh/Mie grain growth, regression dilution & Malmquist traps, Lagrange-multiplier NICER derivation, cloud gas masses
4. **[Star Formation, YSOs, Disks & Radiative Feedback](https://github.com/davidfillmore/AAE/wiki/Tutorial-04-Star-Formation-YSOs-and-Feedback)** — virial Jeans mass, circumstellar disk $`T(r) \propto r^{-3/4}`$ SEDs, reddening-free $`Q`$-indices, Strömgren spheres & Spitzer H II expansion
5. **[Brown Dwarfs, Substellar Physics & Atmospheric Diagnostics](https://github.com/davidfillmore/AAE/wiki/Tutorial-05-Brown-Dwarfs-and-Substellar-Physics)** — Fermi–Dirac electron degeneracy & the $`0.075\,M_\odot`$ H-burning limit, brown-dwarf cooling, `1.4 μm` $`\mathrm{H}_2\mathrm{O}`$ & `2.2 μm` $`\mathrm{CH}_4`$ atmospheres, Honaker+2026 color tracks

All five multi-panel vector SVG diagrams (`tutorials/figures/*.svg`) are generated analytically via pure Python 3 stdlib in [`tutorials/plot_tutorial_figures.py`](tutorials/plot_tutorial_figures.py).

---

## Reproducible Environment

Create the Conda/Mamba analysis environment from [environment.yml](environment.yml):

```bash
mamba env create -f environment.yml
mamba activate roman
```

Large raw FITS/ASDF science mosaics are **never committed to Git**; each study's `README.md` documents how to retrieve the official public datasets directly from NASA/STScI MAST and AWS Open Data.

## License

Original AAE materials are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE). Third-party data and materials remain subject to their source terms.

## Acknowledgments & Scientific Caveat

This repository is an independent amateur/citizen-science astrophysics project. All Roman Space Telescope datasets are public commissioning data from NASA/STScI MAST (`PID 1083`, PI: C. Hedges; `PID 1059`, PI: J. Schlieder) hosted on AWS Open Data (`s3://stpubdata/roman/public/`), cross-matched with public ESA **Gaia DR3**, **JWST** (Luhman 2024; Luhman et al. 2024; Reiter et al. 2022), **VLT/HAWK-I** (Drass et al. 2016; Preibisch et al. 2014), **VISTA VISION**, **HST**, **Spitzer** (`SPICY` Kuhn et al. 2021; Megeath et al. 2012), **AllWISE**, **2MASS**, **Chandra**, **CDS VizieR**, and **SIMBAD** archives. Photometric substellar candidates — even when visually verified as unresolved point sources — can include compact high-redshift background galaxies until confirmed via near-IR spectroscopy or multi-epoch proper motion.
