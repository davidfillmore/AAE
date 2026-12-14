# AAE — Amateur Astronomy Explorations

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

![First In-Flight Benchmark of Honaker+2026 and Substellar H-R Diagram](roman/orion_m42/outputs/figures/fig11_honaker26_spectral_typing.png)

#### Headline Findings (`PID 1083`, Observed 8 Oct 2026, Released 7 Dec 2026)
- **107 Brand-New Roman-Only Substellar Candidates (`72` Outside JWST's NIRCam Footprint, `35` Inside):** Zero prior matches within `0.50″` across 10 VizieR Orion catalogs (`JWST/NIRCam`, `JWST/NIRSpec`, `VLT/HAWK-I`, `VISION VISTA`, `COUP`, `Ricci+08`, `HST`, `Spitzer`, `MLLA`, `HC2000`) and `4,022` SIMBAD objects.
- **54 Visually Vetted `Tier1_Gold` Planetary-Mass Point Sources (`F213 = 20.93–23.88 AB`, $\sim 2\text{--}12\,M_{\rm Jup}$):** `27 / 30` 3-band young `L0–L6` PMOs + `27 / 30` ultra-red `F106`-dropout PMOs verified pixel-by-pixel across 7-column cutouts (`F062`–`F213`, NIR RGB, `11″` wide `F213`), plus visually vetted `0.92″` (`369 AU`) wide companion candidate **`#1183`** (`Roman-ONC J053534.93-052716.1`) north of `[H97b] 20443`.
- **First In-Flight Benchmark of Honaker, Gizis & Rothermich et al. (Dec 4, 2026; `arXiv:2612.08216`):** Across `12` disk-free `JWST/NIRSpec` ONC brown dwarfs (`M6.5–L2`), in-flight Roman `F158 − F213` reproduces Honaker+2026's young polynomial with **`+0.08 ± 0.10 mag`** offset after VLT/HAWK-I commissioning zero-point anchoring — matching their published synthetic scatter (`0.11 mag`).
- **Commissioning `RomanCAL 1.2.0` Audit:** Documented piecewise inter-band WCS offsets (`0.05″–0.35″`, solved to `31.4 mas` vs. Gaia DR3 and `27–34 mas` vs. JWST), 6-pair azimuthal diffraction-spike veto (`150×` separation), `outlier_detection` bright-core clipping, and a systematic **`+0.45 to +0.67 mag`** AB zero-point offset vs. VLT/HAWK-I, VISTA, and JWST.
- **Trapezium Radiative Feedback & Dust Grain Growth:** Common-depth (`F213 ≤ 19.2 AB`) inner NIR disk fraction drops from **`33.6%`** ($r \ge 0.35\text{ pc}$) to **`9.1%`** ($r < 0.20\text{ pc}$, Fisher $p = 0.0016$, Spearman $\rho = +0.276, p = 3.9 \times 10^{-6}$); `14` proplyds recovered including cometary teardrops `[OW94] 180-331` and `112-152`; optical-to-NIR reddening slope yields **$R_V = 5.39$** (`6.0σ` flatter than diffuse Milky Way $R_V = 3.1$).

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

This repository is an independent amateur/citizen-science astrophysics project. All Roman Space Telescope datasets are public commissioning data from NASA/STScI MAST (`PID 1083`, PI: C. Hedges) hosted on AWS Open Data (`s3://stpubdata/roman/public/`), cross-matched with public ESA **Gaia DR3**, **JWST** (Luhman 2024; Luhman et al. 2024), **VLT/HAWK-I**, **VISTA VISION**, **HST**, **Spitzer**, **Chandra COUP**, **CDS VizieR**, and **SIMBAD** archives. Photometric substellar candidates — even when visually verified as unresolved point sources — can include compact high-redshift background galaxies until confirmed via near-IR spectroscopy (`1.4 µm H₂O` steam band) or multi-epoch proper motion.
