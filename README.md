# AAE — Astronomy and Astrophysics Explorer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25174034.svg)](https://doi.org/10.5281/zenodo.25174034)

Open-source citizen-science astrophysics analyses, reproducible pipelines, catalogs, and visual atlases built from public space-telescope and all-sky archival datasets.

> **Full Illustrated Atlas & Deep-Dive Notes:** Browse the **[AAE Wiki](https://github.com/davidfillmore/AAE/wiki)** for full-resolution cutout galleries, commissioning diagnostics, literature benchmarks, and searchable catalogs.

---

## Published Studies

### 1. Orion Nebula (`M42` / `NGC 1976`) — Nancy Grace Roman Space Telescope First Images (`PID 1083`)
**Focus:** Are the faint red point sources in Roman's first Orion images new brown dwarfs and planetary-mass objects? **A null result:** most of them are background stars and galaxies seen through the cloud.

> **Correction (December 15, 2026).** The first version of this study (December 13 to 14) announced 107 new substellar candidates. Tests with a control field and with JWST and HST photometry reversed that conclusion, and the candidates are withdrawn. [RESULTS.md](roman/orion_m42/RESULTS.md#8-withdrawn-results) lists every withdrawn claim and the reason.

- **Results:** [roman/orion_m42/RESULTS.md](roman/orion_m42/RESULTS.md)
- **Revised catalog of the 142 sources, with the result of every test:** [orion_m42_f062_dropouts_revised.csv](roman/orion_m42/outputs/tables/orion_m42_f062_dropouts_revised.csv)
- **Study Overview & Reproducibility Guide:** [roman/orion_m42/README.md](roman/orion_m42/README.md)
- **Dec 2026 Literature Tracker:** [roman/orion_m42/LITERATURE.md](roman/orion_m42/LITERATURE.md)
- **Wiki Deep Dives:**
  - [Overview and results](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Roman-First-Images-Overview)
  - [Data quality: misaligned mosaics and zero points](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Commissioning-QA-and-Zero-Point-Audit)
  - [Dropout catalog](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Dropout-Catalog)
  - [Manuscript and reviews](https://github.com/davidfillmore/AAE/wiki/Orion-M42-Manuscript-and-Valency-Review)

[![Faint sources observed in the Orion Nebula Cluster and the background predicted from a control field](roman/orion_m42/outputs/figures/fig18_background_model.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@5f2b98d/roman/orion_m42/outputs/figures/fig18_background_model.svg)

#### Findings (`PID 1083`, Observed 8 Oct 2026, Released 7 Dec 2026)
- **Mostly background.** The search finds 142 sources that are bright in the infrared and invisible in the optical. Sources from an off-cloud control field, dimmed by the dust behind the cluster, predict 38 ± 6 of them in the area with verified photometry, where 44 are observed.
- **Little water absorption.** Cool objects absorb light near 1.4 µm, which dust cannot imitate. JWST and HST photometry shows this in 13 of 64 tested sources. Eleven of the 13 had been identified before, and the other two are close to the limit.
- **Misaligned mosaics.** Parts of the public Level 3 mosaics combine images that are misaligned by up to 1.7″. Only 28% of the field has verified photometry in all filters of the search. Several results of the first version came from this flaw.
- **Colors are not enough.** Simulated background sources receive the same spectral classes as the observed ones. A search like this needs a control field, a check of the image alignment, and spectra or water-band photometry.

---

### 2. Carina / NGC 3324 ("Cosmic Cliffs") — Roman Space Telescope 8-Band First Images (`PID 1059`)
**Focus:** Young stars and dust around NGC 3324. **The reported surge of protostars behind the Cosmic Cliffs is not confirmed.** Many of the young stars themselves are real, as JWST data show.

> **Correction (December 15, 2026).** The first version of this study (December 13 to 14) announced 239 young stars, 29 discoveries, and triggered star formation. Tests with a control field and with JWST photometry confirm 34 of the 239 and leave 32 as candidates. Of the 29 discoveries, 3 are confirmed and 3 remain candidates. [RESULTS.md](roman/carina_ngc3324/RESULTS.md#7-withdrawn-results) lists every withdrawn claim and the reason.

- **Results:** [roman/carina_ngc3324/RESULTS.md](roman/carina_ngc3324/RESULTS.md)
- **Revised catalog, with the result of every check:** [carina_ngc3324_candidates_revised.csv](roman/carina_ngc3324/outputs/tables/carina_ngc3324_candidates_revised.csv)
- **Study Overview & Reproducibility Guide:** [roman/carina_ngc3324/README.md](roman/carina_ngc3324/README.md)
- **Dec 2026 Literature & Other Catalogs:** [roman/carina_ngc3324/LITERATURE.md](roman/carina_ngc3324/LITERATURE.md)
- **Wiki Deep Dives:**
  - [Overview and results](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Cosmic-Cliffs-Overview)
  - [Data quality: two pitfalls next to bright nebulosity](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Commissioning-QA-and-Background2D-Audit)
  - [Candidate catalog](https://github.com/davidfillmore/AAE/wiki/Carina-NGC3324-Candidate-Catalog)

[![Where the young stars are, and how they compare with the first version and the control field](roman/carina_ngc3324/outputs/figures/fig09_carina_revised_candidates.svg)](https://cdn.jsdelivr.net/gh/davidfillmore/AAE@acc8c3e/roman/carina_ngc3324/outputs/figures/fig09_carina_revised_candidates.svg)

#### Findings (`PID 1059`, Observed 23 Oct 2026, Released 7 Dec 2026)
- **No surge behind the cliffs.** JWST photometry at 4.4 µm ([Crompvoets et al. 2024](https://doi.org/10.3847/1538-3881/ad51fc)) shows that young stars are as common in front of the edge (5.0 ± 1.6 and 7.1 ± 1.7 per pc²) as behind it (5.7 ± 1.4 per pc²), and rare deeper in the cloud. About half of the reported "protostars" behind the edge are ordinary stars behind dust.
- **Why dust misled us.** The color index of the first version was meant to cancel dust, but ordinary stars behind thick dust drift toward its limit. Dust also decided which young stars were called "protostars".
- **Confirmed young stars.** 34 published sources have a clear excess at 4.4 µm. Two of them are the stars of the candidate jets HH c-3 and HH c-4 ([Reiter et al. 2022](https://doi.org/10.1093/mnras/stac2820)).
- **Well-aligned mosaics.** The misaligned images found in the Orion mosaics do not occur here.
- **Normal dust.** Colors in seven filters give $R_V = 3.05 \pm 0.21$. A map with 15″ resolution peaks at $A_V$ = 28.6 mag (about 3,500 solar masses of gas in the field). These results of the first analysis were not repeated.
- **A bias in the official catalog.** Next to bright nebulosity, `RomanCAL 1.2.0` subtracts too much background from dark clouds and makes faint `F184` magnitudes 0.3 to 0.8 mag too faint. Photometry with a local background avoids this.

---

## Astrophysics Tutorial Series

A five-part illustrated companion course in the **[AAE Wiki](https://github.com/davidfillmore/AAE/wiki/Astrophysics-Tutorial-Index)** introduces every physical concept, observational technique, and complete mathematical derivation used across our Orion and Carina Roman studies — progressing smoothly from conceptual amateur astronomy to advanced undergraduate derivations:

1. **[Light, Telescopes, Magnitudes & Photometry](https://github.com/davidfillmore/AAE/wiki/Tutorial-01-Light-Magnitudes-and-Photometry)** — AB magnitudes, distance modulus, Planck blackbody, Wien & Stefan–Boltzmann laws, Roman WFI filters
2. **[Detectors, Optics, PSFs, Signal-to-Noise & Astrometry](https://github.com/davidfillmore/AAE/wiki/Tutorial-02-Detectors-PSF-SNR-and-Astrometry)** — Airy diffraction, CCD/CMOS S/N equation, optimal aperture ($`R_{\rm opt} = 0.673\,\mathrm{FWHM}`$), local sky annuli, Gaia proper-motion astrometry
3. **[Interstellar Dust, Extinction Laws ($`R_V`$) & NICER Mapping](https://github.com/davidfillmore/AAE/wiki/Tutorial-03-Interstellar-Dust-Extinction-and-NICER)** — radiative transfer, Rayleigh/Mie grain growth, regression dilution & Malmquist traps, Lagrange-multiplier NICER derivation, cloud gas masses
4. **[Star Formation, YSOs, Disks & Radiative Feedback](https://github.com/davidfillmore/AAE/wiki/Tutorial-04-Star-Formation-YSOs-and-Feedback)** — virial Jeans mass, circumstellar disk $`T(r) \propto r^{-3/4}`$ SEDs, reddening-free $`Q`$-indices and their limits, Strömgren spheres & Spitzer H II expansion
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

This repository is an independent amateur/citizen-science astrophysics project. All Roman Space Telescope datasets are public commissioning data from NASA/STScI MAST (`PID 1083`, PI: C. Hedges; `PID 1059`, PI: J. Schlieder) hosted on AWS Open Data (`s3://stpubdata/roman/public/`), cross-matched with public ESA **Gaia DR3**, **JWST** (Program 1256; Luhman 2024; Luhman et al. 2024; Reiter et al. 2022; Crompvoets et al. 2024), **VLT/HAWK-I** (Drass et al. 2016), **VISTA** (VISION; Preibisch et al. 2014), **HST** (Robberto et al. 2020), **Spitzer** (`SPICY` Kuhn et al. 2021; Megeath et al. 2012), **AllWISE**, **2MASS**, **Chandra**, **CDS VizieR**, and **SIMBAD** archives. Candidates selected by color — even when visually verified as point sources — can be reddened background stars or compact galaxies until they are confirmed by near-IR spectroscopy, water-band photometry, or proper motion. In the Orion study most of them were. In the Carina study, JWST photometry confirms an infrared excess for about half of the sources that it measured.
