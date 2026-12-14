# Carina / NGC 3324 ("Cosmic Cliffs") — Literature Audit & Multi-Telescope Cross-Match (`PID 1059`)

**Last Checked:** December 13, 2026 (arXiv API, NASA ADS/web, VizieR, SIMBAD, Gaia DR3)

---

## 1. December 2026 arXiv Preprint Audit (Post-Roman First Images Release)

NASA released the Nancy Grace Roman Space Telescope **First Images** commissioning dataset on **December 7, 2026**, including Program **`PID 1059`** (`CAR 169.1: Mosaics and Dithers - BOXGAP6`, PI: J. Schlieder; observed 2026-10-23). A systematic arXiv query covering November–December 2026 for Roman Space Telescope papers referencing Carina, NGC 3324, Gum 31, Cosmic Cliffs, or `PID 1059` returns:

| arXiv ID | Submitted | Authors | Title & Relevance |
|---|---|---|---|
| **`2612.13605v1`** | 2026-12-08 | Meier, Rizzo & Morgan | *Pixel Clarity: Exploring, Coloring and Sharing Large Astronomical Images in the Cloud, Shown with Nancy Grace Roman Space Telescope Data* — Cloud visualization tool demonstrating Roman First Images composites (including NGC 3324 / Carina); **contains no photometric catalog, dust extinction law, or YSO analysis.** |
| **`2612.08216`** | 2026-12-04 | Honaker, Gizis, Rothermich et al. | *Roman WFI Substellar Synthetic Color Polynomials* — Pre-release Roman WFI M/L/T dwarf color calibration (`F106, F129, F158, F213`) used directly in our `astro_models.py` substellar tracks. |

**Conclusion:** As of **December 13, 2026**, no published arXiv paper presents an 8-band photometric census, 7-band optical-to-NIR dust extinction law, triggered star-formation profile, or visually vetted embedded protostar/YSO catalog from Roman `PID 1059` in NGC 3324 / Gum 31.

---

## 2. Archival Multi-Telescope Catalog Cross-Match (`9.08′ × 9.08′` Core Footprint)

All archival catalogs below were queried across the exact `PID 1059` 2×2 skycell footprint (`RA [159.081°, 159.371°]`, `Dec [-58.668°, -58.517°]`) and cross-matched against our `92,620`-source Roman master catalog, `239` L3-verified YSOs, and `29` eyeball-vetted flagship discoveries:

| Catalog / Reference | Wavelength / Facility | Objects in Field | Matched to `92,620` Roman Sources | Matched to `239` L3 YSOs | Matched to `29` Vetted Flagship Discoveries |
|---|---|---:|---:|---:|---:|
| **Gaia DR3** (`I/355/gaiadr3`, epoch 2026.81) | Optical + Astrometry | 6,325 | 3,116 (`569` NGC 3324 members) | — | 0 (all optical dropouts) |
| **Preibisch et al. (2014)** (`J/A+A/572/A116`) | VLT/HAWK-I (`J, H, Ks`, to ~21.5 AB) | 24,964 | 11,203 | 71 (`168` / 70.3% Roman-only!) | 3 (`26 / 29` undetected by HAWK-I!) |
| **2MASS** (`II/246/out`) | Ground NIR (`J, H, Ks`) | 3,154 | ~2,700 | Bright tail only | 0 |
| **AllWISE** (`II/328/allwise`) | Mid-IR (`3.4–22 µm`) | 805 | 880 (incl. close blends) | 1 (`W1−W2≥0.35`) | 0 |
| **SPICY** (Kuhn et al. 2021; `J/ApJS/254/33`) | Spitzer/IRAC Mid-IR YSOs | 64 (`43` in core) | — | 3 (`<2.0″`) | **0** |
| **SIMBAD** (incl. Chandra `X`, `OPG2013`, `AGAL`, `HH`) | Multi-wavelength compilation | 559 (`59` YSOs, `177` X-ray, `6` `smm`, `3` `HH`) | 601 | 2 (`Y*O/Y*?`) | **0** |
| **Reiter et al. (2022)** (`MNRAS 517, 5382`; `arXiv:2210.01101`) | JWST/NIRCam Cosmic Cliffs Outflows (`MHO 1631–1654`, `HH`, driving sources) | 62 entries (`24` MHOs in core) | — | 5 (`<3.0″`) | 1 host (`CAR-OUT-01` = `2.9″` from `MHO 1650`) + 3 orphan-MHO candidates (`1.9″–7.6″`) |

---

## 3. Triple-Telescope Confirmation of Sequential Triggered Star Formation

Evaluating our exact Phase 3 Cosmic Cliffs ionization-front coordinate $d_{\rm front}$ (signed perpendicular distance from the $A_V = 6.5\text{ mag}$ NICER cliff contour; negative = Gum 31 H II cavity facing `HD 92206`, positive = compressed Cosmic Cliffs molecular wall) across **five independent observatories** reveals a textbook 6-stage evolutionary age gradient:

| Evolutionary Stage / Tracer | Observatory / Catalog | $N$ in Core | Median $d_{\rm front}$ (pc) | Interquartile Range (pc) | Physical Zone |
|---|---|---:|---:|---:|---|
| 1. X-ray Diskless / OB Halo (`Class III`) | **Chandra** (SIMBAD `X`) | 110 | **`-1.64`** | `-2.19` to `-0.46` | Deep Gum 31 Cavity (`HD 92206`) |
| 2. Bright Mid-IR Disks (`Class II`) | **Spitzer** (`SPICY` Kuhn+21) | 26 | **`-1.49`** | `-2.08` to `-0.63` | Gum 31 Cavity |
| 3. Kinematic Optical Cluster Members | **Gaia DR3** | 569 | **`-0.70`** | `-1.71` to `+0.13` | Cavity up to Rim |
| 4. Flat-Spectrum & Faint Disk YSOs (`Class II`) | **Spitzer** (`SPICY FS`) / **Roman** (`L3 Class II`) | 11 / 146 | **`-0.19` / `-0.02`** | `-0.91` to `+1.10` | Straddling Ionization Front |
| 5. Active Molecular Outflows & MIR Protostars | **JWST** (`Reiter+22 MHO`) / **Spitzer** (`SPICY Class I`) | 24 / 5 | **`+0.07` / `+0.13`** | `-0.09` to `+0.21` | Compressed PDR Rim Edge |
| 6. Deeply Embedded Protostars (`Class I`) | **Roman** (`PID 1059 L3 Class I`) | 93 | **`+0.45`** | `+0.10` to `+0.91` | Compressed Dust Wall & Pillars |

This independently confirms the collect-and-collapse and radiative-driven implosion (RDI) scenario proposed by Ohlendorf et al. (2013; *A&A* 552, A14) and Reiter et al. (2022; *MNRAS* 517, 5382), while extending the triggered Class I census `~4.5 mag` deeper and further into the opaque North Rim (`A_V = 20–28.6 mag`) than previous ground-based or mid-IR surveys.

---

## 4. Dust Extinction Law Context in Carina vs. NGC 3324

- Prior optical studies of the **central Carina Nebula** (`Tr 14`, `Tr 16`, $\eta$ Car; Carraro et al. 2004; Hur et al. 2012; Povich et al. 2011) famously reported anomalous high-$R_V$ dust ($R_V \approx 4.0\text{–}4.8$) inside the hyper-irradiated OB supercluster cavity, contrasted with standard diffuse Milky Way dust ($R_V \approx 3.1$) in the foreground Galactic plane.
- In contrast, our **7-band Roman WFI measurement (`0.62–2.13 µm`)** across the peripheral **NGC 3324 / Cosmic Cliffs** bubble yields **$R_V = 3.05 \pm 0.21$** (confirmed by our completeness-matched, zero-dilution spatial NICER test at `slope = 1.802` across `A_V = 5.2–13.0 mag`) with a steep NIR slope $A_\lambda \propto \lambda^{-1.90}$, closely matching modern Milky Way Galactic-plane curves (Wang & Chen 2019: $\alpha = 2.07$; Decleir et al. 2022; Gordon et al. 2023). This indicates that dust along the NGC 3324 / Gum 31 molecular wall has not undergone the extreme small-grain photo-destruction seen in the central `Tr 14 / Tr 16` core.

---

## 5. Key References

- Baraffe, I., Homeier, D., Allard, F., & Chabrier, G. 2015, *A&A*, 577, A42
- Carraro, G., Romaniello, M., Ventura, P., & Patat, F. 2004, *A&A*, 418, 525
- Decleir, M., Gordon, K. D., Andrews, J. E., et al. 2022, *ApJ*, 930, 15
- Gordon, K. D., Clayton, G. C., Decleir, M., et al. 2023, *ApJ*, 950, 86 (`G23`)
- Honaker, E., Gizis, J. E., Rothermich, A., et al. 2026, `arXiv:2612.08216`
- Hur, H., Sung, H., & Bessell, M. S. 2012, *AJ*, 143, 41
- Kuhn, M. A., de Souza, R. S., Krone-Martins, A., et al. 2021, *ApJS*, 254, 33 (`SPICY`)
- Meier, L. A., Rizzo, M. J., & Morgan, D. M. 2026, `arXiv:2612.13605`
- Ohlendorf, H., Preibisch, T., Gaczkowski, B., et al. 2013, *A&A*, 552, A14
- Preibisch, T., Zeidler, P., Ratzka, T., Roccatagliata, V., & Petr-Gotzens, M. G. 2014, *A&A*, 572, A116 (VLT/HAWK-I)
- Reiter, M., Trahin, B., McLeod, A. F., et al. 2022, *MNRAS*, 517, 5382 (`arXiv:2210.01101`)
- Wang, S., & Chen, X. 2019, *ApJ*, 877, 116
