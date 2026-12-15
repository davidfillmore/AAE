# Carina / NGC 3324 ("Cosmic Cliffs"): Literature and Other Catalogs (`PID 1059`)

**Last checked:** December 15, 2026 (arXiv, Crossref, VizieR, SIMBAD, Gaia DR3)

> **Corrections (December 15, 2026).** The first version of this page presented an age sequence with Roman's "Class II" and "Class I" sources as evidence of triggered star formation. The Roman entries are withdrawn ([RESULTS.md](RESULTS.md#7-withdrawn-results)). It also named the wrong instrument for Preibisch et al. (2014), which is the VISTA survey and not VLT/HAWK-I, and wrong co-authors for Reiter et al. (2022). Crompvoets et al. (2024), a JWST study of young stars in this field, was missing.

---

## 1. Papers on the Roman Images

NASA released the Roman First Images on December 7, 2026, including Program 1059 (PI: J. Schlieder; observed October 23, 2026). An arXiv search for papers on NGC 3324, Gum 31, or the Cosmic Cliffs with Roman data finds:

| arXiv ID | Submitted | Authors | Content |
|---|---|---|---|
| [2612.13605](https://arxiv.org/abs/2612.13605) | 2026-12-08 | Meier, Rizzo & Morgan | *Pixel Clarity.* Cloud software to view large images, shown with the Roman First Images. No photometry of NGC 3324. |
| [2612.08216](https://arxiv.org/abs/2612.08216) | 2026-12-04 | Honaker, Gizis, Rothermich et al. | *New Backyard Worlds: Planet 9 Discoveries and Roman Space Telescope Substellar Object Colors.* Predicted Roman colors of cool dwarfs, used in `astro_models.py`. |

## 2. Other Catalogs of the Field

| Catalog | Telescope | Objects in the field | Use in this study |
|---|---|---:|---|
| Gaia DR3 | *Gaia*, optical | 6,325 | Astrometry; 569 likely members of NGC 3324 |
| Preibisch et al. (2014) | VISTA, `J`, `H`, `Ks` | 24,964 | Zero points; changes of brightness |
| 2MASS | Ground, `J`, `H`, `Ks` | 3,154 | Bright stars |
| AllWISE | *WISE*, 3.4 to 22 µm | 805 | Comparison |
| SPICY (Kuhn et al. 2021) | *Spitzer*, 3.6 to 8 µm | 43 | Known young stars: Roman measured 25, the published selection contains 3 |
| Crompvoets et al. (2024) | JWST/NIRCam, 0.9 to 4.7 µm | 19,497 (a third of the field) | Independent test at 4.4 µm ([RESULTS.md](RESULTS.md#4-what-jwst-shows)) |
| Reiter et al. (2022) | JWST/NIRCam | 24 outflows, 23 proposed driving stars | Two published sources are the stars of the candidate jets HH c-3 and HH c-4 |

## 3. Young Stars and the Edge of the Cloud

Median distance from the edge (the contour `A_V` = 6.5 mag of our extinction map; negative in front of the cloud):

| Objects | Telescope | Number | Median distance (pc) | Middle half (pc) |
|---|---|---:|---:|---|
| X-ray sources | *Chandra* (SIMBAD) | 110 | −1.64 | −2.19 to −0.46 |
| Young stars, Class II | *Spitzer* (SPICY) | 26 | −1.49 | −2.08 to −0.63 |
| Likely cluster members | *Gaia* DR3 | 569 | −0.70 | −1.71 to +0.13 |
| Molecular outflows | JWST | 24 | +0.07 | −0.09 to +0.21 |

The table is not an age sequence. Each telescope covers a different part of the field and is sensitive to different stars, and the 110 X-ray entries contain only 65 distinct sources. Ohlendorf et al. (2013) and Reiter et al. (2022) discuss how radiation may trigger star formation here.

## 4. The Dust Law in Context

- Studies of the central Carina Nebula (Tr 14, Tr 16) found an unusual dust law with `R_V` ≈ 4.0 to 4.8 (Carraro et al. 2004; Hur et al. 2012).
- Our measurement in seven Roman filters gives `R_V` = 3.05 ± 0.21 around NGC 3324, as in most of the Milky Way (Wang & Chen 2019; Decleir et al. 2022; Gordon et al. 2023).

## 5. References

- Carraro, G., Romaniello, M., Ventura, P., & Patat, F. 2004, *A&A*, 418, 525
- Crompvoets, B. L., Di Francesco, J., Teimoorinia, H., & Preibisch, T. 2024, *AJ*, 168, 63 ([doi:10.3847/1538-3881/ad51fc](https://doi.org/10.3847/1538-3881/ad51fc))
- Decleir, M., Gordon, K. D., Andrews, J. E., et al. 2022, *ApJ*, 930, 15
- Gordon, K. D., Clayton, G. C., Decleir, M., et al. 2023, *ApJ*, 950, 86
- Honaker, E. J., Gizis, J. E., Rothermich, A., et al. 2026, [arXiv:2612.08216](https://arxiv.org/abs/2612.08216)
- Hur, H., Sung, H., & Bessell, M. S. 2012, *AJ*, 143, 41
- Kuhn, M. A., de Souza, R. S., Krone-Martins, A., et al. 2021, *ApJS*, 254, 33 ([doi:10.3847/1538-4365/abe465](https://doi.org/10.3847/1538-4365/abe465))
- Meier, L. A., Rizzo, M. J., & Morgan, D. M. 2026, [arXiv:2612.13605](https://arxiv.org/abs/2612.13605)
- Ohlendorf, H., Preibisch, T., Gaczkowski, B., et al. 2013, *A&A*, 552, A14
- Preibisch, T., Zeidler, P., Ratzka, T., Roccatagliata, V., & Petr-Gotzens, M. G. 2014, *A&A*, 572, A116 ([doi:10.1051/0004-6361/201424045](https://doi.org/10.1051/0004-6361/201424045))
- Reiter, M., Morse, J. A., Smith, N., Haworth, T. J., et al. 2022, *MNRAS*, 517, 5382 ([doi:10.1093/mnras/stac2820](https://doi.org/10.1093/mnras/stac2820))
- Wang, S., & Chen, X. 2019, *ApJ*, 877, 116
