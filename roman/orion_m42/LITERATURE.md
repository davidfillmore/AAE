# Recent Literature & arXiv Tracking — Orion Nebula (`M42` / `PID 1083`) & Roman Substellar Science

> **Last Checked:** December 13, 2026 (live arXiv `astro-ph` API + web search; 6 days after the Dec 7, 2026 AGU Roman First Images release)
> **Status of Roman `PID 1083` Orion Announcements:** **No** arXiv preprints, RNAAS notes, or ATels have yet announced photometric catalogs, proplyd lists, or brown-dwarf / planetary-mass discoveries from Roman's Orion Nebula (`PID 1083`) dataset.

---

## 1. Direct December 2026 Roman First Images Preprints & Mission Releases

| Date | Reference | Authors | Relevance to Our Orion M42 Study |
|---|---|---|---|
| **2026-12-08** | **[arXiv:2612.13605](https://arxiv.org/abs/2612.13605)** | L. A. Meier, M. J. Rizzo, D. M. Morgan | *"Pixel Clarity: Exploring, Coloring and Sharing Large Astronomical Images in the Cloud, Shown with Nancy Grace Roman Space Telescope Data."* Only arXiv paper to date directly showing Dec 7 Roman commissioning mosaics (Galactic Center, Orion Nebula, Carina/NGC 3324); cloud visualization tool, no stellar/substellar catalog. |
| **2026-12-07** | NASA / STScI AGU First Images Release (`PID 1083`) | PI: C. Hedges (NASA-GSFC) | 11-hour opportunistic commissioning mosaic of Orion (`8` WFI fields, `1.7° × 1.8°`), highlighting proplyds, brown dwarfs, and H₂ jets ahead of primary science operations starting Jan 1, 2027. Early transient pipeline (RAPID) reported supernova `AT2026amqr` (non-Orion). |

---

## 2. Roman Substellar Color–Spectral Type Benchmark (Directly Applied in Phase 6)

- **[arXiv:2612.08216](https://arxiv.org/abs/2612.08216)** *(Dec 4, 2026)* — **Easton J. Honaker, John E. Gizis, Austin Rothermich et al.** (*Backyard Worlds: Planet 9*): *"New Backyard Worlds: Planet 9 Discoveries and Roman Space Telescope Substellar Object Colors."*
  - Computes synthetic **Roman WFI AB colors** (`F106, F129, F158, F213`, using `stpsf` passbands) from `667` near-IR spectra (`M0–T9`, combining new Backyard Worlds spectra + `SPLAT` standards + `SIMPLE` archive) and fits separate polynomial color–spectral type relations $y = \sum_{i=0}^{N} c_i x^i$ ($x = \text{SptN}$, where `M0 = 0`, `L0 = 10`, `T0 = 20`) for **young** (`M7–L6`), **field** (`M0–T9`), and **subdwarf** (`M2–T9`) populations.
  - Explicitly notes prior to Roman's Dec 7 release that in-flight validation was not yet possible (*"We anticipate the relations presented in this work will likely require minor adjustments to reflect Roman's in-flight performance"*).
  - **Implemented verbatim in [astro_models.py](astro_models.py)** and compared with in-flight photometry in **[06_honaker26_spectral_typing.py](06_honaker26_spectral_typing.py)** for our Roman-detected JWST/NIRSpec + Luhman (2024) spectroscopically typed ONC brown dwarfs (`M6–L0`) and applied to all `142` dropouts. A later test showed that the resulting types do not separate cluster members from background sources ([RESULTS.md](RESULTS.md), Section 6).

### Exact Published Roman WFI AB Polynomials (`Table tab:polyfits`, `arXiv:2612.08216`)

| Color (AB) | Class | Valid `SptN` | $c_0$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ | $c_5$ | RMS (mag) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `F106 − F158` | **young** | `[7.0, 16.0]` (`M7–L6`) | `-1.6614` | `+0.33644` | `-9.4534e-3` | — | — | — | `0.1698` |
| `F106 − F158` | field | `[0.0, 29.0]` (`M0–T9`) | `+0.25955` | `-6.4194e-3` | `-5.2456e-3` | `+2.0748e-3` | `-1.3171e-4` | `+2.2977e-6` | `0.1510` |
| `F106 − F213` | **young** | `[7.0, 16.0]` (`M7–L6`) | `-2.5264` | `+0.46988` | `-1.2294e-2` | — | — | — | `0.2624` |
| `F106 − F213` | field | `[0.0, 29.0]` (`M0–T9`) | `-0.024124` | `+0.030600` | `-1.2764e-2` | `+3.6048e-3` | `-2.2381e-4` | `+3.9307e-6` | `0.2458` |
| `F158 − F213` | **young** | `[7.0, 16.0]` (`M7–L6`) | `-0.49909` | `+0.067932` | — | — | — | — | `0.1121` |
| `F158 − F213` | field | `[0.0, 29.0]` (`M0–T9`) | `-0.28611` | `+0.040510` | `-8.4937e-3` | `+1.6353e-3` | `-9.6747e-5` | `+1.7043e-6` | `0.1386` |

*(Full 6-color set including `F106−F129`, `F129−F158`, `F129−F213`, and subdwarf tracks is also stored in `astro_models.py` for our upcoming 8-band Carina / Gum 31 `PID 1059` study, which includes `F129`!)*

---

## 3. December 2026 JWST Orion Substellar Series ("Storms are Brewing in Orion", GO 8155)

A coordinated 7-paper JWST/NIRCam (`1.62` & `2.50 µm`, 36 hr monitoring of ~250 ONC substellar worlds, ~40 below `13 M_Jup`) series was posted on Dec 8–10, 2026. None of the 142 dropouts lies in its field:

| Date | arXiv ID | Lead Authors | Key Finding |
|---|---|---|---|
| **2026-12-08** | [2612.13877](https://arxiv.org/abs/2612.13877) | M. A. Limbach, A. Vanderburg, M. De Furio | Survey overview: rotational variability, ~25 substellar dippers, ~10 flaring sources, and candidate transiting multi-exomoon/ring system **`STORM 58`** (`~8.5 M_Jup`). |
| **2026-12-08** | [2612.13876](https://arxiv.org/abs/2612.13876) | R. Ashtari, M. J. Wilson, M. A. Limbach | Multiple candidate occultations around super-Jupiter `STORM 58`. |
| **2026-12-08** | [2612.13874](https://arxiv.org/abs/2612.13874) | K. Franson, M. A. Limbach, A. Vanderburg | 18.8-yr Keck+JWST proper motion `(1.8±0.4, 2.2±0.3) mas/yr` + OMC-1 extinction rules out foreground/background (`>99.9%` ONC membership for `STORM 58`). |
| **2026-12-08** | [2612.13871](https://arxiv.org/abs/2612.13871) | J. G. Rogers, M. A. Limbach, A. Vanderburg | External **EUV photoevaporation by $\theta^1$ Ori C** strips exomoon atmospheres within `≲ 10⁴ AU` (`STORM 58` lies at `~3,860 AU` from $\theta^1$ Ori C). |
| **2026-12-08** | [2612.13870](https://arxiv.org/abs/2612.13870) | M. C. Garza, A. Vanderburg, M. A. Limbach | 24 substellar dipper candidates (`~50 M_Jup` down to `~7 M_Jup`). |
| **2026-12-09** | [2612.15026](https://arxiv.org/abs/2612.15026) | M. Ju, M. Soares-Furtado, M. A. Limbach | First NIR catalog of 13 flares on 11 young substellar hosts (`9.3–81.5 M_Jup`, `10³¹–10³³ erg`). |
| **2026-12-10** | [2612.17150](https://arxiv.org/abs/2612.17150) | A. M. McCarthy, M. A. Limbach, A. Vanderburg | Population variability & rotation periods down to `2.9 M_Jup`. |

---

## 4. Baseline Orion Reference Catalogs Cached Locally (`Derived/literature/`)

Cross-matched in Phase 5 ([05a_fetch_literature_catalogs.py](05a_fetch_literature_catalogs.py), [05b_crossmatch_substellar_and_proplyds.py](05b_crossmatch_substellar_and_proplyds.py)):
- **JWST/NIRCam Substellar & JuMBO Re-evaluation:** Luhman (2024), `AJ 168, 230` (`J/AJ/168/230`) — `79` known substellar, `242` JWST candidates, `64` JuMBO components (Pearson & McCaughrean 2023, `arXiv:2310.01231`).
- **JWST/NIRSpec Substellar Spectroscopy:** Luhman et al. (2024), `ApJ 975, 162` (`J/ApJ/975/162`) — `22` confirmed M6.5–L ONC brown dwarfs & proplyds.
- **Deep Ground-Based & HST/Chandra/Spitzer Anchors:** Drass et al. (2016) VLT/HAWKI (`J/MNRAS/461/1734`), Meingast et al. (2016) VISION VISTA (`J/A+A/587/A153`), Getman et al. (2005) COUP Chandra X-ray (`J/ApJS/160/319`), Ricci et al. (2008) HST Proplyds (`J/AJ/136/2136`), Robberto et al. (2013) HST Treasury (`J/ApJS/207/10`), Megeath et al. (2012) Spitzer (`J/AJ/144/192`), Muench et al. (2002) MLLA (`J/ApJ/573/366`), Hillenbrand & Carpenter (2000) HC2000 (`J/ApJ/540/236`), plus `4,022` SIMBAD objects.
