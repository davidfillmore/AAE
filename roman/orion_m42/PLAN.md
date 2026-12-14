# Orion Nebula (`M42` / `PID 1083`) — Stellar Astrophysics Study Plan

> **Headline Science Focus:** **Brown Dwarf / Substellar Hunt + Trapezium Radiative Feedback** (full 4-phase sequential pipeline, modular Python scripts + figures + interactive Jupyter walkthrough notebook, anchored to Gaia DR3 epoch `2026.77`).
> **Target:** Orion Nebula Cluster (ONC) / M42 Core (`PID 1083`, PI: C. Hedges, observed 8 Oct 2026, `RomanCAL 1.2.0`)
> **Local Data:** `$ROMAN_ORION_ARCHIVE/Science_Data/` (`16.58 GiB`, 150 verified files)
> **Fiducial Distance:** $d = 400\text{ pc}$ ($\mu = m - M = 8.01\text{ mag}$, $1'' = 400\text{ AU}$, literature range $\sim 390\text{–}430\text{ pc}$)
> **Compute Environment:** Local laptop (Apple M5 Pro, 18 cores, 24 GiB RAM) · Conda env `roman` (`roman_datamodels 1.2.0`, `astropy 8.0.3`, `photutils 3.1.1`, `dust_extinction 1.7`, `pyarrow 26.0.1`)

---

## 1. Pre-Study Flight Data QA Audit (Key Findings)

Before designing the pipeline, we ran a read-only audit across all **30 L3 `_coadd.asdf`** (`5000 × 5000 float32`, `0.0550″/px`) and **30 L4 `_cat.parquet`** files covering our 3×2 contiguous core skycell grid (`13.39′ × 9.00′`, $\sim 1.56 \times 1.05\text{ pc}$ at 400 pc; RA `83.7014°–83.9256°`, Dec `-5.4847° to -5.3348°`). Four concrete flight-data characteristics shape this study:

### 1.1 Skycell Grid & Included Orion Landmarks

| Skycell Tile | Position in Grid | Famous Landmarks Inside Tile | Nebular Background (`F062` / `F158` median) | Finite Coverage (`5 bands`) |
|---|---|---|---|---|
| `083m06x40y57` | Center-North | **Trapezium ($\theta^1$ Ori C)**, **BN/KL Core (OMC-1)**, **OMC-1S**, **Proplyd core (LV 2 et al.)**, **HH 202** | Very high (`52.2` / `29.9`) | `98.5%–99.2%` |
| `083m06x40y56` | Center-South | **Orion Bar PDR**, **$\theta^2$ Ori A**, **HH 203/204** | High (`19.7` / `7.7`) | `92.9%–94.0%` |
| `083m06x39y57` | East-North | **Main Chasm / Dark Bay** (dense foreground dust lane) | Moderate (`7.6` / `6.6`) | `99.8%` |
| `083m06x39y56` | East-South | South of Dark Bay / east of Orion Bar | Moderate (`15.3` / `5.2`) | `64.2%` (`F062`), `99.5%` (NIR) |
| `083m06x41y57` | West-North | Western ONC / Orion Veil outskirts (**low-nebula control field**) | Low (`9.4` / `3.0`) | `99.4%–99.9%` |
| `083m06x41y56` | West-South | SW ONC outskirts (**deepest sensitivity / control field**) | Lowest (`6.8` / `1.8`) | `94.9%–100.0%` |

- *Outside our 3×2 core grid:* `M43` (`83.881°, -5.267°`) and protostar `HOPS 99` (`83.671°, -5.197°`) lie north/NW of `y57`. We can optionally pull 1–2 extra skycells later (~2.5 GiB per skycell across 5 bands) if we want to add HOPS 99 or M43, while keeping the core 3×2 M42 study completely self-contained.
- *Exposure & Depth:* `420–700 s` per tile/band; clean point sources reach **`~24.4–25.4 AB`** in the quieter outskirts (`F158` / `F213`) and **`~20–21 AB`** in the blazing Trapezium core — corresponding at $d = 400\text{ pc}$ to deep into the **brown-dwarf and ~2–10 $M_{\rm Jup}$ free-floating planetary-mass regime**!

### 1.2 Critical Commissioning Caveat #1 — Piecewise Inter-Band WCS Offsets (`0.05″` to `1.6″`)
- In this early commissioning release (`RomanCAL 1.2.0`, `cal_steps = flux, outlier_detection, skymatch, resample`), individual input SCA exposures inside a visit retain **residual astrometric offsets of `0.05″–0.9″` in RA and up to `1.57″` in Dec** between bands (and across SCA boundaries within a tile, e.g., `083m06x41y56` shifts by `ΔDec ≈ +1.57″` north of `y ~ 1500`).
- **Impact:** A naive `0.15″` sky cross-match on raw L4 catalogs recovers only **73 five-band matches** out of tens of thousands of detections!
- **Solution (built into Phase 1):** Use the L3 `context` exposure-footprint bitmask + piecewise/local star-to-star astrometric registration (2D displacement model per `context` region / smooth local grid anchored to `F213`, and optionally tied to Gaia DR3) to align all 5 bands to **`~10–30 mas` precision** — and simultaneously check for any intra-band multi-exposure PSF doubling in the L3 coadds.

### 1.3 Critical Commissioning Caveat #2 — Nebular Filaments & Saturated-Star Shredding in Raw L4 Catalogs
- Across the 6 core tiles, raw L4 counts (`F062`: 17,988; `F106`: 14,997; `F146`: 20,921; `F158`: 29,656; `F213`: 33,573) have **`75%–90%` flagged `is_extended == True`**.
- Inspection shows this combines (a) bright nebular filaments and ionization-front ridges segmented as fake sources, (b) saturated bright stars whose diffraction wings are shredded into 5–10 bogus bright detections, and (c) genuine extended objects (proplyds, compact H II knots, background galaxies).
- **Solution (built into Phase 1):** Do **not** blindly trust raw L4 catalogs. Combine morphology filtering (aperture concentration `aper02/aper04`, `fwhm`, `sharpness`, `psf_gof`, saturation-halo masking) with **custom local-annulus forced aperture/PSF photometry directly on the aligned L3 `_coadd.asdf` images**, anchored on vetted NIR (`F213` + `F158`) point sources. This also yields clean upper limits for `F062` optical dropouts!

---

## 2. Phased Research Plan

### Phase 1 — Astrometric Registration, Photometric QA & 5-Band Master Catalog *(Foundation)*
**Goal:** Produce a rigorously vetted, locally registered 5-band (`F062, F106, F146, F158, F213`) point-source + compact-source master catalog across the `13.4′ × 9.0′` M42 core, plus an honest QA report.

1. **Intra-Band & Inter-Band Astrometric Audit + Registration:**
   - Read L3 `context` maps for all 30 tiles to map exact per-exposure/SCA sub-regions inside each skycell.
   - Measure `(ΔRA, ΔDec)` offsets per `(tile, filter, context_region)` relative to `F213` using clean compact stars (`SNR >= 15`); verify residual RMS (`< 30 mas`) and check L3 stellar PSF ellipticity/FWHM per `context` region to flag any doubled-PSF overlap zones.
   - Deduplicate adjacent skycell overlap strips cleanly (using `flagged_spatial_id` + `0.15″` post-registration deduplication).
2. **Nebular-Resilient Point-Source Selection & Forced Photometry Benchmark:**
   - Cross-match registered L4 catalogs across all 5 bands to construct an initial multi-band catalog.
   - Benchmark pipeline `psf_flux` & `aper02_flux` against custom **local-annulus background-subtracted aperture photometry** (`r = 0.11″–0.22″`, tight sky annulus `0.33″–0.55″` to track steep Orion nebulosity gradients!) on L3 `_coadd.asdf` cutouts in both the blazing Trapezium (`x40y57`) and quiet western outskirts (`x41y56`).
   - Run **forced L3 photometry** at every registered `F213`/`F158` star position across all 5 bands so optical (`F062`, `F106`) dropouts get calibrated **3σ upper limits** rather than missing NaNs.
   - Mask saturated bright-star cores and 6-fold WFI diffraction spikes to eliminate false positives.
3. **Deliverables:**
   - Master 5-band Parquet catalog saved to `$ROMAN_ORION_ARCHIVE/Derived/` (kept off Git per `AGENTS.md`), lightweight summary stats & diagnostic plots saved in `explorations/orion_m42/outputs/`.
   - Diagnostic figures: (a) 3×2 footprint + landmark map, (b) before/after inter-band astrometry vector & residual plots, (c) L4 vs local-annulus photometry comparison & completeness/depth curves per region.

---

### Phase 2 — Orion Nebula Cluster Stellar Populations, CMDs & YSO / Disk Census *(Core Science Track 1)*
**Goal:** Characterize the ONC pre-main-sequence (PMS) stellar population across the full dynamic range from solar-mass stars down to brown dwarfs, and identify circumstellar-disk (IR-excess) YSOs & proplyd hosts.

1. **5-Band Color–Magnitude & Color–Color Diagrams:**
   - Construct clean CMDs (`F158 − F213` vs `F213`, `F106 − F213` vs `F213`, `F062 − F158` vs `F158`) segmented by environment: **Trapezium Core** (`x40y57`), **Orion Bar** (`x40y56`), **Dark Bay** (`x39y57`), and **Western Outskirts** (`x41y56/57`).
   - Construct NIR **Color–Color Diagrams (CCDs)** (`F106 − F158` vs `F158 − F213`) overlaid with `dust_extinction` reddening vectors ($R_V = 3.1$ vs $R_V = 5.5$) and empirical M/L dwarf + classical T Tauri star (CTTS) loci.
2. **IR-Excess YSO / Circumstellar Disk Identification:**
   - Separate three populations quantitatively: (a) unreddened/lightly reddened foreground + ONC photospheres, (b) deeply reddened background stars / embedded protostars along the reddening band, and (c) **K-band (`F213`) excess YSOs** shifted rightward of the reddening vector (hot inner circumstellar dust disks, Class I/II).
   - Map the **disk-excess fraction as a function of projected radial distance from $\theta^1$ Ori C** (`0.05–0.8 pc`) to test whether intense FUV/EUV radiation from the Trapezium O-stars externally photoevaporates inner disks!
3. **Compact Proplyd & Nebular Morphologies:**
   - Inspect compact `is_extended == True` sources with high optical-to-NIR contrast (`F062` ionization rim + `F213` central star) near the Trapezium and Orion Bar via 5-band L3 postage stamps (`3″ × 3″`) to catalog classic tadpole/teardrop proplyds and silhouette disks.

---

### Phase 3 — High-Resolution Dust Extinction ($A_V$) Map & Grain-Growth ($R_V$) Test *(Core Science Track 2)*
**Goal:** Measure dust column density and dust-grain properties across the Orion Bar, Main Chasm / Dark Bay, and OMC-1 ridge directly from stellar reddening.

1. **Filter-Integrated Reddening Law & $R_V$ Slope Test:**
   - Compute synthetic Roman WFI extinction coefficients ($A_{\rm F062}, A_{\rm F106}, A_{\rm F146}, A_{\rm F158}, A_{\rm F213}$) using `dust_extinction` (Fitzpatrick 1999 / Gordon et al. 2023) for both diffuse ISM ($R_V = 3.1$) and dense molecular cloud / Orion-like larger grains ($R_V = 5.5$).
   - Measure the empirical color-excess slope $E(\text{F106} - \text{F158}) / E(\text{F158} - \text{F213})$ (and `F062 − F106` vs `F106 − F213`) in the dense **Dark Bay / OMC-1** vs **Western Veil** to directly test for **grain growth ($R_V > 3.1$)** in Orion!
2. **NICER 2D Extinction Mapping:**
   - Estimate per-star $A_V$ and $\sigma(A_V)$ via multi-band NICER (combining `F106 − F158`, `F158 − F213`, and `F062 − F106` where available, iteratively rejecting IR-excess YSOs so disk emission doesn't bias $A_V$ upward!).
   - Reconstruct adaptive-resolution 2D $A_V$ and uncertainty maps (Gaussian kernel / k-nearest-neighbor, ~10″–30″ resolution) across the full `13.4′ × 9.0′` footprint.
   - Compare the stellar $A_V$ map directly against the L3 nebular emission morphology (`F062` ionized gas vs `F213` scattered/molecular H₂ emission) across the **Orion Bar** and **Dark Bay**.

---

### Phase 4 — Deep Substellar, Brown Dwarf & Planetary-Mass Candidate Search *(Core Science Track 3)*
**Goal:** Exploit Roman's 0.11″ resolution and 5-band optical+NIR coverage (especially `F146` spanning the 1.4 µm $\text{H}_2\text{O}$ steam band!) to hunt for cool brown dwarfs and free-floating planetary-mass candidates in M42.

1. **Photometric Water-Band (`1.4 µm H₂O`) & Optical-Dropout Selection:**
   - Target high-SNR (`SNR >= 10` in `F158` and `F213`), strictly point-like (`fwhm`, `aper02/aper04`, clean `psf_gof`) faint sources (`F213 > 19.5 AB`, corresponding to $M_{\rm F213} > 11.5$ / $\lesssim 15\,M_{\rm Jup}$ for low-to-moderate $A_V$) that are very red or undetected in `F062`.
   - Compute a **reddening-insensitive water-absorption index** $Q_{\rm H_2O}$ combining `F106`, `F146` (which dips when cool $T_{\rm eff} \lesssim 2800\text{ K}$ atmospheres form strong 1.4 µm $\text{H}_2\text{O}$ absorption!), `F158`, and `F213` — cleanly separating cool substellar atmospheres from heavily reddened background stars and distant galaxies.
2. **Multi-Band L3 Postage-Stamp Vetting Gallery:**
   - Automatically extract `65 × 65 px` (`3.6″ × 3.6″`) registered cutouts across all 5 bands + RGB composite (`F213/F158/F106`) for the top candidates so every single candidate is visually and quantitatively vetted against diffraction spikes, nebular knots, edge artifacts, and resolved background galaxies.
3. **Substellar Spatial Distribution & Wide-Pair Check:**
   - Check nearest-neighbor separations (`0.2″–2.5″`, `80–1000 AU` at 400 pc) among vetted faint substellar candidates to test for wide brown-dwarf / planetary-mass binaries (inspired by recent JWST Orion JuMBO studies!).

---

## 3. Proposed Workspace Organization & Compute Budget

```text
explorations/orion_m42/
├── PLAN.md                          # This research plan
├── config.py                        # Shared paths, filter zero-points, tile metadata, landmark coords
├── 01_astrometry_and_catalog.py     # Phase 1: WCS registration, forced L3 photometry, master catalog
├── 02_cmd_yso_populations.py        # Phase 2: CMDs, CCDs, IR-excess YSOs, radial disk fraction
├── 03_extinction_and_rv.py          # Phase 3: NICER A_V map, R_V grain-growth test, Orion Bar comparison
├── 04_substellar_candidates.py      # Phase 4: 1.4 um H2O index, dropout search, 5-band cutout vetting
├── orion_m42_walkthrough.ipynb      # Interactive Jupyter notebook tying plots & results together
└── outputs/                         # Lightweight PNG/PDF figures, summary CSV/JSON tables (Git-friendly)
```

- **Derived large tables/cutout cubes (Parquet/FITS/ASDF):** Written to `$ROMAN_ORION_ARCHIVE/Derived/` (never committed to Git).
- **RAM & Runtime Budget on M5 Pro (24 GiB RAM, 18 cores):**
  - Processing L3 tiles **one tile at a time** (5 bands × `5000×5000 float32` = `~500 MB` image arrays in RAM, peak `< 2.5 GiB` RAM).
  - Phase 1 full 6-tile astrometric registration + forced photometry: **~2–4 minutes** total runtime.
  - Phases 2–4 on the master Parquet catalog + candidate cutouts: **< 1 minute** each!

---

## 4. Key Design Decisions to Confirm Before Starting Phase 1

1. **Scope / Track Priority:** Run all 4 phases sequentially (Phase 1 foundation → Phases 2, 3, 4), or prioritize one science track first (e.g., Phase 1 → Phase 2 CMDs/YSOs, or Phase 1 → Phase 4 substellar hunt)?
2. **Workflow Format:** Modular reproducible Python scripts (`01_*.py`–`04_*.py`) + summary figures, an interactive Jupyter notebook (`Python (roman)` kernel), or **both** (recommended: clean scripts for pipeline steps + a walkthrough notebook for exploration)?
3. **Optional Extra Data:** Stay strictly with our **16.58 GiB 3×2 core grid** (`Trapezium + BN/KL + Orion Bar + Dark Bay + Western control`), or optionally inspect/fetch 1–2 extra skycells later (e.g., `HOPS 99` protostar or `M43`, or checking if another `F062` visit fills the 35.8% missing corner on `083m06x39y56`, ~0.5 GiB)?
4. **Astrometric Reference Frame:** Register all 5 bands cleanly to our internal `F213` reference frame (100% offline/fast), or also tie our master catalog to **Gaia DR3** (via a single quick cone query) for absolute sub-10-mas ICRS coordinates and proper-motion membership cross-checks of bright ONC stars?
