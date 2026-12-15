#!/usr/bin/env python3
"""Phase 21: a second water band for #2947 and #1719, the only unlisted dropouts above the water limit of script 17.

Water also absorbs near 2.8 micron.  The public NIRCam mosaics of Program 1256 cover the band with F277W and the continuum
with F360M.  The colour F277W - F360M is compared with its trend against F182M - F360M, which reddening moves along a line, for
the same three groups as in script 17: spectroscopically typed objects of the ONC (M6.5 and later), field stars, and dropouts.

  photometry   aperture fluxes (r = 2.2 px, 5-11 px annulus) at the positions of script 17; instrumental magnitudes are enough,
               because only differences between sources are used.
  index        distance from the line fitted to ordinary sources, positive with water absorption.
  probability  both indices together, from two-dimensional densities of typed objects and of ordinary sources, with the share
               of late-type objects among the unlisted dropouts inferred from the same data.  It is evaluated for three
               choices of the ordinary sources, and the spread is the uncertainty.

Ice on dust grains absorbs near 3 micron as well, so that thick dust can imitate a weak band.  A spectrum is still needed.

Products: outputs/tables/phase21_second_water_band.json.
"""
import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr

import reanalysis_lib as rl
from config import REANALYSIS_DIR, TABLE_DIR

warnings.filterwarnings("ignore")
p17 = rl.phase("17_independent_catalog_tests")
MOSAIC = {"F277W": "o001/jw01256-o001_t001_nircam_clear-f277w_i2d.fits", "F360M": "o001/jw01256-o001_t001_nircam_clear-f360m_i2d.fits"}
CUTOUTS = REANALYSIS_DIR / "external_catalogs" / "nircam_1256_lw_cutouts.npz"
HALF, R_AP, R_IN, R_OUT = 13, 2.2, 5.0, 11.0
SOURCES = {2947: "tier_b", 1719: "tier_b", 2705: "field"}        # 2705: a field star of script 17 that stands out in both bands


def sample() -> pd.DataFrame:
    d = pd.read_parquet(REANALYSIS_DIR / "external_catalogs" / "nircam_forced_photometry.parquet")
    ok = (d["snr_F140M"] > 5) & (d["snr_F162M"] > 5) & (d["snr_F182M"] > 5) & np.isfinite(d["W"])
    late = d["kind"].isin(["T1_known", "T2_candidate"]) & (d["sptn"] >= 6.5)
    other = d["kind"].isin(["field", "tier_b"]) & ~((d["kind"] == "field") & (d["luhman24_list"] != ""))
    d = d[ok & (late | other)].reset_index(drop=True)
    d["late"] = d["kind"].isin(["T1_known", "T2_candidate"])
    return d


def fetch(d: pd.DataFrame) -> None:
    """Cutouts by byte range from the public bucket (as in script 17)."""
    import requests
    from astropy.io import fits
    from astropy.wcs import WCS

    out = {"ra": d["ra"].to_numpy()}
    for f, rel in MOSAIC.items():
        url = p17.BUCKET + rel
        with fits.open(url, use_fsspec=True, fsspec_kwargs={"block_size": 2 ** 20}) as h:
            s = h["SCI"]
            w, ny, nx, off = WCS(s.header), s.header["NAXIS2"], s.header["NAXIS1"], s._data_offset
            if s.header["BITPIX"] != -32:
                raise RuntimeError("unexpected pixel type")
        x, y = w.world_to_pixel(p17.sky(d["ra"], d["dec"]))
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        st = np.full((len(d), 2 * HALF + 1, 2 * HALF + 1), np.nan, np.float32)

        def read(k: int, url=url, off=off, nx=nx, ix=ix, iy=iy, st=st) -> None:
            a = off + 4 * nx * (iy[k] - HALF)
            b = a + 4 * nx * (2 * HALF + 1) - 1
            for _ in range(5):
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    break
            else:
                raise RuntimeError(f"range request failed: {r.status_code}")
            st[k] = np.frombuffer(r.content, dtype=">f4").reshape(2 * HALF + 1, nx)[:, ix[k] - HALF: ix[k] + HALF + 1]

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(read, np.where((ix > HALF) & (iy > HALF) & (ix < nx - HALF - 1) & (iy < ny - HALF - 1))[0]))
        out[f"s_{f}"], out[f"x_{f}"], out[f"y_{f}"] = st, x - ix, y - iy
    np.savez_compressed(CUTOUTS, **out)


def photometry(d: pd.DataFrame) -> pd.DataFrame:
    from photutils.aperture import CircularAperture, aperture_photometry

    z, (yy, xx) = np.load(CUTOUTS), np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1].astype(float)
    for f in MOSAIC:
        dx, dy = [], []
        for k in range(len(d)):                                   # common shift of the mosaic, from the peaks next to the targets
            s = z[f"s_{f}"][k][HALF - 4:HALF + 5, HALF - 4:HALF + 5]
            if np.isfinite(s).all():
                a, b = np.unravel_index(np.argmax(s), s.shape)
                dx.append(b - 4 - z[f"x_{f}"][k])
                dy.append(a - 4 - z[f"y_{f}"][k])
        dx, dy = np.array(dx), np.array(dy)
        h, xe, ye = np.histogram2d(dx, dy, bins=np.arange(-4.25, 4.5, 0.5))
        i, j = np.unravel_index(h.argmax(), h.shape)
        n = (np.abs(dx - xe[i] - 0.25) < 1) & (np.abs(dy - ye[j] - 0.25) < 1)
        sx, sy = np.median(dx[n]), np.median(dy[n])
        m, e = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for k in range(len(d)):
            s = z[f"s_{f}"][k].astype(float)
            x0, y0 = z[f"x_{f}"][k] + sx, z[f"y_{f}"][k] + sy
            r = np.hypot(xx - x0, yy - y0)
            if not np.isfinite(s[r < 3.5]).all():
                continue
            g = np.nan_to_num(np.clip(s - np.nanmedian(s[(r > R_IN) & (r < R_OUT)]), 0, None) * np.exp(-0.5 * (r / 1.5) ** 2))
            if g.sum() > 0 and np.hypot((g * xx).sum() / g.sum() - x0, (g * yy).sum() / g.sum() - y0) <= 1:
                x0, y0 = (g * xx).sum() / g.sum(), (g * yy).sum() / g.sum()
            r = np.hypot(xx - x0, yy - y0)
            an = s[(r > R_IN) & (r < R_OUT) & np.isfinite(s)]
            med, sd = np.median(an), 1.4826 * np.median(np.abs(an - np.median(an)))
            an = an[np.abs(an - med) < 3 * sd]
            ap = CircularAperture((x0 + HALF, y0 + HALF), R_AP)
            v = float(aperture_photometry(np.nan_to_num(s, nan=np.median(an)), ap)["aperture_sum"][0]) - np.median(an) * ap.area
            if v > 0:
                m[k], e[k] = -2.5 * np.log10(v), 1.0857 * an.std() * np.sqrt(ap.area * (1 + ap.area / len(an))) * 1.5 / v
        d[f"m_{f}"], d[f"e_{f}"] = m, np.hypot(e, 0.03)
    return d


def line(d: pd.DataFrame, ref: np.ndarray) -> np.ndarray:
    x, y = d["F182M"] - d["m_F360M"], d["m_F277W"] - d["m_F360M"]
    k = ref & np.isfinite(x) & np.isfinite(y)
    for _ in range(8):
        p = np.polyfit(x[k], y[k], 1)
        q = y - np.polyval(p, x)
        med = np.median(q[k])
        k = ref & ((q - med).abs() < 2.5 * 1.4826 * np.median((q[k] - med).abs()))
    return p


def main() -> None:
    d = sample()
    if not CUTOUTS.exists():
        fetch(d)
    d = photometry(d)
    good = (d["e_F277W"] < 0.15) & (d["e_F360M"] < 0.15)
    special = d["source_id"].isin(SOURCES) & ~d["late"]
    field, drop = (d["kind"] == "field") & good, (d["kind"] == "tier_b") & (d["luhman24_list"] == "") & good
    refs = {"field stars and dropouts": (field | drop) & ~special, "field stars of similar brightness": field & d["F162M"].between(19.5, 22) & ~special, "dropouts behind the same cloud": drop & ~special}
    out, f = {"n_late_type": int((d["late"] & good).sum()), "references": {}}, np.linspace(0, 0.6, 1201)
    for name, ref in refs.items():
        p = line(d, ref.to_numpy())
        d["I"] = d["m_F277W"] - d["m_F360M"] - np.polyval(p, d["F182M"] - d["m_F360M"])
        L, O, D = d[d["late"] & good], d[ref], d[drop]
        kl, ko = gaussian_kde(np.vstack([L["W"], L["I"]]), 0.45), gaussian_kde(np.vstack([O["W"], O["I"]]), 0.4)
        v = np.vstack([D["W"], D["I"]])
        like = np.sum(np.log(f[:, None] * kl(v) + (1 - f[:, None]) * ko(v) + 1e-9), axis=1)
        post = np.exp(like - like.max())
        post /= post.sum()
        row = {"n": len(O), "index_late_type_p16_p50_p84": np.percentile(L["I"], [16, 50, 84]).tolist(), "index_ordinary_p16_p50_p84": np.percentile(O["I"], [16, 50, 84]).tolist(),
               "correlation_of_the_indices": float(spearmanr(O["W"], O["I"])[0]), "sources": {}}
        for s, kind in SOURCES.items():
            r = d[(d["source_id"] == s) & (d["kind"] == kind)].iloc[0]
            ratio = float((kl([[r["W"]], [r["I"]]]) / ko([[r["W"]], [r["I"]]]))[0])
            row["sources"][str(s)] = {"W": float(r["W"]), "second_index": float(r["I"]), "second_index_error": float(np.hypot(r["e_F277W"], r["e_F360M"])), "share_of_ordinary_at_or_above": float((O["I"] >= r["I"]).mean()),
                                      "share_of_late_type_at_or_below": float((L["I"] <= r["I"]).mean()), "ordinary_as_high_in_both": int(((O["W"] >= r["W"]) & (O["I"] >= r["I"])).sum()),
                                      "probability_late_type": float(np.sum(post * f * ratio / (f * ratio + 1 - f)))}
        out["references"][name] = row
    # does reddening alone raise the first index?
    d["E"] = d["F162M"] - d["F182M"]
    o = d[~d["late"] & (d["luhman24_list"] == "") & ~special]
    out["first_index_against_reddening"] = {"spearman": float(spearmanr(o["E"], o["W"])[0])}
    for s, kind in SOURCES.items():
        r = d[(d["source_id"] == s) & (d["kind"] == kind)].iloc[0]
        q = o[(o["E"] - r["E"]).abs() < 0.12]
        out["first_index_against_reddening"][str(s)] = {"ordinary_sources_of_similar_reddening": len(q), "median_W": float(q["W"].median()), "as_high": int((q["W"] >= r["W"]).sum())}
    (TABLE_DIR / "phase21_second_water_band.json").write_text(json.dumps(out, indent=1))
    for n, r in out["references"].items():
        print(f"{n} (N={r['n']}): late-type {np.round(r['index_late_type_p16_p50_p84'], 2)}, ordinary {np.round(r['index_ordinary_p16_p50_p84'], 2)}")
        for s, q in r["sources"].items():
            print(f"   #{s}: W {q['W']:.2f}, second index {q['second_index']:+.2f} +- {q['second_index_error']:.2f}; ordinary sources at or above {q['share_of_ordinary_at_or_above']:.2f}; as high in both {q['ordinary_as_high_in_both']}; probability {q['probability_late_type']:.2f}")
    print("first index against reddening:", out["first_index_against_reddening"])


if __name__ == "__main__":
    main()
