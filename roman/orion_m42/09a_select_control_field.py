#!/usr/bin/env python3
"""Select off-cloud control-field skycells of Roman Program 1083 and register them in the science manifest.

Purpose (Valency review W11/C11, internal review CR3): the contamination of the F062-dropout
sample has to be measured on a field that shares the instrument, depth, pipeline version and
Galactic latitude of the Orion core but lies off the molecular ridge.  This script

  1. lists every L3 product of the requested control tiles in s3://stpubdata/roman/public/1083/,
  2. reads the leading bytes of each candidate ``_coadd.asdf`` (HTTP range request) to recover the
     RomanCAL version, the true projection centre and the exposure time,
  3. keeps only RomanCAL >= ``--min-version`` products and picks the largest (fullest-coverage) visit
     per (tile, filter),
  4. appends the chosen L3 (coadd, association, preview) and L4 (source catalogue) products to the
     science manifest in the schema used by ``scripts/download_wfi_manifest.py``.

Why step 2 matters: the public bucket mixes the October 2026 RomanCAL 1.0.2 processing with the
December 2026 RomanCAL 1.2.0 reprocessing.  The two use different skycell index conventions
(x_old = 96 - x_new, y_old = y_new + 4 inside projection cell 083m06), so one tile name can point
at two different pieces of sky depending on the visit.  Object timestamps do not separate them
(all were uploaded on 2026-12-09); only the file header does.

Nothing is downloaded here except the ~0.4 MB header ranges.  Fetch the selected products with

    python3 scripts/download_wfi_manifest.py --target orion --level L3_control --workers 8
    python3 scripts/download_wfi_manifest.py --target orion --level L4_control_cat
"""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_roman_wfi import S3_BASE, fmt_size, list_s3  # noqa: E402
from config import CONTROL_TILES, FILTERS  # noqa: E402

PROGRAM = "1083"
REL_ROOT = "2026-12-07_First_Images/02_Orion_Nebula/Science_Data"
HEADER_BYTES = 400_000
KEY_RE = re.compile(r"r01083_p_(v\d+)_(\d{3}[mp]\d{2}x\d+y\d+)_(f\d{3})_(.+)$")


def version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def read_header(key: str) -> dict:
    """Return processing metadata parsed from the YAML tree at the start of an L3 ASDF file."""
    p = subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-r", f"0-{HEADER_BYTES - 1}", f"{S3_BASE}/{key}"],
        capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"header range request failed for {key}: {p.stderr.decode(errors='replace').strip()}")
    text = p.stdout.decode("latin-1")

    def grab(pattern: str):
        m = re.search(pattern, text)
        return m.group(1) if m else None

    return {
        "version": grab(r"calibration_software_version:\s*([0-9][0-9A-Za-z.+]*)"),
        "ra_center": grab(r"\n\s*ra:\s*([-+0-9.eE]+)"),
        "dec_center": grab(r"\n\s*dec:\s*([-+0-9.eE]+)"),
        "exptime": grab(r"exposure_time:\s*([-+0-9.eE]+)"),
    }


def head_etag(key: str) -> tuple[int, str]:
    p = subprocess.run(["curl", "-fsSIL", "--retry", "5", "--retry-delay", "3", f"{S3_BASE}/{key}"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"HEAD failed for {key}: {p.stderr.strip()}")
    size = int(re.search(r"(?im)^content-length:\s*(\d+)", p.stdout).group(1))
    etag = re.search(r'(?im)^etag:\s*"?([0-9a-f\-]+)"?', p.stdout).group(1)
    return size, etag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", default=",".join(CONTROL_TILES), help="Comma-separated control skycell names")
    ap.add_argument("--min-version", default="1.2.0", help="Minimum RomanCAL version to accept (default: 1.2.0)")
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "manifests" / "wfi_science_catalog.json")
    ap.add_argument("--dry-run", action="store_true", help="Report the selection without touching the manifest")
    args = ap.parse_args()
    tiles = [t.strip() for t in args.tiles.split(",") if t.strip()]
    min_ver = version_tuple(args.min_version)

    print(f"Listing s3://stpubdata/roman/public/{PROGRAM}/L3/ and L4/ ...")
    l3 = list_s3(f"roman/public/{PROGRAM}/L3/")
    l4 = dict(list_s3(f"roman/public/{PROGRAM}/L4/"))
    l3_sizes = dict(l3)

    cands = []
    for key, size in l3:
        m = KEY_RE.search(key.split("/")[-1])
        if m and m.group(2) in tiles and m.group(4) == "coadd.asdf":
            cands.append({"key": key, "visit": m.group(1), "tile": m.group(2), "filter": m.group(3).upper(), "bytes": size})
    print(f"{len(cands)} candidate coadds for {len(tiles)} tiles; reading headers ...")
    with ThreadPoolExecutor(max_workers=12) as ex:
        for c, h in zip(cands, ex.map(read_header, [c["key"] for c in cands])):
            c.update(h)

    stale = [c for c in cands if not c["version"] or version_tuple(c["version"]) < min_ver]
    print(f"Rejected {len(stale)} products older than RomanCAL {args.min_version} "
          f"(versions: {sorted({c['version'] for c in stale})})")

    entries, missing = [], []
    for tile in tiles:
        for filt in FILTERS:
            ok = [c for c in cands if c["tile"] == tile and c["filter"] == filt and c not in stale]
            if not ok:
                missing.append((tile, filt))
                continue
            best = max(ok, key=lambda c: c["bytes"])
            stem = best["key"].split("/")[-1][: -len("_coadd.asdf")]
            wanted = [
                (f"roman/public/{PROGRAM}/L3/{stem}_coadd.asdf", "L3_control", f"L3_Control_Skycells/{filt}"),
                (f"roman/public/{PROGRAM}/L3/{stem}_asn.json", "L3_control", f"L3_Control_Skycells/{filt}"),
                (f"roman/public/{PROGRAM}/L3/{stem}_preview.png", "L3_control", f"L3_Control_Skycells/{filt}"),
                (f"roman/public/{PROGRAM}/L4/{stem}_cat.parquet", "L4_control_cat", f"L4_Control_Catalogs/{filt}"),
            ]
            for key, level, sub in wanted:
                if key not in l3_sizes and key not in l4:
                    raise RuntimeError(f"expected companion product is not on S3: {key}")
                entries.append({
                    "s3_key": key, "url": f"{S3_BASE}/{key}", "rel_path": f"{REL_ROOT}/{sub}/{key.split('/')[-1]}",
                    "target": "orion", "level": level, "filter": filt, "tile": tile,
                    "exptime": float(best["exptime"]) if best["exptime"] else None,
                    "romancal_version": best["version"],
                    "ra_center": float(best["ra_center"]), "dec_center": float(best["dec_center"]),
                })
    if missing:
        raise SystemExit(f"No RomanCAL >= {args.min_version} coadd for: {missing}")

    with ThreadPoolExecutor(max_workers=12) as ex:
        for e, (size, etag) in zip(entries, ex.map(head_etag, [e["s3_key"] for e in entries])):
            e["bytes"], e["etag"] = size, etag

    total = sum(e["bytes"] for e in entries)
    print(f"Selected {len(entries)} files for {len(tiles)} control tiles: {fmt_size(total)}")
    for tile in tiles:
        row = [e for e in entries if e["tile"] == tile and e["s3_key"].endswith("_coadd.asdf")]
        print(f"  {tile}  centre=({row[0]['ra_center']:.4f}, {row[0]['dec_center']:.4f})  "
              + "  ".join(f"{e['filter']}:{e['exptime']:.0f}s" for e in row))
    if args.dry_run:
        return

    data = json.loads(args.manifest.read_text())
    keep = [f for f in data["files"] if f.get("target") != "orion" or f.get("level") not in ("L3_control", "L4_control_cat")]
    data["files"] = keep + entries
    data["total_wfi_files"] = len(data["files"])
    data["total_wfi_bytes"] = sum(int(f["bytes"]) for f in data["files"])
    fmt_of = {".asdf": "ASDF", ".parquet": "Parquet", ".png": "PNG", ".json": "JSON"}
    summary = {k: {"files": 0, "bytes": 0} for k in data.get("format_summary", {})}
    for f in data["files"]:
        s = summary.setdefault(fmt_of[Path(f["rel_path"]).suffix], {"files": 0, "bytes": 0})
        s["files"] += 1
        s["bytes"] += int(f["bytes"])
    data["format_summary"] = summary
    args.manifest.write_text(json.dumps(data, indent=2))
    print(f"Manifest updated: {args.manifest} ({data['total_wfi_files']} files, {fmt_size(data['total_wfi_bytes'])})")


if __name__ == "__main__":
    main()
