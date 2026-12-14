#!/usr/bin/env python3
"""Phase 5a: Fetch authoritative Orion M42 literature catalogs from Harvard CfA VizieR & SIMBAD mirrors via curl.
Caches raw TSV/CSV and parsed Parquet files in $ROMAN_ORION_ARCHIVE/Derived/literature/.
"""
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from config import DERIVED_DIR, FOOTPRINT_BBOX, TABLE_DIR, ensure_dirs

LIT_DIR = DERIVED_DIR / "literature"

# Center of our 3x2 Orion M42 core grid (13.39' x 9.00' -> radius 10.5' covers 100% of corners with margin!)
RA_CEN = 83.8135
DEC_CEN = -5.4100
RADIUS_ARCMIN = 10.5

VIZIER_MIRROR = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
SIMBAD_MIRROR = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"

# Authoritative Orion Nebula / Trapezium / Substellar / Proplyd / X-ray catalogs
VIZIER_CATALOGS = [
    ("luhman24_nircam", "J/AJ/168/230", "Luhman (2024) JWST/NIRCam ONC Substellar Candidates & JuMBO Evaluation"),
    ("luhman24_nirspec", "J/ApJ/975/162", "Luhman et al. (2024) JWST/NIRSpec ONC Brown Dwarfs & Proplyds"),
    ("drass16_hawki", "J/MNRAS/461/1734", "Drass et al. (2016) VLT/HAWKI Deep ONC Substellar / PMO Survey"),
    ("vision16_vista", "J/A+A/587/A153", "Meingast et al. (2016) VISION VISTA JHKs & Star/Galaxy Catalog"),
    ("coup05_xray", "J/ApJS/160/319", "Getman et al. (2005) COUP Chandra Orion Ultradeep X-ray Project"),
    ("ricci08_proplyds", "J/AJ/136/2136", "Ricci et al. (2008) HST/ACS Atlas of Proplyds in Orion"),
    ("robberto13_hst", "J/ApJS/207/10", "Robberto et al. (2013) HST Treasury Program on the ONC"),
    ("megeath12_spitzer", "J/AJ/144/192", "Megeath et al. (2012) Spitzer Orion A/B Dusty YSOs"),
    ("muench02_mlla", "J/ApJ/573/366", "Muench et al. (2002) MLLA Deep Trapezium NIR Census"),
    ("hc00_keck", "J/ApJ/540/236", "Hillenbrand & Carpenter (2000) HC2000 Keck HK Substellar Survey"),
]


def parse_vizier_asu_tsv(raw_text: str) -> dict[str, pd.DataFrame]:
    """Parse a multi-table VizieR ASU-TSV response into {table_id: DataFrame}."""
    tables = {}
    current_name = None
    lines = raw_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^#RESOURCE=.*$|^#Table\s+(\S+)", line)
        if line.startswith("#Table "):
            current_name = line.split()[1].strip()
        # Data block starts at first non-comment line after #Column headers
        if line and not line.startswith("#"):
            # Header line, followed by units line, followed by dashes line, followed by data until blank or #
            if i + 2 < len(lines) and set(lines[i + 2].replace("\t", "").replace(" ", "")) <= {"-"}:
                cols = [c.strip() for c in line.split("\t")]
                # Deduplicate any repeated column names
                seen = {}
                uniq_cols = []
                for c in cols:
                    if c in seen:
                        seen[c] += 1
                        uniq_cols.append(f"{c}_{seen[c]}")
                    else:
                        seen[c] = 0
                        uniq_cols.append(c)
                data_lines = []
                j = i + 3
                while j < len(lines) and lines[j].strip() and not lines[j].startswith("#"):
                    data_lines.append(lines[j])
                    j += 1
                if data_lines:
                    tsv_block = "\t".join(uniq_cols) + "\n" + "\n".join(data_lines)
                    try:
                        df = pd.read_csv(io.StringIO(tsv_block), sep="\t", dtype=str, on_bad_lines="skip")
                        # Strip whitespace
                        for c in df.columns:
                            df[c] = df[c].str.strip()
                        # Parse numeric _RAJ2000 and _DEJ2000 if present
                        if "_RAJ2000" in df.columns and "_DEJ2000" in df.columns:
                            df["ra_deg"] = pd.to_numeric(df["_RAJ2000"], errors="coerce")
                            df["dec_deg"] = pd.to_numeric(df["_DEJ2000"], errors="coerce")
                            df = df[df["ra_deg"].notna() & df["dec_deg"].notna()].reset_index(drop=True)
                        tkey = current_name or f"table_{len(tables)+1}"
                        tables[tkey] = df
                    except Exception as exc:
                        print(f"    [warn] Failed parsing table {current_name}: {exc}")
                i = j
                continue
        i += 1
    return tables


def fetch_vizier_catalog(key: str, source_id: str, desc: str) -> dict:
    raw_path = LIT_DIR / f"{key}.tsv"
    if raw_path.exists() and raw_path.stat().st_size > 200:
        raw_text = raw_path.read_text(errors="replace")
        cached = True
    else:
        url = (
            f"{VIZIER_MIRROR}?-source={source_id}"
            f"&-c={RA_CEN:.4f}+{DEC_CEN:.4f}&-c.rm={RADIUS_ARCMIN:.1f}"
            f"&-out.all=1&-out.add=_RAJ2000,_DEJ2000&-out.max=50000"
        )
        part = raw_path.with_suffix(".tsv.part")
        cmd = ["curl", "-fsSL", "--retry", "3", "--max-time", "45", "-o", str(part), url]
        subprocess.run(cmd, check=True)
        part.rename(raw_path)
        raw_text = raw_path.read_text(errors="replace")
        cached = False

    tables = parse_vizier_asu_tsv(raw_text)
    info = {"key": key, "source_id": source_id, "desc": desc, "cached": cached, "tables": {}}
    for tname, df in tables.items():
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", tname).strip("_")
        pq_path = LIT_DIR / f"{key}__{safe}.parquet"
        df.to_parquet(pq_path, index=False)
        info["tables"][tname] = {
            "n_rows": int(len(df)),
            "parquet": pq_path.name,
            "columns": list(df.columns)[:20],
        }
        print(f"  [{key}] {tname:<28} -> {len(df):5d} rows | cols={list(df.columns)[:10]}")
    if not tables:
        print(f"  [{key}] {source_id} -> 0 tables parsed (raw size={len(raw_text)} bytes)")
    return info


def fetch_simbad() -> dict:
    out_csv = LIT_DIR / "simbad_orion_core.csv"
    if out_csv.exists() and out_csv.stat().st_size > 200:
        print("  [simbad] Using cached simbad_orion_core.csv")
    else:
        adql = (
            "SELECT main_id, ra, dec, otype, otype_txt, sp_type, flux_v, flux_j, flux_h, flux_k, "
            "pmra, pmdec, plx_value "
            "FROM basic "
            "LEFT OUTER JOIN allfluxes ON basic.oid = allfluxes.oidref "
            f"WHERE ra BETWEEN {FOOTPRINT_BBOX['ra_min']} AND {FOOTPRINT_BBOX['ra_max']} "
            f"AND dec BETWEEN {FOOTPRINT_BBOX['dec_min']} AND {FOOTPRINT_BBOX['dec_max']}"
        )
        part = out_csv.with_suffix(".csv.part")
        cmd = [
            "curl", "-fsSL", "--retry", "3", "--max-time", "45",
            "-d", "REQUEST=doQuery",
            "-d", "LANG=ADQL",
            "-d", "FORMAT=csv",
            "--data-urlencode", f"QUERY={adql}",
            "-o", str(part),
            SIMBAD_MIRROR,
        ]
        try:
            subprocess.run(cmd, check=True)
            part.rename(out_csv)
        except Exception as exc:
            print(f"  [simbad] CfA SIMBAD TAP failed ({exc}); trying basic query without allfluxes join...")
            adql2 = (
                "SELECT main_id, ra, dec, otype, sp_type, pmra, pmdec, plx_value "
                "FROM basic "
                f"WHERE ra BETWEEN {FOOTPRINT_BBOX['ra_min']} AND {FOOTPRINT_BBOX['ra_max']} "
                f"AND dec BETWEEN {FOOTPRINT_BBOX['dec_min']} AND {FOOTPRINT_BBOX['dec_max']}"
            )
            cmd2 = [
                "curl", "-fsSL", "--retry", "3", "--max-time", "45",
                "-d", "REQUEST=doQuery",
                "-d", "LANG=ADQL",
                "-d", "FORMAT=csv",
                "--data-urlencode", f"QUERY={adql2}",
                "-o", str(part),
                SIMBAD_MIRROR,
            ]
            subprocess.run(cmd2, check=True)
            part.rename(out_csv)

    df = pd.read_csv(out_csv)
    df.to_parquet(LIT_DIR / "simbad_orion_core.parquet", index=False)
    top_types = df["otype"].value_counts().head(10).to_dict() if "otype" in df.columns else {}
    print(f"  [simbad] SIMBAD Orion M42 core -> {len(df):5d} objects | top otypes={top_types}")
    return {"n_rows": int(len(df)), "columns": list(df.columns), "top_otypes": top_types}


def main() -> None:
    ensure_dirs()
    LIT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Phase 5a] Fetching Orion M42 literature catalogs (RA={RA_CEN}, Dec={DEC_CEN}, r={RADIUS_ARCMIN}')...")
    manifest = {"vizier": [], "simbad": None}
    for key, src, desc in VIZIER_CATALOGS:
        try:
            manifest["vizier"].append(fetch_vizier_catalog(key, src, desc))
        except Exception as exc:
            print(f"  [ERROR] {key} ({src}): {exc}")
    try:
        manifest["simbad"] = fetch_simbad()
    except Exception as exc:
        print(f"  [ERROR] SIMBAD CfA: {exc}")

    out_json = TABLE_DIR / "phase5_literature_inventory.json"
    out_json.write_text(json.dumps(manifest, indent=2))
    print(f"\n[Phase 5a DONE] Saved literature inventory to {out_json}")


if __name__ == "__main__":
    main()
