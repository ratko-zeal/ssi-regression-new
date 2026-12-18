#!/usr/bin/env python3
"""Export the Seedstars Index CSVs to the JSON the static site and the assistant read.

Spec: docs/site-parity-spec.md §2 (data contract) and §3.2 (grounding text).

Reads (never writes) streamlit_app/data/*.csv, plus two hand-maintained data files outside the
live app's folder:

    data/country_iso3.csv   COUNTRY,ISO3          ISO-3 per source country name (PC1); empty = not drawn
    data/corrections.csv    COUNTRY,FIELD,VALUE   ruled corrections (PC2, PC3), keyed on the source name;
                                                  FIELD is REGION or COUNTRY (rename)

Writes:
    site/public/data/index.json            the front end's only data (§2.3)
    api/data/grounding.json                the assistant's only data (§2.4)
    tests/fixtures/index_uncorrected.json  index.json without the corrections, for the
                                           front-end golden-fixture test

Usage:
    python scripts/export_site_data.py                       # write both files
    python scripts/export_site_data.py --check               # exit 1 if the committed files differ

Nothing in here names a country, region, domain or indicator: they all come from the files.
The only names fixed in code are the ones the live code fixes (spec §2.1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "streamlit_app" / "data"
ISO3_FILE = ROOT / "data" / "country_iso3.csv"
CORRECTIONS_FILE = ROOT / "data" / "corrections.csv"
INDEX_OUT = Path("site/public/data/index.json")
GROUNDING_OUT = Path("api/data/grounding.json")
# The same export without data/corrections.csv: the live data, which the golden fixtures
# (tests/golden/, generated from the live app) describe. Only the front-end golden test reads it.
UNCORRECTED_OUT = Path("tests/fixtures/index_uncorrected.json")
SCHEMA_VERSION = 1

# Names the live code fixes (Home.py:13-21, 102-109, 337). Nothing else is named in code.
COL_COUNTRY, COL_REGION, COL_INDICATOR, COL_DOMAIN = "COUNTRY", "REGION", "INDICATOR", "DOMAIN"
SCORE_CANDIDATES = ["Final_Score_0_100", "Final_Blended_0_100", "Final_Log_0_100",
                    "Final_PerCap_0_100", "Final_DomainAvg_0_100"]
HG_CANDIDATES = ["# of High Growth Companies", "High Growth Companies", "HG_COMPANIES", "seed"]
DOMAIN_PREFIX = "DOMAIN_SCORE__"
MATURE_MIN, ADVANCING_ABOVE = 55, 20          # D4
INPUT_FILES = ["final_scores.csv", "indicator_scores.csv", "country_regions.csv",
               "domains.csv", "Input_scores.csv"]
GROUNDING_HEADER = ("\n\n[DATA DUMP]\n"
                    "Here is the internal data for the mentioned countries. "
                    "Use this as your primary source of truth:\n")


class ExportError(Exception):
    """A D10 / §2.5 failure: the export stops and the site never sees bad data."""


# --- loading (D1, D2, D3, D7) -----------------------------------------------------------
def standardize_columns(df: pd.DataFrame | None) -> None:
    """D1: COUNTRY/REGION/INDICATOR/DOMAIN matched case-insensitively, spaces trimmed."""
    if df is None:
        return
    rename = {c: c.upper().strip() for c in df.columns
              if c.upper().strip() in (COL_COUNTRY, COL_REGION, COL_INDICATOR, COL_DOMAIN)}
    if rename:
        df.columns = [rename.get(c, c) for c in df.columns]


def read_optional(name: str) -> pd.DataFrame | None:
    path = DATA_DIR / name
    return pd.read_csv(path) if path.exists() else None


def find_hg_col(df: pd.DataFrame | None) -> str | None:
    if df is None:
        return None
    lower = {c.lower(): c for c in df.columns}
    return next((lower[c.lower()] for c in HG_CANDIDATES if c.lower() in lower), None)


def maturity(score) -> str:
    """D4. A missing score falls through to Nascent, as live."""
    if score is not None and not (isinstance(score, float) and math.isnan(score)):
        if score >= MATURE_MIN:
            return "Mature"
        if score > ADVANCING_ABOVE:
            return "Advancing"
    return "Nascent"


def num(x):
    """Full-precision float for JSON; NaN/None -> None."""
    if x is None:
        return None
    f = float(x)
    return None if math.isnan(f) else f


def check_unique(df: pd.DataFrame, file: str) -> None:
    dup = df[COL_COUNTRY][df[COL_COUNTRY].duplicated()].tolist()
    if dup:
        raise ExportError(f"{file}: duplicate country {dup}")


def load_corrections() -> pd.DataFrame:
    if not CORRECTIONS_FILE.exists():
        return pd.DataFrame(columns=["COUNTRY", "FIELD", "VALUE"])
    corr = pd.read_csv(CORRECTIONS_FILE, dtype=str, keep_default_na=False)
    bad = sorted(set(corr["FIELD"]) - {"REGION", "COUNTRY"})
    if bad:
        raise ExportError(f"{CORRECTIONS_FILE.name}: unknown FIELD {bad} (REGION or COUNTRY)")
    return corr


def load(apply_corrections: bool, notes: list[str]):
    final_df = read_optional("final_scores.csv")
    ind_df = read_optional("indicator_scores.csv")
    reg_df = read_optional("country_regions.csv")
    dom_map = read_optional("domains.csv")
    input_df = read_optional("Input_scores.csv")
    for df in (final_df, ind_df, reg_df, dom_map, input_df):
        standardize_columns(df)

    if final_df is None or ind_df is None:
        raise ExportError("final_scores.csv and indicator_scores.csv must both be present")
    if COL_COUNTRY not in final_df.columns:
        raise ExportError("final_scores.csv has no COUNTRY column")
    if COL_COUNTRY not in ind_df.columns:
        raise ExportError("indicator_scores.csv has no COUNTRY column")
    score_col = next((c for c in SCORE_CANDIDATES if c in final_df.columns), None)
    if score_col is None:
        raise ExportError(f"final_scores.csv has none of the score columns {SCORE_CANDIDATES}")
    check_unique(final_df, "final_scores.csv")
    check_unique(ind_df, "indicator_scores.csv")

    # D2: region by left join; D2.2: no usable regions file -> "Global" for everyone.
    if reg_df is not None and COL_COUNTRY in reg_df.columns and COL_REGION in reg_df.columns:
        check_unique(reg_df, "country_regions.csv")
        final_df = final_df.merge(reg_df[[COL_COUNTRY, COL_REGION]], on=COL_COUNTRY, how="left")
    else:
        final_df[COL_REGION] = "Global"
        notes.append("country_regions.csv absent or without COUNTRY/REGION: every country gets region Global")

    # PC1: ISO-3 by source name. A country with no row fails the export.
    iso = pd.read_csv(ISO3_FILE, dtype=str, keep_default_na=False)
    iso_map = dict(zip(iso["COUNTRY"], iso["ISO3"].str.strip()))
    missing = [c for c in final_df[COL_COUNTRY] if c not in iso_map]
    if missing:
        raise ExportError(f"data/{ISO3_FILE.name} has no row for {missing}: add one "
                          "(an empty ISO3 means 'not drawn on the map')")
    final_df["ISO3"] = [iso_map[c] or None for c in final_df[COL_COUNTRY]]

    # D7: high-growth column, final_scores first, then Input_scores.
    hg_col = find_hg_col(final_df)
    hg_from_input = False
    if hg_col is None:
        hg_col = find_hg_col(input_df)
        hg_from_input = hg_col is not None
    if hg_from_input:
        check_unique(input_df, "Input_scores.csv")
        final_df = final_df.merge(input_df[[COL_COUNTRY, hg_col]].rename(columns={hg_col: "__HG__"}),
                                  on=COL_COUNTRY, how="left")
    elif hg_col is not None:
        final_df["__HG__"] = final_df[hg_col]

    # PC2 / PC3: ruled corrections, keyed on the source name. Applied to the country table
    # and the indicator table, so every chart and the assistant see the corrected row.
    if apply_corrections:
        corr = load_corrections()
        for _, c in corr[corr["FIELD"] == "REGION"].iterrows():
            hit = final_df[COL_COUNTRY] == c["COUNTRY"]
            if not hit.any():
                notes.append(f"correction not applied (no such country): {c['COUNTRY']} REGION")
                continue
            final_df.loc[hit, COL_REGION] = c["VALUE"] or None
        for _, c in corr[corr["FIELD"] == "COUNTRY"].iterrows():
            hit = final_df[COL_COUNTRY] == c["COUNTRY"]
            if not hit.any():
                notes.append(f"correction not applied (no such country): {c['COUNTRY']} COUNTRY")
                continue
            final_df.loc[hit, COL_COUNTRY] = c["VALUE"]
            ind_df.loc[ind_df[COL_COUNTRY] == c["COUNTRY"], COL_COUNTRY] = c["VALUE"]
        check_unique(final_df, "final_scores.csv after corrections")

    final_df["Maturity"] = [maturity(s) for s in final_df[score_col]]
    return final_df, ind_df, dom_map, score_col, (hg_col if hg_col is not None else None)


# --- index.json (§2.3) ------------------------------------------------------------------
def region_value(v):
    """A text cell: blank or missing -> None (used for REGION and ISO3)."""
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or str(v) == "" else v


def tab_domains(dom_map, ind_df):
    """D9: domains A→Z; indicators in file order, de-duplicated, present in indicator_scores."""
    if dom_map is None or COL_DOMAIN not in dom_map.columns or COL_INDICATOR not in dom_map.columns:
        return []
    out = []
    for d in sorted(dom_map[COL_DOMAIN].dropna().unique().tolist()):
        inds = dom_map.loc[dom_map[COL_DOMAIN] == d, COL_INDICATOR].unique().tolist()
        out.append({"name": d, "indicators": [i for i in inds if i in ind_df.columns]})
    return out


def build_index(final_df, ind_df, dom_map, score_col, hg_col):
    domain_cols = [c for c in final_df.columns if c.startswith(DOMAIN_PREFIX)]
    ind_cols = [c for c in ind_df.columns if c != COL_COUNTRY]
    ind_rows = {r[COL_COUNTRY]: r for _, r in ind_df.iterrows()}
    countries = []
    for _, r in final_df.iterrows():
        ir = ind_rows.get(r[COL_COUNTRY])
        countries.append({
            "name": r[COL_COUNTRY],
            "iso3": region_value(r["ISO3"]),
            "region": region_value(r[COL_REGION]),
            "score": num(r[score_col]),
            "maturity": r["Maturity"],
            "domain_scores": {c[len(DOMAIN_PREFIX):]: num(r[c]) for c in domain_cols},
            "hg_companies": num(r["__HG__"]) if hg_col is not None else None,
            "indicators": {} if ir is None else {c: num(ir[c]) for c in ind_cols},
        })
    regions = sorted({c["region"] for c in countries if c["region"] is not None})
    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "source_commit": None,          # filled in by main()
            "generated_at": None,
            "inputs_sha256": {},
            "score_column": score_col,
            "hg_column": hg_col,
            "maturity": {"mature_min": MATURE_MIN, "advancing_above": ADVANCING_ABOVE},
        },
        "regions": regions,
        "radar_domains": [c[len(DOMAIN_PREFIX):] for c in domain_cols],
        "tab_domains": tab_domains(dom_map, ind_df),
        "countries": countries,
    }


# --- grounding.json (§2.4, ai_helper.py:103-132 byte for byte) ---------------------------
def grounding_block(country, final_df, ind_df, dom_map, score_col):
    row = final_df[final_df[COL_COUNTRY] == country]
    if row.empty:
        return None
    text = f"\n--- {country.upper()} ---\n"
    fs = row.iloc[0]
    text += f"- Overall Score: {fs[score_col]:.1f}/100\n"
    text += f"- Maturity Level: {fs['Maturity']}\n"
    domain_cols = [c for c in final_df.columns if c.startswith(DOMAIN_PREFIX)]
    domain_scores = fs[domain_cols].astype(float).sort_values(ascending=True)
    text += "- Domain Scores (0-100, lower is a bigger opportunity for improvement):\n"
    for domain, score in domain_scores.items():
        text += f"  - {domain.replace(DOMAIN_PREFIX, '').replace('_', ' ')}: {score:.1f}\n"
    if not domain_scores.empty and dom_map is not None:
        weakest = domain_scores.index[0].replace(DOMAIN_PREFIX, "")
        domain_indicators = dom_map[dom_map[COL_DOMAIN] == weakest][COL_INDICATOR].tolist()
        cind = ind_df[ind_df[COL_COUNTRY] == country]
        if not cind.empty and domain_indicators:
            available = [i for i in domain_indicators if i in cind.columns]
            scores = cind[available].T.iloc[:, 0].astype(float)
            low = scores.sort_values(ascending=True).head(3)
            if not low.empty:
                text += f"- Key Improvement Opportunities within '{weakest.replace('_', ' ')}':\n"
                for indicator, score in low.items():
                    text += f"  - {indicator}: {score:.1f}\n"
    return text


def build_grounding(final_df, ind_df, dom_map, score_col):
    out = []
    for c in final_df[COL_COUNTRY].tolist():
        block = grounding_block(c, final_df, ind_df, dom_map, score_col)
        if block is not None:
            out.append({"name": c, "block": block})
    return {"schema_version": SCHEMA_VERSION, "source_commit": None,
            "header": GROUNDING_HEADER, "countries": out}


# --- facts printed on every run (§2.5, never a failure) --------------------------------
def facts(index, dom_map, ind_df) -> list[str]:
    lines = []
    no_region = [c["name"] for c in index["countries"] if c["region"] is None]
    no_ind = [c["name"] for c in index["countries"] if not c["indicators"]]
    no_iso = [c["name"] for c in index["countries"] if c["iso3"] is None]
    lines.append(f"countries: {len(index['countries'])}, regions: {len(index['regions'])}")
    lines.append(f"countries with no region: {no_region or 'none'}")
    lines.append(f"countries with no indicator row: {no_ind or 'none'}")
    lines.append(f"countries not drawn on the map (empty ISO3): {no_iso or 'none'}")
    if dom_map is not None and COL_INDICATOR in dom_map.columns:
        miss = [i for i in dom_map[COL_INDICATOR].dropna().unique() if i not in ind_df.columns]
        lines.append(f"domains.csv indicators missing from indicator_scores.csv: {miss or 'none'}")
    nulls = {"score": 0, "hg_companies": 0, "domain_scores": 0, "indicators": 0}
    for c in index["countries"]:
        nulls["score"] += c["score"] is None
        nulls["hg_companies"] += c["hg_companies"] is None
        nulls["domain_scores"] += sum(v is None for v in c["domain_scores"].values())
        nulls["indicators"] += sum(v is None for v in c["indicators"].values())
    lines.append(f"null values per field: {nulls}")
    return lines


# --- output -------------------------------------------------------------------------------
def dump(obj) -> str:
    """Indented JSON, except that each entry of a top-level "countries" list sits on one line:
    a data refresh then shows as one changed line per changed country, and the file stays small."""
    def enc(o, **kw):
        return json.dumps(o, ensure_ascii=False, allow_nan=False, **kw)
    parts = []
    for k, v in obj.items():
        if k == "countries" and isinstance(v, list):
            body = ",\n".join("  " + enc(c, separators=(",", ":")) for c in v)
            parts.append(f" {enc(k)}: [\n{body}\n ]")
        else:
            parts.append(f" {enc(k)}: " + enc(v, indent=1).replace("\n", "\n "))
    return "{\n" + ",\n".join(parts) + "\n}\n"


def source_commit() -> str | None:
    paths = [str((DATA_DIR / f).relative_to(ROOT)) for f in INPUT_FILES]
    paths += [str(ISO3_FILE.relative_to(ROOT)), str(CORRECTIONS_FILE.relative_to(ROOT))]
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H", "--", *paths], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


# Fields that describe the run, not the data: the drift check ignores them.
# inputs_sha256 is compared, so a changed CSV is always caught.
VOLATILE = (("meta", "generated_at"), ("meta", "source_commit"), ("source_commit",))


def strip_volatile(obj):
    obj = json.loads(json.dumps(obj))
    for path in VOLATILE:
        cur = obj
        for k in path[:-1]:
            cur = cur.get(k, {})
        if isinstance(cur, dict):
            cur.pop(path[-1], None)
    return obj


def export(apply_corrections=True):
    notes: list[str] = []
    final_df, ind_df, dom_map, score_col, hg_col = load(apply_corrections, notes)
    index = build_index(final_df, ind_df, dom_map, score_col, hg_col)
    grounding = build_grounding(final_df, ind_df, dom_map, score_col)
    sha = source_commit()
    index["meta"]["source_commit"] = sha
    index["meta"]["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index["meta"]["inputs_sha256"] = {
        f: hashlib.sha256((DATA_DIR / f).read_bytes()).hexdigest()
        for f in INPUT_FILES if (DATA_DIR / f).exists()}
    for p in (ISO3_FILE, CORRECTIONS_FILE):
        if p.exists() and (p != CORRECTIONS_FILE or apply_corrections):
            index["meta"]["inputs_sha256"][f"data/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    grounding["source_commit"] = sha
    return index, grounding, notes + facts(index, dom_map, ind_df)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if the committed JSON differs from a fresh export")
    ap.add_argument("--out-dir", type=Path, default=ROOT, help="root to write site/… and api/… under")
    args = ap.parse_args(argv)
    try:
        index, grounding, info = export()
        uncorrected, _, _ = export(apply_corrections=False)
    except ExportError as e:
        print(f"export failed: {e}", file=sys.stderr)
        return 2
    for line in info:
        print(line)
    outputs = {INDEX_OUT: index, GROUNDING_OUT: grounding, UNCORRECTED_OUT: uncorrected}
    if args.check:
        drift = []
        for rel, obj in outputs.items():
            path = args.out_dir / rel
            if not path.exists():
                drift.append(f"{rel} (missing)")
                continue
            if strip_volatile(json.loads(path.read_text(encoding="utf-8"))) != strip_volatile(obj):
                drift.append(str(rel))
        if drift:
            print("drift: committed JSON differs from a fresh export: " + ", ".join(drift), file=sys.stderr)
            print("run: python scripts/export_site_data.py, review the diff, commit it", file=sys.stderr)
            return 1
        print("export check: committed JSON matches a fresh export")
        return 0
    for rel, obj in outputs.items():
        path = args.out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump(obj), encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
