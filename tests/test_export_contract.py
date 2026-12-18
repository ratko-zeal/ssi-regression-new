"""Data contract tests for scripts/export_site_data.py (spec §2.5).

The CSVs are re-read here with the standard csv module, independently of the export's pandas
code, and every JSON value is checked against its CSV cell.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_site_data as ex  # noqa: E402

DATA = ROOT / "streamlit_app" / "data"
GOLDEN = ROOT / "tests" / "golden"
TOL = 1e-9


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        rows = list(r)
        return list(r.fieldnames or []), rows


def std(h: str) -> str:
    u = h.upper().strip()
    return u if u in ("COUNTRY", "REGION", "INDICATOR", "DOMAIN") else h


def by_country(rows, headers):
    key = next(h for h in headers if std(h) == "COUNTRY")
    return {r[key]: r for r in rows}


def cell(v: str | None):
    if v is None or v.strip() == "":
        return None
    return float(v)


def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL


@pytest.fixture(scope="module")
def committed():
    return (json.loads((ROOT / ex.INDEX_OUT).read_text(encoding="utf-8")),
            json.loads((ROOT / ex.GROUNDING_OUT).read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def corrections():
    _, rows = read_csv(ROOT / "data" / "corrections.csv")
    region = {r["COUNTRY"]: r["VALUE"] for r in rows if r["FIELD"] == "REGION"}
    rename = {r["COUNTRY"]: r["VALUE"] for r in rows if r["FIELD"] == "COUNTRY"}
    return region, rename


def test_committed_matches_fresh_export(committed):
    index, grounding, _ = ex.export()
    assert ex.strip_volatile(committed[0]) == ex.strip_volatile(index)
    assert ex.strip_volatile(committed[1]) == ex.strip_volatile(grounding)


def test_every_value_matches_its_csv_cell(committed, corrections):
    index, _ = committed
    region_fix, rename = corrections
    back = {v: k for k, v in rename.items()}          # published name -> source name

    fh, frows = read_csv(DATA / "final_scores.csv")
    ih, irows = read_csv(DATA / "indicator_scores.csv")
    rh, rrows = read_csv(DATA / "country_regions.csv")
    nh, nrows = read_csv(DATA / "Input_scores.csv")
    _, iso_rows = read_csv(ROOT / "data" / "country_iso3.csv")
    iso = {r["COUNTRY"]: r["ISO3"].strip() or None for r in iso_rows}
    ind = by_country(irows, ih)
    reg = by_country(rrows, rh)
    inp = by_country(nrows, nh)
    reg_col = next(h for h in rh if std(h) == "REGION")
    country_col = next(h for h in fh if std(h) == "COUNTRY")

    # D3 / D7 column choice
    score_col = next(c for c in ex.SCORE_CANDIDATES if c in fh)
    assert index["meta"]["score_column"] == score_col
    lower = {h.lower(): h for h in nh}
    hg_col = next(lower[c.lower()] for c in ex.HG_CANDIDATES if c.lower() in lower)
    assert index["meta"]["hg_column"] == hg_col

    # row count and order: one entry per final_scores row, file order
    assert len(index["countries"]) == len(frows)
    domain_cols = [h for h in fh if h.startswith("DOMAIN_SCORE__")]
    assert index["radar_domains"] == [h[len("DOMAIN_SCORE__"):] for h in domain_cols]
    ind_cols = [h for h in ih if std(h) != "COUNTRY"]

    for c, fr in zip(index["countries"], frows):
        src = fr[country_col]
        assert back.get(c["name"], c["name"]) == src
        assert c["name"] == rename.get(src, src)
        assert c["iso3"] == iso[src]
        live_region = (reg.get(src) or {}).get(reg_col) or None
        assert c["region"] == (region_fix[src] or None if src in region_fix else live_region), src
        assert same(c["score"], cell(fr[score_col])), src
        # D4 tiers
        s = c["score"]
        tier = "Nascent" if s is None else "Mature" if s >= 55 else "Advancing" if s > 20 else "Nascent"
        assert c["maturity"] == tier, src
        assert list(c["domain_scores"]) == index["radar_domains"]
        for d in domain_cols:
            assert same(c["domain_scores"][d[len("DOMAIN_SCORE__"):]], cell(fr[d])), (src, d)
        assert same(c["hg_companies"], cell((inp.get(src) or {}).get(hg_col))), src
        ir = ind.get(src)
        if ir is None:
            assert c["indicators"] == {}
        else:
            assert list(c["indicators"]) == ind_cols
            for col in ind_cols:
                assert same(c["indicators"][col], cell(ir[col])), (src, col)

    # F2: distinct non-empty regions, A→Z
    assert index["regions"] == sorted({c["region"] for c in index["countries"] if c["region"]})


def test_tab_domains_follow_d9(committed):
    index, _ = committed
    dh, drows = read_csv(DATA / "domains.csv")
    ih, _ = read_csv(DATA / "indicator_scores.csv")
    dcol = next(h for h in dh if std(h) == "DOMAIN")
    icol = next(h for h in dh if std(h) == "INDICATOR")
    expected = []
    for d in sorted({r[dcol] for r in drows if r[dcol]}):
        seen = []
        for r in drows:
            if r[dcol] == d and r[icol] not in seen:
                seen.append(r[icol])
        expected.append({"name": d, "indicators": [i for i in seen if i in ih]})
    assert index["tab_domains"] == expected


def test_corrections_are_the_ruled_ones(committed):
    """PC2 and PC3, and nothing else: the only rows that differ from the live data."""
    index, _ = committed
    live, _, _ = ex.export(apply_corrections=False)
    diffs = [(a["name"], b["name"], a["region"], b["region"])
             for a, b in zip(live["countries"], index["countries"]) if a != b]
    assert diffs == [("Republic of the Congo", "Democratic Republic of the Congo", None, "Africa")]


def test_iso3_ruled_codes(committed):
    index, _ = committed
    iso = {c["name"]: c["iso3"] for c in index["countries"]}
    assert iso["Congo"] == "COG"
    assert iso["Democratic Republic of the Congo"] == "COD"
    assert iso["Kosovo"] is None
    codes = [v for v in iso.values() if v]
    assert len(codes) == len(set(codes))


def test_grounding_matches_golden_blocks():
    """§2.4: each country block byte for byte, on the live (uncorrected) data."""
    _, grounding, _ = ex.export(apply_corrections=False)
    blocks = {c["name"]: c["block"] for c in grounding["countries"]}
    fixture = json.loads((GOLDEN / "assistant_grounding.json").read_text(encoding="utf-8"))
    checked = 0
    for case in fixture["cases"]:
        for name in case["mentioned_countries"]:
            assert blocks[name] == case["country_blocks"][name], name
            checked += 1
        if case["mentioned_countries"]:
            assert grounding["header"] == case["header"]
    assert checked >= 6


def test_grounding_order_is_final_scores_order(committed):
    index, grounding = committed
    assert [c["name"] for c in grounding["countries"]] == [c["name"] for c in index["countries"]]


# --- export failures (D10, §2.5) -----------------------------------------------------------
@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    data = tmp_path / "data"
    shutil.copytree(DATA, data, ignore=shutil.ignore_patterns("app"))
    shutil.copy(ROOT / "data" / "country_iso3.csv", tmp_path / "country_iso3.csv")
    shutil.copy(ROOT / "data" / "corrections.csv", tmp_path / "corrections.csv")
    monkeypatch.setattr(ex, "DATA_DIR", data)
    monkeypatch.setattr(ex, "ISO3_FILE", tmp_path / "country_iso3.csv")
    monkeypatch.setattr(ex, "CORRECTIONS_FILE", tmp_path / "corrections.csv")
    monkeypatch.setattr(ex, "source_commit", lambda: None)
    return tmp_path


def rewrite(path: Path, fn):
    text = path.read_text(encoding="utf-8")
    path.write_text(fn(text), encoding="utf-8")


def test_fails_on_missing_iso3_row(sandbox):
    rewrite(sandbox / "country_iso3.csv", lambda t: "\n".join(l for l in t.split("\n") if not l.startswith("Kenya,")))
    with pytest.raises(ex.ExportError, match="Kenya"):
        ex.export()


def test_fails_on_duplicate_country(sandbox):
    p = sandbox / "data" / "final_scores.csv"
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(ex.ExportError, match="duplicate"):
        ex.export()


def test_fails_without_score_column(sandbox):
    rewrite(sandbox / "data" / "final_scores.csv", lambda t: t.replace("Final_Score_0_100", "Something_Else", 1))
    with pytest.raises(ex.ExportError, match="score"):
        ex.export()


@pytest.mark.parametrize("name", ["final_scores.csv", "indicator_scores.csv"])
def test_fails_without_required_file(sandbox, name):
    (sandbox / "data" / name).unlink()
    with pytest.raises(ex.ExportError, match="must both be present"):
        ex.export()


def test_fails_without_country_column(sandbox):
    rewrite(sandbox / "data" / "final_scores.csv", lambda t: t.replace("COUNTRY", "NATION", 1))
    with pytest.raises(ex.ExportError, match="COUNTRY"):
        ex.export()


def test_refreshed_csv_flows_through(sandbox):
    """A value filled later turns null into a number, with no code change (§2.1)."""
    index, _, _ = ex.export()
    target = next(c for c in index["countries"] if c["hg_companies"] is None)
    p = sandbox / "data" / "Input_scores.csv"
    rows = list(csv.reader(p.open(newline="", encoding="utf-8")))
    col = rows[0].index(index["meta"]["hg_column"])
    for r in rows[1:]:
        if r[0] == target["name"]:
            r[col] = "7"
    with p.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    index2, _, _ = ex.export()
    assert next(c for c in index2["countries"] if c["name"] == target["name"])["hg_companies"] == 7.0


def test_drift_check_fails_on_changed_json(sandbox, tmp_path):
    out = tmp_path / "out"
    assert ex.main(["--out-dir", str(out)]) == 0
    assert ex.main(["--check", "--out-dir", str(out)]) == 0
    p = out / ex.INDEX_OUT
    d = json.loads(p.read_text(encoding="utf-8"))
    d["countries"][0]["score"] += 0.001
    p.write_text(json.dumps(d), encoding="utf-8")
    assert ex.main(["--check", "--out-dir", str(out)]) == 1
