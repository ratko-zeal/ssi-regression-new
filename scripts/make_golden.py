#!/usr/bin/env python3
"""Golden fixtures for the Seedstars Index static-site port.

Runs the live pandas logic of `streamlit_app/Home.py` and `streamlit_app/AI/ai_helper.py`
at commit be67446 for the filter states listed in docs/site-parity-spec.md §5, and writes
tests/golden/*.json. A later port (TypeScript front end, export step, assistant endpoint)
is checked against these files.

The logic below is copied from be67446, line for line where possible, with the
Home.py / ai_helper.py line numbers beside each block. Streamlit calls are replaced by
plain values; everything that decides a number, an order, a colour or a category is kept.

Usage:
    python scripts/make_golden.py                 # write tests/golden/*.json
    python scripts/make_golden.py --check         # exit 1 if the committed files differ
    python scripts/make_golden.py --cross-check   # also run the real Home.py headless
                                                  # (needs streamlit + anthropic installed)
                                                  # and compare its Plotly figures with
                                                  # the fixtures

Needs: pandas>=2.0, numpy>=1.24 (as streamlit_app/requirements.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "streamlit_app" / "data"
OUT_DIR = ROOT / "tests" / "golden"
BASELINE_COMMIT = "be67446"
# Home.py:99 uses rename(inplace=True); newer pandas warns about it. Behaviour is unchanged.
warnings.filterwarnings("ignore", message=".*inplace keyword.*")

# --- Home.py:13-21 -------------------------------------------------------------------
COL_COUNTRY = "COUNTRY"
COL_REGION = "REGION"
COL_INDICATOR = "INDICATOR"
COL_DOMAIN = "DOMAIN"
SCORE_CANDIDATES = [
    "Final_Score_0_100", "Final_Blended_0_100", "Final_Log_0_100",
    "Final_PerCap_0_100", "Final_DomainAvg_0_100",
]
# --- Home.py:119 ---------------------------------------------------------------------
COMPARISON_COLORS = ["#054b81", "#FF7433", "#59b0F2", "#29A0B1", "#686868"]
# --- Home.py:187-188, 249, 274, 438-447 ------------------------------------------------
BAR_COLORS = {"Selected": "#ff7433", "Other": "#054b81"}
MATURITY_COLORS = {"Mature": "#ff7433", "Advancing": "#59b0F2", "Nascent": "#0865AC"}
MAP_COLORS = {**MATURITY_COLORS, "Other": "#d4d4d8"}


# --- Home.py:82-99 -------------------------------------------------------------------
def standardize_columns(df):
    if df is None:
        return
    rename_map = {}
    for col in df.columns:
        std_col = col.upper().strip()
        if std_col in [COL_COUNTRY, COL_REGION, COL_INDICATOR, COL_DOMAIN]:
            rename_map[col] = std_col
    if rename_map:
        df.rename(columns=rename_map, inplace=True)


# --- Home.py:102-109 -----------------------------------------------------------------
def try_find_hg_col(df):
    if df is None:
        return None
    candidates = ["# of High Growth Companies", "High Growth Companies", "HG_COMPANIES", "seed"]
    lower_cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_cols:
            return lower_cols[cand.lower()]
    return None


# --- Home.py:67-73 -------------------------------------------------------------------
def assign_maturity(score):
    if score >= 55:
        return "Mature"
    elif score > 20:
        return "Advancing"
    else:
        return "Nascent"


# --- Home.py:24-80 (load_data, without st.error/st.stop) -------------------------------
def load_data():
    paths = {
        "final": DATA_DIR / "final_scores.csv",
        "indicator": DATA_DIR / "indicator_scores.csv",
        "regions": DATA_DIR / "country_regions.csv",
        "domains": DATA_DIR / "domains.csv",
        "input": DATA_DIR / "Input_scores.csv",
    }
    final_df = pd.read_csv(paths["final"]) if paths["final"].exists() else None
    ind_df = pd.read_csv(paths["indicator"]) if paths["indicator"].exists() else None
    reg_df = pd.read_csv(paths["regions"]) if paths["regions"].exists() else None
    dom_map = pd.read_csv(paths["domains"]) if paths["domains"].exists() else None
    input_df = pd.read_csv(paths["input"]) if paths["input"].exists() else None
    for df in [final_df, ind_df, reg_df, dom_map, input_df]:
        standardize_columns(df)
    if final_df is None or ind_df is None:
        sys.exit("final_scores.csv and indicator_scores.csv must be present")
    if reg_df is not None and COL_COUNTRY in reg_df.columns and COL_REGION in reg_df.columns:
        final_df = final_df.merge(reg_df[[COL_COUNTRY, COL_REGION]], on=COL_COUNTRY, how="left")
    else:
        final_df[COL_REGION] = "Global"
    score_to_show = next((c for c in SCORE_CANDIDATES if c in final_df.columns), None)
    if score_to_show is None:
        sys.exit("No final score column found")
    final_df["Maturity"] = final_df[score_to_show].apply(assign_maturity)
    return final_df, ind_df, dom_map, input_df, score_to_show


# --- JSON helpers --------------------------------------------------------------------
def num(x):
    """Float for JSON; NaN/None -> null. Full precision is kept (compare with a tolerance)."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if math.isnan(f) else f


def page_state(final_df, global_on, regions_choice, comparison_countries):
    """Home.py:131-137 and 141-162. Returns selected_regions, df, available, countries."""
    regions_list = sorted(final_df[COL_REGION].dropna().unique().tolist())            # :131
    selected_regions = regions_list if global_on else list(regions_choice)            # :132-135
    df = final_df[final_df[COL_REGION].isin(selected_regions)].copy()                 # :136
    available_countries = sorted(df[COL_COUNTRY].unique().tolist())                   # :137
    # :141-149 pruning: a selection carried over a region change keeps only countries
    # still available, in the order the visitor picked them.
    comparison_countries = [c for c in comparison_countries if c in available_countries]
    return regions_list, selected_regions, df, available_countries, comparison_countries


def leaderboard(df, score_to_show, comparison_countries):
    """Home.py:172-237 (C1) and 243-255 (C2)."""
    rank = df[[COL_COUNTRY, score_to_show, "Maturity"]].dropna().sort_values(
        score_to_show, ascending=False
    ).reset_index(drop=True)                                                          # :172-174
    if rank.empty:
        return {"empty": True, "empty_text": "No countries to display. Adjust filters."}, None
    rank["Highlight"] = np.where(rank[COL_COUNTRY].isin(comparison_countries), "Selected", "Other")
    n = len(rank)
    mature_indices = rank.index[rank["Maturity"] == "Mature"].tolist()                # :198
    advancing_indices = rank.index[rank["Maturity"] == "Advancing"].tolist()          # :199
    last_mature_idx = mature_indices[-1] if mature_indices else -1                    # :201
    last_advancing_idx = advancing_indices[-1] if advancing_indices else last_mature_idx
    ymax = num(rank[score_to_show].max())
    bands = []
    if last_mature_idx > -1:                                                          # :208-212
        bands.append({"label": "Mature", "fill": "#ff7433", "opacity": 0.5,
                      "x0": -0.5, "x1": last_mature_idx + 0.5,
                      "label_x": (last_mature_idx - 0.5) / 2, "label_y": ymax})
    if last_advancing_idx > last_mature_idx:                                          # :215-219
        bands.append({"label": "Advancing", "fill": "#59b0F2", "opacity": 0.5,
                      "x0": last_mature_idx + 0.5, "x1": last_advancing_idx + 0.5,
                      "label_x": (last_mature_idx + last_advancing_idx) / 2 + 0.5, "label_y": ymax})
    if last_advancing_idx < n - 1:                                                    # :222-226
        bands.append({"label": "Nascent", "fill": "#0865AC", "opacity": 0.5,
                      "x0": last_advancing_idx + 0.5, "x1": n - 0.5,
                      "label_x": (last_advancing_idx + n) / 2, "label_y": ymax})
    bars = [{"country": r[COL_COUNTRY], "score": num(r[score_to_show]), "maturity": r["Maturity"],
             "highlight": r["Highlight"], "color": BAR_COLORS[r["Highlight"]]}
            for _, r in rank.iterrows()]
    c1 = {"empty": False, "y_title": score_to_show.replace("_", " "), "bars": bars, "bands": bands}
    # C2 donut, Home.py:244. Counts in groupby (alphabetical) order; Plotly then draws
    # slices largest first (pie sort default), which the spec states.
    pie = rank.groupby("Maturity")[COL_COUNTRY].count().reset_index()
    c2 = {"slices": [{"maturity": m, "count": int(c), "color": MATURITY_COLORS[m]}
                     for m, c in zip(pie["Maturity"], pie[COL_COUNTRY])]}
    return c1, c2


def bubble(df, final_df, input_df, score_to_show, comparison_countries, show_areas=True):
    """Home.py:261-328 (C3)."""
    hg_col = try_find_hg_col(final_df) or try_find_hg_col(input_df)                   # :261
    if hg_col is None:
        return {"empty": True, "empty_text": "No High Growth Companies column found in data files."}
    bubble_df = df.merge(input_df[[COL_COUNTRY, hg_col]], on=COL_COUNTRY, how="left") \
        if hg_col in (input_df.columns if input_df is not None else []) else df       # :265
    bubble_df = bubble_df[[COL_COUNTRY, score_to_show, "Maturity", hg_col]].dropna()  # :266
    if bubble_df.empty:
        return {"empty": True, "empty_text": "Not enough data for the bubble chart."}
    bubble_df["_size"] = np.sqrt(bubble_df[hg_col].clip(lower=1))                     # :271
    bubble_df["_x_log"] = bubble_df[score_to_show] + 0.1                              # :272
    # px.scatter(color="Maturity") makes one trace per maturity, in order of first
    # appearance in bubble_df (= final_scores.csv row order).
    trace_order = list(dict.fromkeys(bubble_df["Maturity"].tolist()))
    points = []
    for _, r in bubble_df.iterrows():
        sel = r[COL_COUNTRY] in comparison_countries
        points.append({"country": r[COL_COUNTRY], "x": num(r["_x_log"]), "y": num(r[hg_col]),
                       "size": num(r["_size"]), "maturity": r["Maturity"],
                       "fill": MATURITY_COLORS[r["Maturity"]], "opacity": 0.6,
                       "line_color": "black" if sel else MATURITY_COLORS[r["Maturity"]],
                       "line_width": 2 if sel else 1})                                # :300-308
    out = {"empty": False, "hg_column": hg_col, "trace_order": trace_order, "points": points,
           "legend_title": "Selected Countries",
           "legend_entries": list(comparison_countries)}                              # :317-327
    if show_areas:                                                                    # :284-288
        mn, mx = num(bubble_df["_x_log"].min()), num(bubble_df["_x_log"].max())
        out["areas"] = [
            {"fill": "#0865AC", "opacity": 0.2, "x0": mn, "x1": 20},
            {"fill": "#59b0F2", "opacity": 0.2, "x0": 20, "x1": 55},
            {"fill": "#ff7433", "opacity": 0.2, "x0": 55, "x1": mx},
        ]
    return out


def radar(df, final_df, comparison_countries):
    """Home.py:337-380 (C4)."""
    domain_cols = [c for c in final_df.columns if c.startswith("DOMAIN_SCORE__")]     # :337
    if not domain_cols:
        return {"empty": True, "empty_text": "No `DOMAIN_SCORE__*` columns found."}
    if not comparison_countries:
        return {"empty": True, "empty_text": "Select countries to view the radar chart."}
    radar_df = df[[COL_COUNTRY] + domain_cols].copy()                                 # :346
    for col in domain_cols:                                                           # :347-350
        radar_df[col] = radar_df[col].rank(method="min", ascending=False).apply(
            lambda x: 100 * (1 - (x - 1) / len(radar_df)))
    color_map = dict(zip(comparison_countries, COMPARISON_COLORS))                    # :353
    labels = [c.replace("DOMAIN_SCORE__", "") for c in domain_cols]                   # :355
    traces = []
    for country in comparison_countries:                                              # :361-373
        vals = radar_df.loc[radar_df[COL_COUNTRY] == country, domain_cols].iloc[0].tolist()
        traces.append({"country": country, "color": color_map.get(country),
                       "r": [num(v) for v in vals] + [num(vals[0])],
                       "theta": labels + [labels[0]]})
    return {"empty": False, "n_ranked": len(radar_df), "radial_range": [0, 100], "traces": traces}


def drilldown(df, ind_df, dom_map, comparison_countries):
    """Home.py:382-420 (C5), with each tab's indicator multiselect at its default."""
    if dom_map is None or ind_df is None:
        return {"empty": True, "empty_text": "Add `domains.csv` and `indicator_scores.csv` to enable this section."}
    if not comparison_countries:
        return {"empty": True, "empty_text": "Select countries to view indicator scores."}
    work_df = ind_df.merge(df[[COL_COUNTRY]], on=COL_COUNTRY, how="inner")            # :388
    domains_list = sorted(dom_map[COL_DOMAIN].dropna().unique().tolist())             # :389
    color_map = dict(zip(comparison_countries, COMPARISON_COLORS))                    # :407
    tabs = []
    for dname in domains_list:
        d_inds = dom_map.loc[dom_map[COL_DOMAIN] == dname, COL_INDICATOR].unique().tolist()  # :393
        d_inds_available = [ind for ind in d_inds if ind in work_df.columns]          # :394
        if not d_inds_available:
            tabs.append({"domain": dname, "empty": True,
                         "empty_text": f"No indicator data available for domain: {dname}"})
            continue
        chosen = d_inds_available[:3]                                                 # :399
        plot_df = work_df[work_df[COL_COUNTRY].isin(comparison_countries)][[COL_COUNTRY] + chosen]
        melt_df = plot_df.melt(id_vars=[COL_COUNTRY], var_name="Indicator", value_name="Score")
        sums = melt_df.groupby(COL_COUNTRY)["Score"].sum().sort_values(ascending=False)  # :405
        order = sums.index.tolist()
        ties = sorted({v for v in sums.tolist() if sums.tolist().count(v) > 1})
        tabs.append({
            "domain": dname, "empty": False,
            "indicator_options": d_inds_available,
            "default_indicators": chosen,
            # Visible order, top to bottom: highest sum first. Plotly Express reverses
            # category_orders on a horizontal bar's y axis, so the live figure's
            # yaxis.categoryarray is the reverse of this list (first entry = bottom row).
            "country_order_top_to_bottom": order,
            "plotly_y_categoryarray": list(reversed(order)),
            "country_sums": {c: num(s) for c, s in sums.items()},
            "tied_sums": [num(t) for t in ties],          # order between tied countries is not
                                                          # fixed by the live code
            "colors": {c: color_map.get(c) for c in order},
            "rows": [{"country": r[COL_COUNTRY], "indicator": r["Indicator"], "score": num(r["Score"])}
                     for _, r in melt_df.iterrows()],
        })
    return {"empty": False, "tabs": tabs}


def world_map(final_df, selected_regions, score_to_show, comparison_countries):
    """Home.py:426-501 (C6). Uses every row of final_scores, not the filtered set."""
    map_df = final_df.copy()
    map_df["Map Category"] = np.where(~map_df[COL_REGION].isin(selected_regions), "Other",
                                      map_df["Maturity"])                             # :430-434
    trace_order = list(dict.fromkeys(map_df["Map Category"].tolist()))
    countries = []
    for _, r in map_df.iterrows():
        sel = r[COL_COUNTRY] in comparison_countries
        countries.append({"country": r[COL_COUNTRY], "region": None if pd.isna(r[COL_REGION]) else r[COL_REGION],
                          "category": r["Map Category"], "fill": MAP_COLORS[r["Map Category"]],
                          "score": num(r[score_to_show]),
                          "hover_score": None if pd.isna(r[score_to_show]) else f"{r[score_to_show]:.0f}",
                          "border_color": "black" if sel else "rgba(0,0,0,0)",
                          "border_width": 2 if sel else 0.5})                         # :490-493
    return {"legend_title": "Status / Maturity", "trace_order": trace_order, "countries": countries}


def build_state(data, state):
    final_df, ind_df, dom_map, input_df, score_to_show = data
    regions_list, selected_regions, df, available, countries = page_state(
        final_df, state["global_on"], state.get("regions", []), state.get("countries", []))
    c1, c2 = leaderboard(df, score_to_show, countries)
    return {
        "state": {"id": state["id"], "description": state["description"],
                  "global_view": state["global_on"],
                  "regions_input": None if state["global_on"] else state.get("regions", []),
                  "countries_input": state.get("countries", []),
                  "show_maturity_areas": True},
        "score_column": score_to_show,
        "regions_list": regions_list,
        "selected_regions": selected_regions,
        "available_countries": available,
        "selected_countries": countries,
        "C1_leaderboard": c1,
        "C2_donut": c2 if c2 is not None else {"hidden": True},
        "C3_bubble": bubble(df, final_df, input_df, score_to_show, countries),
        "C4_radar": radar(df, final_df, countries),
        "C5_drilldown": drilldown(df, ind_df, dom_map, countries),
        "C6_map": world_map(final_df, selected_regions, score_to_show, countries),
    }


# --- ai_helper.py:89-132 (grounding block, the "[DATA DUMP]") --------------------------
def grounding(prompt, final_df, ind_df, dom_map, last_user_prompt=None):
    if last_user_prompt is None:
        # Home.py:514 appends the prompt to history before the call, so in the live app the
        # last user message is the prompt itself (ai_helper.py:92).
        last_user_prompt = prompt
    all_countries = final_df["COUNTRY"].unique().tolist()
    text_to_search = prompt + " " + last_user_prompt
    mentioned = list(set([c for c in all_countries
                          if re.search(r"\b" + re.escape(c) + r"\b", text_to_search, re.IGNORECASE)]))
    # The live order comes from a Python set and varies between processes. The fixture
    # writes one block per country (in final_scores order) so a port can be checked per
    # country; the spec states the order rule for the port.
    mentioned_sorted = [c for c in all_countries if c in mentioned]
    blocks = {}
    for country in mentioned_sorted:
        text = ""
        country_final_data = final_df[final_df["COUNTRY"] == country]
        if country_final_data.empty:
            continue
        text += f"\n--- {country.upper()} ---\n"
        final_score = country_final_data.iloc[0]
        score_col = next((c for c in SCORE_CANDIDATES if c in final_df.columns), "Final_Score_0_100")
        text += f"- Overall Score: {final_score[score_col]:.1f}/100\n"
        text += f"- Maturity Level: {final_score['Maturity']}\n"
        domain_cols = [c for c in final_df.columns if c.startswith("DOMAIN_SCORE__")]
        domain_scores = final_score[domain_cols].sort_values(ascending=True)
        text += "- Domain Scores (0-100, lower is a bigger opportunity for improvement):\n"
        for domain, score in domain_scores.items():
            domain_name = domain.replace("DOMAIN_SCORE__", "").replace("_", " ")
            text += f"  - {domain_name}: {score:.1f}\n"
        if not domain_scores.empty:
            weakest_domain_col = domain_scores.index[0]
            weakest_domain_name = weakest_domain_col.replace("DOMAIN_SCORE__", "")
            domain_indicators = dom_map[dom_map["DOMAIN"] == weakest_domain_name]["INDICATOR"].tolist()
            country_ind_data = ind_df[ind_df["COUNTRY"] == country]
            if not country_ind_data.empty and domain_indicators:
                available_indicators = [i for i in domain_indicators if i in country_ind_data.columns]
                indicator_scores = country_ind_data[available_indicators].T.iloc[:, 0]
                weakest = indicator_scores.sort_values(ascending=True).head(3)
                if not weakest.empty:
                    text += f"- Key Improvement Opportunities within '{weakest_domain_name.replace('_', ' ')}':\n"
                    for indicator, score in weakest.items():
                        text += f"  - {indicator}: {score:.1f}\n"
        blocks[country] = text
    header = ("\n\n[DATA DUMP]\n"
              "Here is the internal data for the mentioned countries. Use this as your primary source of truth:\n")
    return {"prompt": prompt, "mentioned_countries": mentioned_sorted,
            "header": header if mentioned_sorted else "",
            "country_blocks": blocks}


# --- Fixture states (spec §5) ---------------------------------------------------------
STATES = [
    {"id": "global", "description": "First load: Global View on, no country selected.",
     "global_on": True},
    {"id": "region_africa", "description": "Global View off, regions = [Africa], no country selected.",
     "global_on": False, "regions": ["Africa"]},
    {"id": "global_3_countries", "description": "Global View on, countries picked in the order Kenya, Brazil, Nigeria.",
     "global_on": True, "countries": ["Kenya", "Brazil", "Nigeria"]},
    {"id": "region_africa_3_countries",
     "description": "Global View off, regions = [Africa], countries Kenya, Nigeria, South Africa "
                    "(radar percentiles are ranked within Africa only).",
     "global_on": False, "regions": ["Africa"], "countries": ["Kenya", "Nigeria", "South Africa"]},
    {"id": "region_change_prunes",
     "description": "Kenya, Brazil, Nigeria picked under Global View, then Global View off and regions = [Africa]: "
                    "Brazil is dropped, order kept.",
     "global_on": False, "regions": ["Africa"], "countries": ["Kenya", "Brazil", "Nigeria"]},
    {"id": "global_6_countries",
     "description": "Six countries: the sixth has no entry in the 5-colour comparison palette.",
     "global_on": True,
     "countries": ["United States", "Kenya", "Brazil", "Nigeria", "India", "Chile"]},
    {"id": "global_max_selection",
     "description": "Maximum selection: every available country (179 under Global View), "
                    "picked in option order. The live multiselect has no maximum.",
     "global_on": True, "countries": "__ALL__"},
    {"id": "no_regions", "description": "Global View off and every region removed: all empty states.",
     "global_on": False, "regions": []},
]

GROUNDING_PROMPTS = [
    "What's the data for Nigeria?",
    "Compare Kenya and South Africa",
    "How can Congo improve its score?",
    "Tell me about Papua New Guinea",
    "What is the Seedstars Ecosystem Index?",
]


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate():
    data = load_data()
    final_df = data[0]
    files = {}
    meta = {
        "generator": "scripts/make_golden.py",
        "baseline_commit": BASELINE_COMMIT,
        "inputs_sha256": {p.name: file_sha256(p) for p in sorted(DATA_DIR.glob("*.csv"))
                          if p.name in {"final_scores.csv", "indicator_scores.csv", "country_regions.csv",
                                        "domains.csv", "Input_scores.csv"}},
        "pandas": pd.__version__, "numpy": np.__version__,
        "states": [s["id"] for s in STATES],
        "note": "Floats are written at full precision; compare with abs tolerance 1e-9. null = NaN/missing.",
    }
    files["_meta.json"] = meta
    for s in STATES:
        s = dict(s)
        if s.get("countries") == "__ALL__":
            regions_list = sorted(final_df[COL_REGION].dropna().unique().tolist())
            sel = regions_list if s["global_on"] else s.get("regions", [])
            s["countries"] = sorted(final_df[final_df[COL_REGION].isin(sel)][COL_COUNTRY].unique().tolist())
        files[f"state_{s['id']}.json"] = build_state(data, s)
    files["assistant_grounding.json"] = {
        "source": "streamlit_app/AI/ai_helper.py:89-132 at " + BASELINE_COMMIT,
        "cases": [grounding(p, data[0], data[1], data[2]) for p in GROUNDING_PROMPTS],
    }
    return files


def dump(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# --- Optional: run the real Home.py headless and compare figures with the fixtures -----
def cross_check(files):
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        sys.exit("--cross-check needs streamlit (and anthropic, which Home.py imports)")
    problems = []
    app = str(ROOT / "streamlit_app" / "Home.py")
    for name, g in files.items():
        if not name.startswith("state_"):
            continue
        st = g["state"]
        at = AppTest.from_file(app, default_timeout=120).run()
        if st["countries_input"]:
            # pick under Global View first, then change regions: exercises the pruning path
            at.sidebar.multiselect(key="country_comparator").set_value(list(st["countries_input"])).run()
        if not st["global_view"]:
            at.sidebar.checkbox[0].uncheck().run()
            [m for m in at.sidebar.multiselect if m.label == "Select Regions"][0] \
                .set_value(list(st["regions_input"])).run()
        live_sel = at.sidebar.multiselect(key="country_comparator").value
        if list(live_sel) != g["selected_countries"]:
            problems.append(f"{name}: selection {live_sel} != {g['selected_countries']}")
        figs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
        if g["C1_leaderboard"]["empty"]:
            infos = [i.value for i in at.info]
            if "No countries to display. Adjust filters." not in infos:
                problems.append(f"{name}: C1 empty text missing")
            continue
        order = figs[0]["layout"]["xaxis"]["categoryarray"]
        if order != [b["country"] for b in g["C1_leaderboard"]["bars"]]:
            problems.append(f"{name}: C1 order differs")
        pie = figs[1]["data"][0]
        if list(pie["labels"]) != [s["maturity"] for s in g["C2_donut"]["slices"]]:
            problems.append(f"{name}: C2 labels differ")
        idx = 3
        if not g["C4_radar"]["empty"]:
            rad = figs[idx]["data"]
            for t, gt in zip(rad, g["C4_radar"]["traces"]):
                r = [None if v is None else float(v) for v in t["r"]]
                if t["name"] != gt["country"] or any(
                        (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9)
                        for a, b in zip(r, gt["r"])):
                    problems.append(f"{name}: C4 trace {t['name']} differs")
            idx += 1
        if not g["C5_drilldown"]["empty"]:
            for tab in g["C5_drilldown"]["tabs"]:
                if tab["empty"]:
                    continue
                live_order = figs[idx]["layout"]["yaxis"]["categoryarray"]
                if list(live_order) != tab["plotly_y_categoryarray"] and not tab["tied_sums"]:
                    problems.append(f"{name}: C5 {tab['domain']} order {live_order} != {tab['plotly_y_categoryarray']}")
                idx += 1
        live_map = {tr["name"] for tr in figs[idx]["data"]}
        if live_map != set(g["C6_map"]["trace_order"]):
            problems.append(f"{name}: C6 categories differ")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if committed fixtures differ")
    ap.add_argument("--cross-check", action="store_true", help="compare with the real Home.py (needs streamlit)")
    args = ap.parse_args()
    files = generate()
    if args.check:
        stale = [n for n, o in files.items() if n != "_meta.json"
                 and (not (OUT_DIR / n).exists() or (OUT_DIR / n).read_text(encoding="utf-8") != dump(o))]
        if stale:
            print("stale fixtures:", ", ".join(stale))
            return 1
        print(f"{len(files)} fixtures up to date")
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for n, o in files.items():
            (OUT_DIR / n).write_text(dump(o), encoding="utf-8")
        print(f"wrote {len(files)} files to {OUT_DIR.relative_to(ROOT)}")
    if args.cross_check:
        problems = cross_check(files)
        for p in problems:
            print("CROSS-CHECK:", p)
        print("cross-check:", "OK" if not problems else f"{len(problems)} difference(s)")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
