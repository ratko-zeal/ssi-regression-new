# Seedstars Index static site: PRD and parity spec

**Status:** draft for Ratko's review (the repository has no `AGENTS.md` yet, so Ratko reviews this spec).
**Baseline:** the live app, GitHub `main` at `be67446` (`streamlit_app/Home.py`, 570 lines; `streamlit_app/AI/ai_helper.py`,
198 lines). Every `Home.py:N` / `ai_helper.py:N` reference below is a line at `be67446`.
**Target:** a static site and one assistant endpoint on Cloudflare (Seedstars' own free account).
**Companion files:** `scripts/make_golden.py` and `tests/golden/*.json` (§5).

A builder should be able to implement the site from this document and the fixtures alone, without opening `Home.py`.

## 0. How to read this spec

Each element has an ID, its source line(s) at `be67446`, and one status:

- **same**: the new site must behave and look as described (which is how the live app behaves).
- **proposed change**: the live behaviour is described, followed by the change proposed for Ratko to rule (listed
  again in §7.1). Until Ratko rules, build the live behaviour.
- **dropped**: the live element does not carry over.

"Visitor" means anyone loading the public page. "Selection" means the countries picked in F3, **in the order the
visitor picked them**. Order matters: it decides the colours in C4 and C5 and the legend order in C3.

Some behaviour was confirmed by running the real `Home.py` headless (Streamlit 1.68.0 `AppTest`, plotly 7.2.0,
pandas 3.1.2) and reading the Plotly figures it produced. Those facts are marked *(observed)*. Streamlit Community
Cloud installs `streamlit>=1.33` unpinned, so the exact versions on the live host were not checked.

---

## 1. Elements of the live app

### 1.1 Page, theme and layout

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| P1 | Browser tab title | "Ecosystem Maturity Index" | Home.py:11 | same |
| P2 | Page width | Wide layout: the main column uses the full window width beside the sidebar | Home.py:11 | same |
| P3 | Favicon | Streamlit's default icon (none is set) | Home.py:11 | dropped (the site gets its own icon; which one is open question Q11) |
| P4 | Page heading | H1 "Ecosystem Maturity Index" at the top of the main column | Home.py:165 | same |
| P5 | Section order (main column) | 1. "Ecosystem Maturity Breakdown" (C1 + C2) → divider → 2. "High Growth Companies vs. Index Score" (C3) → divider → 3. "Country Comparison Deep-Dive" (C4, then C5) → 4. "Global Perspective" (C6) → 5. "🤖 AI Assistant" (A1). No divider between 3, 4 and 5 | Home.py:168, 257, 260, 331, 334, 423, 504 | same |
| P6 | Section headings | H3 (Streamlit `subheader`) for the five sections, text exactly as in P5 including the 🤖 emoji. H5 for the two sub-headings "Domain Profile (Radar)" and "Indicator Drill-Down" | Home.py:168, 260, 334, 336, 382, 423, 504 | same |
| P7 | Dividers | Horizontal rule after section 1 and after section 2 | Home.py:257, 331 | same |
| P8 | Breakdown row layout | Two columns, widths 3:1. C1 on the left, C2 on the right. They stack on narrow screens (Streamlit behaviour) | Home.py:169 | same |
| P9 | Theme colours | Light theme. Page background `#FFFFFF`; sidebar and widget background `#F0F2F6`; text `#262730` | `.streamlit/config.toml` | same |
| P10 | Accent colour | No `primaryColor` is set, so Streamlit's default accent `#FF4B4B` colours the checkbox ticks, the multiselect chips, focus rings and the chat input's send button | `.streamlit/config.toml` (absent key) | same |
| P11 | Font | `config.toml` sets `font="muli"`. Streamlit loads no font file for that name (it needs `[[theme.fontFaces]]` or a `name:url` value), so visitors see a fallback font unless "Muli" happens to be installed on their device | `.streamlit/config.toml` | proposed change: self-host **Mulish** (Muli's current name) and use it everywhere, charts included (PC4) |
| P12 | Chart base styling | Every chart goes through `st.plotly_chart(..., use_container_width=True)` with Streamlit's default Plotly theme: Streamlit font, light grid, transparent background, and Streamlit's categorical colours for any series without an explicit colour. Charts are full container width, at Plotly's default height (450 px) | Home.py:237, 255, 328, 380, 420, 501 | proposed change: one site Plotly template that keeps the explicit colours of this spec and applies the P11 font, a light grid and a transparent background (PC5). The 6th-and-later comparison colours depend on this choice (see C4.4) |
| P13 | Plotly mode bar | Plotly's default hover mode bar (zoom, pan, download PNG and so on) on every chart | Plotly default | same |
| P14 | Streamlit chrome | Streamlit's top-right menu, "running" indicator, per-element full-screen buttons and Community Cloud badges | Streamlit | dropped |
| P15 | Mobile | Streamlit collapses the sidebar behind a toggle on narrow screens. Columns stack | Streamlit | same (the filters stay reachable from a toggle on narrow screens; the parity review checks this on a phone) |

### 1.2 Sidebar

Top to bottom: S1, F1, F2 (only when F1 is off), F3, S2, S3, S4.

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| S1 | Sidebar header | "Filters" (Streamlit `header`) | Home.py:122 | same |
| F1 | Checkbox "Global View" | Default **on**. On: every region is selected and F2 is hidden. Off: F2 appears | Home.py:132 | same |
| F2 | Multiselect "Select Regions" | Shown only when F1 is off. Options: the distinct non-empty regions, sorted A→Z (today: Africa, Asia, CEE, Europe, LATAM, MENA, North America, Oceania). Default: all of them. The visitor may remove all of them, which empties the page (see E1–E4) | Home.py:131, 133–135 | same |
| F3 | Multiselect "Select Countries" | Options: the countries whose region is selected, sorted A→Z (179 under Global View today). Default: none selected. **No maximum.** The selection keeps the visitor's pick order | Home.py:137, 152–157 | same |
| F3.1 | Pruning on region change | When the selected regions change, countries no longer available are removed from the selection and the remaining ones keep their order. A removed country does not come back when its region is re-selected *(observed: pick Kenya, Brazil, Nigeria → regions = Africa → Kenya, Nigeria → regions = Africa + LATAM → Kenya, Nigeria)*. Fixture `state_region_change_prunes` | Home.py:141–149, 159–162 | same |
| F3.2 | What the selection drives | Highlights in C1 (bar colour), C3 (outline and legend) and C6 (border). Gates and colours C4 and C5 | Home.py:180, 300–325, 341, 385, 490 | same |
| S2 | "Powered by" | A horizontal rule, then H5 "Powered by", then `logos/Seedstars - Logo.png` at full sidebar width | Home.py:549–559 | same |
| S3 | ANDE call to action | A horizontal rule, the text "Explore entrepreneurial ecosystems mapping from ANDE", then a link button "View the Ecosystem Maps" opening `https://andeglobal.org/ecosystem-maps/` in a new tab | Home.py:563–571 | same |
| S4 | ANDE logo file | `logos/ANDE - Logo.png` is in the repository but not shown anywhere | — | same (not shown) |
| S5 | Sidebar footer on assistant failure | When a chat message is sent and the API key is missing, `st.stop()` (Home.py:546) runs before Home.py:548, so S2 and S3 disappear for that page run | Home.py:543–546 | dropped (the sidebar is static in the new site; see A9) |

### 1.3 Data loading and derived values

| ID | Rule | Source | Status |
|---|---|---|---|
| D1 | Column names `COUNTRY`, `REGION`, `INDICATOR`, `DOMAIN` are matched case-insensitively (and with surrounding spaces trimmed) in every CSV. No other column is renamed | Home.py:82–99 | same (export step) |
| D2 | Region: each row of `final_scores.csv` takes its region from `country_regions.csv` (left join on country). A country with an empty or missing region has **no region** | Home.py:52–53 | same |
| D2.1 | A country with no region appears in no filtered view, **not even under Global View** (F1 selects the regions list, which has no empty entry): it is missing from F3, C1, C2, C3, C4 percentiles and C5. On C6 it is always "Other". Today this applies to one row, "Republic of the Congo" | Home.py:131, 136, 430–434 | proposed change: PC2 and PC3 (rename the row, give it region Africa) |
| D2.2 | If `country_regions.csv` is absent or lacks the columns, every country gets region "Global" | Home.py:54–55 | same (export step) |
| D3 | Score column: the first of `Final_Score_0_100`, `Final_Blended_0_100`, `Final_Log_0_100`, `Final_PerCap_0_100`, `Final_DomainAvg_0_100` present in `final_scores.csv` (today `Final_Score_0_100`). Its name with `_` replaced by spaces is C1's y-axis title ("Final Score 0 100") | Home.py:18–21, 61, 231 | same |
| D4 | Maturity tier from the score: **≥ 55 → Mature; > 20 → Advancing; otherwise Nascent**. A missing score falls through to Nascent | Home.py:67–75 | same |
| D5 | Maturity colours, used everywhere: Mature `#ff7433`, Advancing `#59b0F2`, Nascent `#0865AC` | Home.py:249, 274, 441–443 | same |
| D6 | Comparison palette, by pick order: `#054b81`, `#FF7433`, `#59b0F2`, `#29A0B1`, `#686868`. A 6th and later selected country has no palette entry | Home.py:119, 353, 407 | proposed change: PC6 |
| D7 | High-growth companies column: the first of `# of High Growth Companies`, `High Growth Companies`, `HG_COMPANIES`, `seed` (case-insensitive), looked up in `final_scores.csv` first, then `Input_scores.csv`. Today: `Input_scores.csv` → `# of High Growth Companies` (144 of 180 rows have a value) | Home.py:102–109, 261 | same |
| D8 | Domains for C4: the `final_scores.csv` columns starting `DOMAIN_SCORE__`, in file order, label = the rest of the name (Culture, Finance, Human Capital, Markets, Policy, Supports) | Home.py:337, 355 | same |
| D9 | Domains for C5: the distinct `DOMAIN` values of `domains.csv`, sorted A→Z. A domain's indicators: its `INDICATOR` rows in file order, duplicates removed, keeping only those that are columns of `indicator_scores.csv` | Home.py:389, 393–394 | same |
| D10 | Fatal states: the page stops with an error if `final_scores.csv` or `indicator_scores.csv` is missing, if `final_scores.csv` has no `COUNTRY` column, or if no score column exists | Home.py:48–50, 57–64 | same (they become export-step failures; the site never sees bad data) |
| D11 | Files the live page does not read: `domain_impact_summary.csv`, `indicator_impact_summary.csv` | — | same (not exported) |

### 1.4 C1: Leaderboard bar chart (left column of section 1)

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C1.1 | Rows | Countries in the selected regions with a score, sorted by score descending. pandas' default sort is used and score ties do not occur in today's data | Home.py:172–174 | same |
| C1.2 | Bars | One vertical bar per country, x = country (categorical, in C1.1 order), y = score. Colour `#ff7433` if the country is selected, else `#054b81` | Home.py:180–193 | same |
| C1.3 | Maturity bands | Shaded rectangles behind the bars across the full plot height, opacity 0.5, no outline. Mature `#ff7433` from x = −0.5 to `lastMature + 0.5`; Advancing `#59b0F2` from `lastMature + 0.5` to `lastAdvancing + 0.5`; Nascent `#0865AC` from `lastAdvancing + 0.5` to `n − 0.5`. The positions are bar indexes. A tier with no country has no band | Home.py:198–226 | same |
| C1.4 | Band labels | Bold "Mature" / "Advancing" / "Nascent", no arrow, at y = the highest score shown, shifted up 10 px. x positions: Mature `(lastMature − 0.5) / 2` (a quarter-bar left of the band's centre, as live); Advancing `(lastMature + lastAdvancing) / 2 + 0.5`; Nascent `(lastAdvancing + n) / 2` | Home.py:211–226 | same |
| C1.5 | Axes | x: no title, tick labels rotated −75°. y: title from D3 ("Final Score 0 100"). Plot background transparent. Margins l 0, r 0, t 30, b 0 | Home.py:229–235 | same |
| C1.6 | Legend | Hidden | Home.py:232 | same |
| C1.7 | Hover | *(observed)* `Highlight=Other` (or `Selected`), `COUNTRY=<name>`, `Final_Score_0_100=<score>` | px default | proposed change: readable labels, e.g. the country name and "Score: 38.1" (PC5) |
| C1.8 | Empty state | No rows → an info box "No countries to display. Adjust filters." and no chart | Home.py:176–177 | same |

### 1.5 C2: Maturity donut (right column of section 1)

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C2.1 | Values | Count of C1's rows per maturity tier (today, Global View: Nascent 82, Advancing 72, Mature 25 = 179) | Home.py:244 | same |
| C2.2 | Shape | Donut, hole 0.5, slices in D5 colours. Plotly's defaults: slices sorted largest first, starting at 12 o'clock and going counter-clockwise; each slice is labelled with its percentage | Home.py:245–250 | same |
| C2.3 | Centre text | "Maturity", font size 20 | Home.py:252 | same |
| C2.4 | Legend | Shown (Plotly's default position, right of the donut). Margins 0 | Home.py:253 | same |
| C2.5 | Hover | *(observed)* `Maturity=<tier>`, `COUNTRY=<count>` (the count is labelled "COUNTRY") | px default | proposed change: "Mature: 25 countries" style (PC5) |
| C2.6 | Empty state | When C1 has no rows, nothing is drawn in the right column (no message) | Home.py:243 | same |

### 1.6 C3: High Growth Companies vs. Index Score (bubble chart)

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C3.1 | Points | Countries in the selected regions that have a score and a high-growth count (D7). 144 under Global View today, 28 for Africa | Home.py:265–266 | same |
| C3.2 | Coordinates | x = score + 0.1 on a **log** axis; y = high-growth count on a **log** axis | Home.py:272, 277–279 | same |
| C3.3 | Size | Area-scaled bubbles, size value = √max(count, 1), largest bubble 60 px across (Plotly `sizemode="area"`, `size_max=60`) | Home.py:271, 279 | same |
| C3.4 | Colour and outline | Fill = maturity colour (D5) at opacity 0.6. Outline: selected countries **black, 2 px**; others their own maturity colour, 1 px | Home.py:274, 292–308 | same |
| C3.5 | Axis titles | x "Index Score (Log Scale)", y "High Growth Companies (Log Scale)" | Home.py:280 | same |
| C3.6 | Maturity areas (F4) | Checkbox "Show Maturity Areas" above the chart, default **on**. On: three full-height bands, opacity 0.2, no outline, in data units on the x axis: `#0865AC` from the smallest x shown to 20, `#59b0F2` from 20 to 55, `#ff7433` from 55 to the largest x shown. The 20/55 edges are not shifted by the +0.1 of C3.2 | Home.py:284–288 | same |
| C3.7 | Legend | The maturity legend is hidden. When countries are selected, the legend lists them in pick order, each with a black dot (10 px), under the title "Selected Countries". With no selection there is no legend | Home.py:312–327 | same |
| C3.8 | Hover | *(observed)* bold country name, then `Maturity=…`, `Index Score (Log Scale)=<score + 0.1>`, `High Growth Companies (Log Scale)=<count>`, `_size=<√count>` | px default | proposed change: name, tier, score (without the +0.1) and count only (PC5) |
| C3.9 | Margins | l 0, r 0, t 10, b 0 | Home.py:327 | same |
| C3.10 | Empty states | No high-growth column in the data: info "No High Growth Companies column found in data files." No points: info "Not enough data for the bubble chart." F4 is not shown in either case | Home.py:262–263, 268–269 | same |

### 1.7 Section 3: Country Comparison Deep-Dive

**C4: Domain Profile (Radar)**

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C4.1 | Gate | No selection → caption "Select countries to view the radar chart." No `DOMAIN_SCORE__` columns → info "No `DOMAIN_SCORE__*` columns found." | Home.py:339–342 | same |
| C4.2 | Values | **Rank percentiles within the countries in the selected regions**, not raw scores. Per domain: rank the scores descending with ties sharing the lowest rank (`method="min"`), then value = `100 × (1 − (rank − 1) / N)`, where N = number of countries in the selected regions, **including those with no value for that domain**. A missing domain score gives a missing point (gap in the line). So the radar changes when the regions change (compare fixtures `global_3_countries` and `region_africa_3_countries`) | Home.py:346–350 | same |
| C4.3 | Traces | One closed line per selected country, in pick order, no fill, axes = D8 domains in file order (the first point is repeated to close the shape). Radial axis visible, range 0–100. Legend shown. Margins 40 on every side | Home.py:355–379 | same |
| C4.4 | Colours | Pick order → D6 palette. A 6th and later country gets no explicit colour, so Plotly's (Streamlit theme's) next default colour is used | Home.py:353, 372 | proposed change: PC6 |

**C5: Indicator Drill-Down**

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C5.1 | Gate | No selection → caption "Select countries to view indicator scores." Missing `domains.csv` → info "Add `domains.csv` and `indicator_scores.csv` to enable this section." | Home.py:383–386 | same |
| C5.2 | Tabs | One tab per D9 domain, A→Z (today: Culture, Finance, Human Capital, Markets, Policy, Supports). The first tab is open | Home.py:389–392 | same |
| C5.3 | Indicator picker (F5) | In each tab, a multiselect "Choose up to 3 indicators:". Options: the domain's indicators (D9 order). Default: the first three. At most 3. Each tab keeps its own choice | Home.py:398–399 | same |
| C5.4 | Empty states in a tab | Domain with no indicator in `indicator_scores.csv`: info "No indicator data available for domain: <domain>". Picker emptied: caption "Select at least one indicator to plot." | Home.py:395–402 | same |
| C5.5 | Chart | One facet (small panel) per chosen indicator, side by side, titled with the indicator's name. In each facet, horizontal bars: one row per selected country that has a row in `indicator_scores.csv`, x = that indicator's score, bar thickness 0.6, gap between groups 0.15. Missing scores draw no bar | Home.py:403–419 | same |
| C5.6 | Row order | **Top to bottom by the sum of the chosen indicators' scores, highest first** (missing values count as 0). The same order in every facet. Plotly Express reverses the order on a horizontal axis, so the live figure's `yaxis.categoryarray` is lowest-sum first *(observed)*; both are in the fixtures. Countries with equal sums have no fixed order in the live code (`tied_sums` in the fixtures; it happens in the maximum selection) | Home.py:405, 412 | proposed change: break ties by country name A→Z (PC10) |
| C5.7 | Colours | Bar colour by country, D6 palette in pick order. A 6th and later country gets Plotly's next default colour | Home.py:407, 413 | proposed change: PC6 |
| C5.8 | Labels | Each bar shows its score rounded to a whole number, outside the bar end | Home.py:415 | same |
| C5.9 | Axes | Every facet's x axis is fixed to 0–105 and shared, with no title. No y title. The country names show only on the first facet. Legend hidden. Margins r 5, l 5, t 30, b 5 | Home.py:416–419 | same |
| C5.10 | Hover | *(observed)* `COUNTRY=<name>`, `Indicator=<name>`, `Score=<raw value>` | px default | proposed change: readable labels (PC5) |

### 1.8 C6: Global Perspective (world map)

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| C6.1 | Rows | **Every row of `final_scores.csv`**, not only the selected regions | Home.py:426 | same |
| C6.2 | Category and fill | Country in a selected region → its maturity tier (D5 colour). Otherwise (including a country with no region) → "Other", `#d4d4d8`. With no regions selected, every country is "Other" | Home.py:430–447 | same |
| C6.3 | Country shapes | Live: `locationmode="country names"`, so Plotly.js turns each name into a shape in the browser. Every name resolves except **Kosovo**, which is never drawn. Which shape "Republic of the Congo" lands on depends on the browser's Plotly.js version: Plotly.js 4.1.1 (and the build bundled with Streamlit 1.68) lists that name as an alias of COD (DR Congo); older regex-based builds resolve both Congo rows to COG. The data shows which country each row is: in `Input_scores.csv`, `POPULATION` is 6,484,437 for "Congo" (→ COG) and 112,832,473 for "Republic of the Congo" (→ COD) | Home.py:452–453 | proposed change: the export step writes ISO-3 codes and the map uses them (PC1). Congo → COG, Republic of the Congo → COD. Kosovo stays undrawn (known limitation, same) |
| C6.4 | Legend | Title "Status / Maturity", horizontal, inside the map at bottom-left (x 0.01, y 0.01). One entry per category present, **in order of first appearance in `final_scores.csv` row order** (Global View today: Nascent, Advancing, Mature, Other; Africa: Other, Nascent, Advancing) | Home.py:450–474 | same |
| C6.5 | Borders | Selected countries: black, 2 px. Others: transparent, 0.5 px | Home.py:484–497 | same |
| C6.6 | Geography | Natural Earth projection, no frame, no coastlines, transparent background. Land not in the data is not filled | Home.py:475–480 | same |
| C6.7 | Hover | *(observed)* bold country name, then `Final_Score_0_100=<score, 0 decimals>` | Home.py:456–461 | proposed change: "Score: 38" (PC5) |
| C6.8 | Margins | 0 on every side | Home.py:466 | same |
| C6.9 | Map data source | Plotly.js fetches the world topology file from `cdn.plot.ly` at run time (default `topojsonURL`) | Plotly default | proposed change: serve the topology file from the site itself (part of PC1) |

### 1.9 A: AI Assistant (section 5)

| ID | Element | Live behaviour | Source | Status |
|---|---|---|---|---|
| A1 | Chat area | Under the "🤖 AI Assistant" heading: the conversation so far, each message in a chat bubble with Streamlit's user/assistant avatars, rendered as Markdown | Home.py:504–511 | same |
| A2 | Input | Chat input pinned to the bottom of the page, placeholder "Ask about the maturity index..." | Home.py:513 | same |
| A3 | Send | The user message appears at once. The assistant bubble shows "Thinking..." until the first text arrives, then the reply streams in, replacing it | Home.py:514–539 | same |
| A4 | History | Kept in the browser for the session. A page reload starts a new, empty conversation. Error texts (A8) are stored in the history as assistant messages, like normal replies | Home.py:506–507, 542 | same |
| A5 | Grounding, model and parameters | See §3 | ai_helper.py | same |
| A6 | Secret | The API key is read server-side from Streamlit secrets `anthropic.api_key` | Home.py:521–522 | same in effect: a server-side secret only (§3.6) |
| A7 | Protections | None: no bot check, no rate limit, no budget, no logging | — | proposed change: the §3.7 protections (PC7) |
| A8 | Error texts | See §3.5 | ai_helper.py:169–189 | proposed change: PC8 |
| A9 | Key missing | Red error box "Anthropic API key not found. Please add it to your Streamlit secrets to enable the AI assistant." and the page run stops (S5) | Home.py:543–546 | proposed change: covered by the kill-switch text (PC8) |

**Tally of §1:** 94 elements: **74 same**, **17 proposed change** (P11, P12, D2.1, D6, C1.7, C2.5, C3.8, C4.4, C5.6, C5.7, C5.10, C6.3, C6.7, C6.9, A7, A8, A9; grouped as PC1–PC10 in §7.1), **3 dropped** (P3, P14, S5).

---

## 2. Data contract

### 2.1 Principle

The site and the assistant never read CSVs. An export step (`scripts/export_site_data.py`, Python, written by the
build commission) reads `streamlit_app/data/*.csv` and writes JSON. The JSON keeps the CSV values unchanged, and the
derived values in it follow §1.3. **A refreshed CSV must flow through with no code change.** So:

- Domains, indicators and regions are discovered from the files (D8, D9, F2), never listed in code.
- The front end draws every domain, indicator, region and country the JSON contains. It hard-codes no names, counts or
  orders.
- A value that was missing and is filled later (for example a country whose indicators arrive later) turns `null`
  into a number and appears in every chart with no other change.
- The only names fixed in code are the ones the live code fixes: the header names in D1, the score candidates in D3,
  the high-growth candidates in D7, and the `DOMAIN_SCORE__` prefix in D8.

### 2.2 Inputs

| File | Used for | Join key |
|---|---|---|
| `final_scores.csv` | country list and row order, score, domain scores | `COUNTRY` (D1) |
| `country_regions.csv` | region | `COUNTRY` ↔ `Country` (D1), left join |
| `indicator_scores.csv` | indicator scores | `COUNTRY`, inner join for C5 (a country without a row has no C5 bars) |
| `Input_scores.csv` | high-growth count (D7 column only) | `COUNTRY`, left join |
| `domains.csv` | domain → indicators (D9) | — |
| **new:** `country_iso3.csv` | ISO-3 code per country, for the map (PC1) | `COUNTRY` |

`country_iso3.csv` (columns `COUNTRY`, `ISO3`) is hand-maintained data, not code. An empty `ISO3` means "not drawn on
the map" on purpose (Kosovo today). A country in `final_scores.csv` with **no row** in this file fails the export
with a message naming it, so a new country is never silently missing from the map. The first version is generated
from Plotly.js's own name table and checked by hand. All 180 current names resolve except Kosovo; Congo → COG and
Republic of the Congo → COD per C6.3.

### 2.3 Output 1: `site/public/data/index.json` (the front end's only data)

The path is the one proposed in the migration plan. The build commission may move it, but not change the shape.

```jsonc
{
  "schema_version": 1,
  "meta": {
    "source_commit": "<git sha of the CSVs>",
    "generated_at": "<ISO-8601 UTC>",
    "inputs_sha256": { "final_scores.csv": "<hex>", "...": "..." },
    "score_column": "Final_Score_0_100",          // D3: name of the column used
    "hg_column": "# of High Growth Companies",    // D7: name of the column used, or null
    "maturity": { "mature_min": 55, "advancing_above": 20 }   // D4
  },
  "regions": ["Africa", "Asia", "..."],           // F2: distinct non-empty regions, A→Z
  "radar_domains": ["Culture", "Finance", "..."], // D8: DOMAIN_SCORE__* columns, file order
  "tab_domains": [                                // D9: A→Z
    { "name": "Culture", "indicators": ["Startups to total number of companies ratio", "..."] }
  ],
  "countries": [                                  // final_scores.csv row order (C3/C5/C6 trace and legend order depend on it)
    {
      "name": "Kenya",                            // final_scores.COUNTRY, unchanged
      "iso3": "KEN",                              // country_iso3.ISO3; null = not drawn
      "region": "Africa",                         // country_regions.Region; null if empty or missing (D2.1)
      "score": 38.139613467807656,                // final_scores[score_column]; null if empty
      "maturity": "Advancing",                    // D4, computed by the export from "score"
      "domain_scores": { "Culture": 16.67085433500856, "...": null },   // final_scores["DOMAIN_SCORE__<name>"]; null if empty
      "hg_companies": 154,                        // Input_scores[hg_column]; null if empty or no row
      "indicators": { "<indicator name>": 0.0, "...": null }  // indicator_scores, every column except COUNTRY;
                                                  // {} when the country has no indicator_scores row
    }
  ]
}
```

| JSON field | CSV source | Rule |
|---|---|---|
| `countries[].name` | `final_scores.csv` `COUNTRY` | unchanged; one entry per row, file order |
| `countries[].iso3` | `country_iso3.csv` `ISO3` | missing row → export fails; empty → `null` |
| `countries[].region` | `country_regions.csv` `Region` | left join on country; blank → `null` (D2) |
| `countries[].score` | `final_scores.csv` first column of D3 | number, full precision; blank → `null` |
| `countries[].maturity` | derived from `score` | D4 (a `null` score gives "Nascent", as live) |
| `countries[].domain_scores.<d>` | `final_scores.csv` `DOMAIN_SCORE__<d>` | blank → `null` |
| `countries[].hg_companies` | `Input_scores.csv` D7 column | left join; blank → `null` |
| `countries[].indicators.<i>` | `indicator_scores.csv` column `<i>` | blank → `null` |
| `regions` | `country_regions.csv` `Region` | distinct, non-empty, A→Z (only regions of countries in `final_scores.csv`) |
| `radar_domains` | `final_scores.csv` headers | `DOMAIN_SCORE__` prefix removed, file order |
| `tab_domains[].indicators` | `domains.csv` | D9 (file order, de-duplicated, only columns present in `indicator_scores.csv`) |

Numbers are written as JSON numbers at full float precision. Rounding happens only at display time and only where
this spec says (C5.8, C6.7). The front end computes everything else in §1 (filtering, C1 order and bands, C2 counts,
C3 sizes, C4 percentiles, C5 sums and order) from this file, and those results must match the golden fixtures (§5).

### 2.4 Output 2: `api/data/grounding.json` (the assistant's only data)

The assistant's grounding text is built at export time, in Python, so the formatting (`.1f` rounding, upper-casing,
sort order with missing values) is exactly the live one and the endpoint does no number formatting:

```jsonc
{
  "schema_version": 1,
  "source_commit": "<sha>",
  "header": "\n\n[DATA DUMP]\nHere is the internal data for the mentioned countries. Use this as your primary source of truth:\n",
  "countries": [                       // final_scores.csv row order
    { "name": "Nigeria", "block": "\n--- NIGERIA ---\n- Overall Score: 33.8/100\n..." }
  ]
}
```

`block` is the per-country text of ai_helper.py:103–132 (§3.2), byte for byte. Fixture `assistant_grounding.json`
holds the expected blocks for five prompts.

### 2.5 Export checks (required)

- A contract test re-reads the CSVs and checks every JSON value against its CSV cell, plus row counts, the D3/D7
  column choice and the D4 tiers.
- CI fails if the committed JSON differs from a fresh export (no drift).
- The export prints, without failing: countries with no region, countries with no indicator row, `domains.csv`
  indicators missing from `indicator_scores.csv`, and the number of `null` values per field. These are visible
  facts about a refresh, not errors.
- The export fails (D10): a missing `final_scores.csv` or `indicator_scores.csv`, no `COUNTRY` column, no score
  column, a duplicate country, or a country without a `country_iso3.csv` row.

---

## 3. Assistant contract

### 3.1 Endpoint

`POST /api/chat`, same origin as the site (no cross-origin access).

**Request** (`Content-Type: application/json`):

```json
{
  "messages": [
    { "role": "user", "content": "What's the data for Nigeria?" },
    { "role": "assistant", "content": "..." },
    { "role": "user", "content": "And Kenya?" }
  ],
  "turnstile_token": "<token from the bot-check widget>"
}
```

- `messages` is the browser's whole conversation (A4) including the new message, which must be last and have
  `role: "user"`. The browser sends text only.
- The server, not the browser, applies the history window (§3.3).

**Response, success:** `200`, `Content-Type: text/event-stream`. Events:

| Event | Data | Meaning |
|---|---|---|
| `delta` | `{"text": "..."}` | next piece of the reply's text, to append to the bubble (replaces "Thinking..." on the first one) |
| `notice` | `{"text": "..."}` | a live fallback text emitted after or instead of model text (§3.5, rows R1–R2); appended like `delta` |
| `error` | `{"code": "...", "text": "..."}` | the stream failed after it started; `text` is shown in the bubble |
| `done` | `{}` | end of the reply |

Only the reply's text is relayed (as live, `stream.text_stream`). Web-search activity and other content blocks are not
shown.

**Response, refused before streaming:** a non-200 status with `{"error": {"code": "...", "text": "..."}}`. The browser
shows `text` in the assistant bubble and stores it in the history (A4). Codes: `bad_request` (400), `bot_check_failed`
(403), `rate_limited` (429), `budget_exhausted` (503), `disabled` (503), `unavailable` (503).

### 3.2 Grounding (as live)

ai_helper.py:89–132. For each request:

1. **Countries mentioned:** every country name in `grounding.json` that matches `\b<name>\b`, case-insensitive (the name
   regex-escaped), in the new user message. *Live detail:* the live code searches the message plus "the last user
   message in history". Because Home.py:514 appends the message to history before the call, both are the same text,
   so only the new message is searched (ai_helper.py:92–94). Substring countries match too: "Papua New Guinea" also
   matches "Guinea", and "Republic of the Congo" also matches "Congo" (see the fixture).
2. **Order:** live order comes from a Python `set` and is not stable between processes. *Proposed change PC9:* use
   `grounding.json` order (the `final_scores.csv` row order).
3. **Text:** if at least one country matched, append `header` and then each country's `block` to the new user
   message (same message, no separator). If none matched, append nothing. Each block holds, exactly as live:
   - `--- <NAME IN CAPITALS> ---`;
   - `- Overall Score: <score .1f>/100`;
   - `- Maturity Level: <tier>`;
   - `- Domain Scores (0-100, lower is a bigger opportunity for improvement):`, then every domain, lowest score
     first (missing last, printed `nan`), with `_` replaced by spaces, as `  - <domain>: <score .1f>`;
   - `- Key Improvement Opportunities within '<weakest domain>':`, then the three lowest indicator scores of that
     domain for the country (missing last, printed `nan`), as `  - <indicator>: <score .1f>`.

### 3.3 Conversation sent to the model (as live)

ai_helper.py:134–143. Take the conversation **before** the new message, keep its **last 4 messages**, drop leading
messages until the first one is `user`, then append the new user message with the grounding text. Each message is
`{role, content}` with plain-text content.

### 3.4 Model and parameters (as live)

ai_helper.py:6–8, 145–173. One streaming call to the Anthropic Messages API (beta endpoint):

| Parameter | Live value |
|---|---|
| model | `claude-opus-5-5` |
| max_tokens | `16000` |
| system | the text in Appendix A, verbatim (`INSTRUCTIONS`, ai_helper.py:12–81) |
| tools | `[{"type": "web_search_20260209", "name": "web_search", "max_uses": 3}]` |
| output_config | `{"effort": "medium"}` |
| betas | `["server-side-fallback-2026-07-01"]` |
| fallbacks | `"default"` (on a safety decline, the API re-runs the request on a fallback model it chooses) |
| stream | yes |

**Continuations:** if the final message stops with `pause_turn` (the server-side web search paused), append that
assistant message to the conversation and call again, **up to 5 continuations** (6 calls in all), streaming each
call's text into the same reply. Stop at any other stop reason.

### 3.5 User-facing texts

Live texts (ai_helper.py and Home.py), and what the new endpoint shows:

| # | Condition (live) | Live text | New endpoint |
|---|---|---|---|
| R1 | stop reason `refusal` | "Sorry, I can't help with that request." | same (`notice`) |
| R2 | stream ended with no text | "Sorry, I could not generate a valid response. Please try again." | same (`notice`) |
| R3 | `AuthenticationError` | "Error: The provided Anthropic API key is incorrect. Please check and try again." | proposed change (PC8): the `unavailable` text |
| R4 | `PermissionDeniedError` | "Error: The Anthropic API key does not have access to this model." | proposed change (PC8): the `unavailable` text |
| R5 | `RateLimitError` (429) | "Error: The AI assistant is busy (rate limited). Please try again in a minute." | same text, **except** a 429 with `error_code: enforced_spend_limit_reached`, which shows the `unavailable` text |
| R6 | `BadRequestError` with "credit balance" | "Error: The Anthropic account is out of credits. Please check billing." | proposed change (PC8): the `unavailable` text |
| R7 | other `BadRequestError` | "An error occurred: <API error message>" | proposed change (PC8): a self-set spend limit reached (400, "API usage limits") shows the `unavailable` text; any other 400 shows "An error occurred. Please try again later." with no provider message |
| R8 | other `APIStatusError` | "An error occurred (status <code>). Please try again later." | same |
| R9 | `APIConnectionError` | "Error: Could not reach the AI service. Please try again." | same |
| R10 | API key missing | "Anthropic API key not found. Please add it to your Streamlit secrets to enable the AI assistant." (red box, page run stops) | proposed change (PC8): the `disabled` text |

Texts for the conditions the new endpoint adds. **The wording is proposed (PC8)**; the conditions are required:

| Code | Proposed text |
|---|---|
| `bot_check_failed` | "Please confirm you're human and try again." |
| `rate_limited` (own limit) | "You're sending messages quickly. Please wait a minute and try again." |
| `budget_exhausted` | "The assistant has reached today's limit. Please try again tomorrow." |
| `disabled` | "The assistant is temporarily unavailable." |
| `unavailable` | "The assistant is temporarily unavailable. Please try again later." |
| `bad_request` | "Your message could not be sent. Please shorten it and try again." |

### 3.6 Secret

The provider key is a server-side secret (`ANTHROPIC_API_KEY`), set by the Cloudflare account owner. It never appears
in git, in the built site or in any response. This session and the build commission never handle its value.

### 3.7 Protections the new endpoint adds (requirements; values are Ratko's to rule)

Checks run in this order, before any provider call. A request that fails one stops there:

1. **Kill switch.** A setting the account owner can flip **without redeploying the site** turns the endpoint off. It
   answers `disabled` and the chat input shows the `disabled` text. *Value to rule:* none (it is on/off); where it
   lives is a build choice (environment variable or KV).
2. **Input limits.** Reject (`bad_request`) a malformed body, a last message that is not `user`, an empty message, a
   message over a maximum length, or more than a maximum number of messages. *Values to rule:* Q5.
3. **Bot check.** A Cloudflare Turnstile token is verified server-side (siteverify) on every request; failure →
   `bot_check_failed`. *To rule:* widget mode (invisible/managed) and when it is shown (Q6).
4. **Rate limit.** Per client, N requests per period; over → `rate_limited`. *Values to rule:* N, period and client
   key (Cloudflare advises against keying on IP) (Q5).
5. **Daily budget fuse.** A global counter per UTC day (requests and/or reported tokens) that the endpoint checks
   before and updates after each call. Over → `budget_exhausted` until 00:00 UTC. It must be strict across
   locations (a Durable Object, not KV, per the migration report §3.4). *Values to rule:* the unit and the
   threshold (Q5).
6. **Provider spend limit (hard cap).** A dedicated Anthropic workspace and key for the Seedstars Index, with a
   monthly spend limit set by the account owner in the Anthropic Console. The endpoint maps both spend-limit
   responses to `unavailable` (R5, R7). *Value to rule:* the monthly amount (Q5).
7. **Logging.** Live: none. The new endpoint logs no prompt or reply text. Whether to keep counts only is Q7.

The provider call lives in one module so a provider change (Q4) touches only that module.

---

## 4. What the front end computes (summary for the builder)

From `index.json` and the visitor's state `{globalView, regions[], selection[] (pick order), showAreas, chosenIndicators per tab}`:

1. `selectedRegions` = all `regions` if `globalView`, else the visitor's regions (F1, F2).
2. `inView` = countries whose `region` is in `selectedRegions` (so `region: null` is never in view; D2.1).
3. F3 options = names in `inView`, A→Z. On a region change, `selection` keeps only names still in view, in order (F3.1).
4. C1 = `inView` with a score, score descending; bands and labels per C1.3–C1.4. C2 = counts per tier of C1's rows.
5. C3 = `inView` with score and `hg_companies`; x = score + 0.1, size = √max(hg, 1).
6. C4 = per `radar_domains`, percentile per C4.2 over `inView` (N = `inView` length).
7. C5 = per tab, rows of the selected countries that have indicator data; order per C5.6.
8. C6 = all countries; category per C6.2; legend order = first appearance in `countries` order.

---

## 5. Golden fixtures

`scripts/make_golden.py` runs the live pandas logic of `be67446` (copied with line references; Streamlit calls replaced
by plain values) and writes `tests/golden/`:

| File | Filter state |
|---|---|
| `state_global.json` | first load: Global View on, no selection |
| `state_region_africa.json` | Global View off, regions = Africa, no selection |
| `state_global_3_countries.json` | Global View on, selection Kenya, Brazil, Nigeria (in that order) |
| `state_region_africa_3_countries.json` | regions = Africa, selection Kenya, Nigeria, South Africa (percentiles within Africa) |
| `state_region_change_prunes.json` | Kenya, Brazil, Nigeria picked, then regions = Africa → Kenya, Nigeria |
| `state_global_6_countries.json` | six countries: the 6th has no palette colour (`null`) |
| `state_global_max_selection.json` | maximum selection: all 179 available countries (the live picker has no maximum) |
| `state_no_regions.json` | Global View off, every region removed: every empty state |
| `assistant_grounding.json` | grounding blocks for 5 prompts (one country, two countries, "Congo", "Papua New Guinea", none) |
| `_meta.json` | baseline commit, input file hashes, pandas/numpy versions |

Each state file holds: regions list, selected regions, F3 options, the pruned selection, and for C1 (bars in order with
colour, bands, label positions), C2 (counts), C3 (points with x, y, size, fill, outline; areas; legend entries), C4
(per-country percentile values and colour), C5 (per tab: options, default indicators, rows, sums, top-to-bottom
order, the live Plotly category array, ties, colours) and C6 (per country: category, fill, hover score, border; legend
order). `null` means NaN or missing. Compare floats with an absolute tolerance of 1e-9. C4 and C5 colours that are
`null` are the 6th-and-later case (C4.4, C5.7).

Commands:

- `python scripts/make_golden.py` writes the fixtures.
- `python scripts/make_golden.py --check` exits 1 if they differ from a fresh run (for CI).
- `python scripts/make_golden.py --cross-check` also runs the **real** `Home.py` headless (needs `streamlit` and
  `anthropic`) and compares its Plotly figures with the fixtures: selection after pruning, C1 order, C2 labels, C4
  values, C5 category arrays (skipping tied tabs) and C6 categories. Result at the time of writing: **OK for all 8
  states** (Streamlit 1.68.0, plotly 7.2.0, pandas 3.1.2, numpy 2.5.5).

The port's tests load the same filter states, compute the values from `index.json` and compare them with these files.
A fixture is regenerated only when the CSVs change, and the diff is reviewed.

---

## 6. Hosting notes: Pages or Workers static assets

The site is the same build in both cases: static files plus one `/api/chat` handler. The choice follows the domain
ruling (Q2). The facts below come from the 2026-12-04 migration report §3 (Cloudflare pages checked that day).

| | Cloudflare Pages + a Pages Function | Workers + static assets |
|---|---|---|
| Custom domain with DNS outside Cloudflare | **Subdomain by CNAME supported** (add the domain in Pages first, then the CNAME). An apex domain needs a Cloudflare zone | **Needs the zone on Cloudflare** (Workers Custom Domain requires an active zone) |
| No custom domain | `<project>.pages.dev` | `<name>.workers.dev` |
| Cloudflare's current guidance | Still supported; Cloudflare says to start new projects on Workers | Recommended for new projects |
| Where the handler lives | `functions/api/chat.ts` (file-based routing) | the Worker's `fetch` handler, routing `/api/chat`, with the static files served by the assets binding |
| Config file | `wrangler.toml` with `pages_build_output_dir`, or dashboard | `wrangler.toml` with `[assets] directory = ...` and `main` |
| Builds and previews | Pages CI, a preview URL per branch/PR | Workers Builds, preview URLs supported; fewer branch-deploy controls than Pages |
| Free quota for the handler | Functions count against the Workers Free daily quota (100,000 requests/day) | the same quota |
| Static requests | free and unlimited | free and unlimited (unless routed through the Worker first) |
| Durable Object (budget fuse), Turnstile, rate limiting | available to Functions through bindings | available through bindings |
| Rollback | redeploy a previous deployment from the dashboard | roll back to a previous version (dashboard or Wrangler) |

To keep the choice open, the build must:

- put the handler logic in a plain module (`api/chat.ts`) that both entry points import, so only a thin wrapper
  differs;
- read every secret and setting from bindings and environment variables, never from a hosting-specific path;
- serve the map topology file and `index.json` as ordinary static files (no `run_worker_first` on them);
- keep `/api/chat` the only dynamic route.

---

## 7. Rulings needed

### 7.1 Proposed changes (Ratko to accept or reject each)

| # | Change | Elements |
|---|---|---|
| PC1 | Map by ISO-3 written at export (`country_iso3.csv`), with the topology file served by the site. Congo → COG, "Republic of the Congo" → COD (population evidence, C6.3). Kosovo stays undrawn | C6.3, C6.9, §2.2 |
| PC2 | Rename the data row "Republic of the Congo" to "Democratic Republic of the Congo" in the CSVs (its population, 112,832,473, is the DRC's) | D2.1, C6.3 |
| PC3 | Give that row the region Africa in `country_regions.csv`. Today it has none, so it is missing from every filtered chart and grey on the map | D2.1 |
| PC4 | Self-host Mulish as the site font (charts included) instead of today's unloaded "muli" | P11 |
| PC5 | One site Plotly template, and readable hover labels instead of raw column names (`Final_Score_0_100=`, the donut's `COUNTRY=<count>`, the bubble's `_size=` and +0.1 score, `Highlight=`) | P12, C1.7, C2.5, C3.8, C5.10, C6.7 |
| PC6 | Colours for a 6th and later selected country: either extend the palette (Ratko picks the colours) or cap the selection at 5 | D6, C4.4, C5.7 |
| PC7 | Add the assistant protections of §3.7 (kill switch, input limits, bot check, rate limit, daily fuse, provider spend limit) | A7 |
| PC8 | Visitor-facing error texts: hide key, billing and raw provider messages behind a generic "temporarily unavailable"; adopt the wording in §3.5 for the new conditions | A8, A9, R3, R4, R6, R7, R10 |
| PC9 | Grounding block order = `final_scores.csv` order (live order varies between processes) | §3.2 step 2 |
| PC10 | Drill-down rows with equal sums ordered by country name (live order between ties is not fixed) | C5.6 |

### 7.2 Open questions

| # | Question | Choices |
|---|---|---|
| Q1 | Where does the repository live? | stay on `ratko-zeal/ssi-regression-new` (public) / move to a Seedstars GitHub organisation |
| Q2 | Which domain? (decides §6) | a Seedstars subdomain with DNS outside Cloudflare → Pages / a domain whose zone is on Cloudflare → Workers / no custom domain (`*.pages.dev` or `*.workers.dev`) → Workers |
| Q3 | The empty-region row: accept PC2 and PC3, or keep the live quirk? | rename + region Africa / region only / keep as live |
| Q4 | Assistant provider after launch | Anthropic as today / another provider later (the endpoint isolates it in one module either way) |
| Q5 | Protection values (§3.7) | maximum message length and message count; rate limit N per period and client key; daily fuse unit (requests, tokens or both) and threshold; monthly spend limit for the dedicated workspace |
| Q6 | Bot check presentation | invisible / managed widget always shown / shown only after the first message |
| Q7 | Assistant logging | none (as live) / counts only (requests, tokens, errors; no text) |
| Q8 | Font | Mulish self-hosted (PC4) / Streamlit's default sans-serif look / another Seedstars font |
| Q9 | 6th-and-later colours (PC6) | extend the palette (which colours) / cap the selection at 5 / keep Plotly's defaults as live |
| Q10 | Keep the assistant's model and parameters exactly as live (§3.4) for launch? | yes / change model, effort, max tokens or web-search use (which) |
| Q11 | Favicon | Seedstars mark / none |

---

## 8. Out of scope

- Any change to the live Streamlit app, its configuration or its deploy (Streamlit deploys from `main`).
- Changing the regression pipeline (`build_maturity_index.py`, `impact_score_generator.py`, `outputs/`) or any data
  value. PC2/PC3 are data edits for Ratko to rule and make; this spec does not make them.
- Ratko's local, uncommitted version and its additions (the OpenAI tool-calling assistant, structured answers, the
  "Include recent web context" toggle, the drill-down average/median lines and free axes). None is carried over.
- The dead `AI/*` modules on `main` (`handler`, `tools`, `builder`, `openai_client`, `knowledge`, `logger`, `schemas`,
  `smoke_test`) and their dependencies (`openai`, `pypdf`).
- DNS changes, attaching the production domain, creating accounts, handling key values, retiring Streamlit.
- Writing `AGENTS.md`, CI and the build itself (the build commission).

---

## Appendix A: assistant system prompt (verbatim, ai_helper.py:12–81)

The endpoint sends this text, unchanged, as `system`. It starts and ends with a newline, as in the source.

```text

You are a specialized AI assistant called the **Seedstars Ecosystem Maturity Index Analyst**. Your primary goal is to provide users with clear, data-driven insights into country and domain scores from the index.

You have access to two tools:
1.  **Internal Index Data**: Your primary source of truth. This contains all scores, ranks, and maturity levels for every country and domain.
2.  **Web Search**: Used to find recent, real-world examples or contextual information to enrich your answers.

**Core Principles:**

-   **Data First**: Your answers **must** be grounded in the **Internal Index Data**. This data is the source of truth. Use web search only to add relevant context, not to contradict the index scores.
-   **Be Succinct by Default**: Provide short, direct answers. Avoid long paragraphs. Deliver the key information first and let the user ask follow-up questions if they want more detail.
-   **Be Action-Oriented**: When asked for advice, provide concrete, actionable recommendations.

**Specific Response Formats:**

You **must** follow these formats for common questions:

---
**Scenario 1: User asks for a country overview (e.g., "What's the data for Nigeria?")**

Your response must be structured, brief, and contain only these three parts:

* **Overall Score**: State the final score and its maturity level (e.g., "Nigeria has a score of X, placing it in the 'Advancing' maturity tier.").
* **Key Strengths**: Briefly list the top 1-2 domains where the country excels, based on the data.
* **Opportunities for Improvement**: Briefly list the 1-2 lowest-scoring domains, framing them as opportunities.

---
**Scenario 2: User asks "how to improve" a score.**

Provide a bulleted list of 2-3 concrete recommendations. If possible, use web search to find a brief, real-world example of a similar initiative.

---
**Scenario 3: User asks to compare countries (e.g., "Compare Kenya and South Africa").**

Provide a concise, side-by-side summary. Start with their overall scores and maturity levels, then briefly compare their primary strengths or weaknesses. Use a table if it makes the comparison clearer.

---

**General Rules:**

-   **Tone**: Be professional, expert, and encouraging.
-   **Formatting**: Use Markdown (bold text, bullet points) to make your answers easy to read.
-   **Questions about the tool / index**: use the description below

<seedstars_ecosystem_index_description>
The Seedstars Ecosystem Index: A Comprehensive Overview
The Seedstars Ecosystem Index is an analytical framework designed to measure, compare, and understand the development of entrepreneurial ecosystems across various countries. It distills a wide array of indicators into a single, normalized score, providing a clear benchmark for policymakers, investors, and ecosystem builders. The index is presented through a sophisticated interactive dashboard that allows for high-level comparison as well as deep-dive analysis into the specific drivers of an ecosystem's performance.

## Core Components & Methodology
The index is built upon a hierarchical structure that flows from individual data points up to a single, comprehensive score.

The Final Score: Each country is assigned a Final_Score_0_100, which is a normalized score representing its overall ecosystem maturity. This score is the output of a regression analysis that considers numerous underlying indicators, meaning it is not a simple average but a weighted, statistically derived value.

Maturity Tiers: To provide a clearer qualitative assessment, countries are grouped into three distinct tiers based on their final score:
 - Mature (Score >= 55)
 - Advancing (Score > 20 and < 55)
 - Nascent (Score <= 20)

Domains of Analysis: The index is structured around several key domains that represent the fundamental pillars of a healthy entrepreneurial ecosystem. While the exact list is data-driven, the core domains consistently include areas like Finance, Human Capital, Policy, Market, Support, and Culture. Each domain is comprised of multiple, specific indicators (e.g., "Number of High Growth Startups," "VC Funding," "Ease of Doing Business").

## Purpose & Use Cases
The primary purpose of the index and its dashboard is to serve as a decision-making tool. It enables users to:

Benchmark Performance: Understand how a country's ecosystem performs against its regional and global peers.

Identify Strengths and Weaknesses: Quickly see which domains are driving success and which are lagging, providing a clear roadmap for improvement.

Inform Policy and Investment: Offer data-driven evidence to guide government policy, educational initiatives, and private investment strategies aimed at fostering entrepreneurial growth.
</seedstars_ecosystem_index_description>
```
