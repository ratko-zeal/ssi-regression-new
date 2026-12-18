# Seedstars Index static site

The static site and the assistant endpoint that replace the Streamlit app. Behaviour:
`docs/site-parity-spec.md` and the rulings on it. Rules for changing this repository: `AGENTS.md`.

| Path | What |
|---|---|
| `scripts/export_site_data.py` | CSVs → `site/public/data/index.json`, `api/data/grounding.json`, `tests/fixtures/index_uncorrected.json` |
| `data/country_iso3.csv`, `data/corrections.csv` | hand-maintained data the export applies (ISO-3 for the map; ruled corrections). The source CSVs are not edited |
| `site/` | React + TypeScript + Vite + Plotly.js front end |
| `api/chat.ts` | `POST /api/chat`, a plain module; `api/worker.ts` is the Cloudflare Worker entry |
| `tests/` | data contract tests (pytest) and the golden fixtures; front-end tests sit beside the code (`*.test.ts`) |

## Local development (no account needed)

```sh
python -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/export_site_data.py     # after any CSV or data/ change; commit the JSON
npm ci
npm run dev                                      # Vite dev server; /api is proxied to wrangler dev
npm run build && npx wrangler dev                # the built site and the endpoint, as deployed
```

## Checks (CI runs all of them)

```sh
.venv/bin/python scripts/make_golden.py --check
.venv/bin/python scripts/export_site_data.py --check
.venv/bin/python -m pytest -q tests
npm run typecheck && npm run lint && npm test && npm run build
python3 scripts/check_offlimits.py origin/main
```

A CSV refresh needs no code change: run the export (and `make_golden.py` if the CSVs the live app reads changed),
review the JSON diff, commit it.
