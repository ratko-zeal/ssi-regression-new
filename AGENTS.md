# AGENTS.md: rules for working in this repository

This file is the rulebook for anyone, person or agent, who changes this repository. Where a commission, a ticket or a
chat message disagrees with this file, this file wins until Ratko changes it by a merged PR.

## 1. What this repository is

- **One owner.** Ratko Ivanović (`ratko-zeal`) is the only person who merges, and the only person who pushes to `main`.
- **A live app on `main`.** Streamlit Community Cloud deploys `streamlit_app/Home.py` from `main`. Anything merged to
  `main` that touches the app's files reaches the public page within minutes.
- **A public site in progress.** The static Seedstars Index site (`site/`, `api/`, `scripts/export_site_data.py`)
  replaces the Streamlit app. Its behaviour is defined by `docs/site-parity-spec.md` and the fixtures in
  `tests/golden/`.
- **A public repository.** Everything committed is world-readable, including history.

## 2. Paths that are off limits while Streamlit is live

No branch changes these paths, unless Ratko asks for that specific change in writing (a ticket or a commission that
names the file):

| Path | Why |
|---|---|
| `streamlit_app/` (all of it: `Home.py`, `AI/`, `data/`, `logos/`, `knowledge/`, `requirements.txt`) | the live app and the data it reads |
| `.streamlit/` | the live app's theme and secrets |
| `requirements.txt` (root), `Dockerfile`, `apprunner.yaml` | the live app's install and deploy |
| `build_maturity_index.py`, `impact_score_generator.py`, `outputs/`, `Input_scores.csv`, `domains.csv` (root) | the regression pipeline and its data; data values change only through their own commission |

A data correction the site needs (for example a country's ISO-3 code or a ruled rename) lives in a separate file
outside these paths and is applied by the export step. The source CSVs stay as they are.

The site may **read** `streamlit_app/data/*.csv` and `streamlit_app/logos/*` (the export step and the build copy what
they need). Reading is not changing.

Never commit, print or read: `.streamlit/secrets.toml`, any `.env` or `.dev.vars` file, any API key or token, or
`streamlit_app/data/app/app.log.jsonl`. A secret that reaches git is treated as leaked: tell Ratko at once so the key
is rotated. Rewriting history does not undo a push to a public repository.

## 3. Branches and pushes

- Work happens on a **feature branch** cut from the current `origin/main`, named `<type>/<short-topic>`
  (`feat/`, `fix/`, `chore/`, `docs/`, `test/`). One branch, one purpose, one PR.
- Agents push **only their own feature branches**. Nobody but Ratko pushes to `main`, force-pushes a branch someone
  else is using, deletes a remote branch they did not create, or merges a PR.
- A branch that depends on an unmerged PR says so in its PR description ("stacked on #N") and is rebased onto `main`
  once #N merges.
- Work from a worktree or a clean clone. Never work in, stash in or reset a checkout that holds someone else's
  uncommitted changes.
- No `git push --force` on a branch with an open PR under review, except `--force-with-lease` after a rebase that the
  PR description records.

## 4. What counts as evidence

A claim in a PR ("tests pass", "matches the live app", "no drift") counts only when it is backed by one of these:

1. **CI on the PR.** The GitHub Actions run for the PR's head commit, green, is the evidence for everything CI checks.
   A local run is a convenience, not evidence: say it was local if you quote one.
2. **A check that can report a failure.** A check counts only if it has been seen to fail. When you add or change a
   check, show in the PR that it fails on a broken input (for example: change one fixture value or one JSON value
   locally, run the check, quote the failure, then revert). A test that cannot fail, a `|| true`, a skipped job or a
   `continue-on-error` is not evidence and does not go into CI.
3. **A reproducible command with its output.** For what CI cannot check (a preview URL, CPU time per request, a
   phone layout), quote the command or the steps, the commit, the date and the output or a screenshot.

What is **not** evidence: "should work", a passing run on a commit other than the PR head, a check that was not run,
a summary by another agent that does not include the output.

### Checks CI must run once the site exists

| Check | Fails when |
|---|---|
| `python scripts/make_golden.py --check` | the committed golden fixtures differ from a fresh run of the live logic |
| export drift (`scripts/export_site_data.py --check`) | the committed `site/public/data/index.json` or `api/data/grounding.json` differs from a fresh export |
| data contract tests (pytest) | any JSON value differs from its CSV cell, or row counts, column choice or tiers are wrong |
| golden-fixture tests (front end) | a value the front end computes differs from `tests/golden/` beyond 1e-9 |
| typecheck, lint, unit tests, build | as usual |
| off-limits guard | the PR changes a path in §2 |

A PR may not remove or weaken one of these checks without saying so in its first line, and Ratko decides.

## 5. Pull requests: review and merge

- **Every change reaches `main` through a PR**, opened against `main`, with:
  - what it changes and why, in a few lines;
  - the spec items it implements (`C1.3`, `PC6`, ...), when there are any;
  - the evidence (§4): which CI checks cover it, plus anything CI cannot check;
  - what the spec or the rulings did not decide, and what was chosen.
- **Small.** One chart, one endpoint concern, one config change. A PR that mixes the site with anything in §2 is
  closed.
- **Review.** Ratko reviews every PR. An agent may review another agent's PR and comment, but a review by an agent is
  advice, not approval. The author answers every review comment, by a change or by a reply.
- **Merge.** Ratko merges, and only with CI green on the head commit. Squash or merge commit is Ratko's choice.
- **After merge.** The author confirms CI on `main` is green; if it is not, the author opens a fix PR at once.

## 6. Visible behaviour and data

- The site behaves as `docs/site-parity-spec.md` says, with the rulings recorded for it. Where the spec and the
  rulings do not decide something a visitor would see, ask before building it; do not guess.
- The export step never changes a data value. A refreshed CSV must flow through with no code change: domains,
  indicators, regions and countries are read from the files, never listed in code.
- Golden fixtures are regenerated only when the CSVs change, and the diff is part of the PR.

## 7. Accounts, keys and deployment

- Agents never create accounts, never handle key values and never set secrets. Anything that needs the Cloudflare
  dashboard, the Anthropic console or GitHub settings goes to Ratko as exact steps.
- Local development (`wrangler dev`, the Vite dev server) needs no account and no real key.
- Production configuration (limits, kill switch, model) lives in one config file in git, except secrets, which live
  only in the hosting provider's secret store.
