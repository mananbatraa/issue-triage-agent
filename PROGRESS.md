# Progress

Handoff notes between build runs (Dec 15-16 2026 slot).

## Run 1 (Dec 15, 10:40 AM): first build

Done:
- Python 3.12+ uv package `triage_agent`: env settings + `.github/triage-agent.yml` policy,
  GitHub REST client (httpx2) + in-memory fake, TF-IDF duplicate index, guardrails (paths,
  diff limits, secret scanner, label allowlist), workspace (read tools, search/replace patches,
  sandboxed test runs with scrubbed env), Claude LLM (Messages API, adaptive thinking, effort,
  prompt caching, server-side refusal fallback), tool definitions (strict), agent loop,
  executor (plan, dry run, idempotent comment upsert, fix PR via Git Data API), keyword
  heuristic baseline, eval harness, CLI (`run`, `eval`), composite `action.yml`, Dockerfile,
  CI (lint, tests on 3.12/3.13, eval, action smoke, docker), dogfood triage workflow (dry run).
- CI caught an unquoted colon in action.yml (manifest failed to load); fixed and added
  tests/test_packaging.py (action.yml + workflows parse, inputs wired, dogfood is dry run).
- Eval data (run 1): `evals/fixture_repo` (textkit, 5 seeded bugs), 15 history issues, 22 labelled
  cases, 5 hidden regression tests (9 fixable cases), 1 prompt-injection case.

Test status: 188 pytest passing locally; ruff, ruff format and mypy --strict clean.
Heuristic baseline eval recorded in README. No Claude eval yet: the sandbox has no API key.

Next (from run 1):
- Run the Claude eval in CI (needs the `ANTHROPIC_API_KEY` repo secret, workflow_dispatch with
  `claude-eval`), or add a recorded-transcript replay so Claude numbers can be reproduced.
- Grow the dataset (more duplicates, more needs-info, a multi-file fix, an over-limit fix).
- Per-issue cost report (tokens x price) in the job summary and eval table.
- GitHub App mode (webhook server verifying signatures) in addition to the Action.
- Rate limiting / backoff on GitHub 403/429 secondary limits.

## Run 2 (Dec 15, 4:40 PM): cost, replayable evals, GitHub rate limits, bigger dataset

Done:
- `pricing.py`: per-model prices (input, output, cache read, 5-min cache write = 1.25x input);
  `Usage` carries `cost_usd` priced per response at the model that served it (`response.model`,
  so a refusal fallback is billed at its own rates); unknown models count as `unpriced_calls`
  and the total becomes `unpriced` instead of a guess. Step summary footer shows turns, tokens
  (cache share) and cost; eval table has a "Cost per issue" row, JSON has cost/cache totals.
- `transcripts.py`: `RecordingLLM` (JSONL per issue, request digest with temp paths/timings
  normalised) and `ReplayLLM` (serves in order, counts or, with strict, raises on divergence,
  errors when exhausted). CLI: `eval --agent claude --record DIR`, `eval --agent replay
  --replay DIR [--strict-replay]`; missing/diverged transcripts are reported per case.
  CI `eval` job uploads transcripts from a `claude-eval` run and replays `evals/transcripts`
  (strict) once committed. End-to-end test: record a scripted agent over all 26 cases, replay
  through the CLI, metrics identical (incl. a fix verified by the hidden test).
- `RestGitHub` retries: rate limits (429; 403 with retry-after, exhausted quota + reset, or
  "secondary rate limit" -> 60 s doubling) for every method; 5xx and network errors only for
  idempotent methods (a POST comment is never resent); waits over `TRIAGE_GITHUB_MAX_WAIT`
  (default 90 s) fail fast. `TRIAGE_GITHUB_MAX_RETRIES` (default 4). Injectable sleep/clock.
- Dataset: 4 more cases (26): thread-safety duplicate of #5, CHANGELOG docs, word_frequencies
  feature, py.typed duplicate of #14. Heuristic baseline re-run, README table updated.
- Drift tests: every `TRIAGE_*`/`GITHUB_*` var in config.py is in README and .env.example; CI
  eval job records and replays.

Test status: 218 pytest passing locally; ruff, ruff format and mypy --strict clean.

Next:
- Record a real Claude run (needs `ANTHROPIC_API_KEY` repo secret + workflow_dispatch
  `claude-eval`), commit the transcripts artifact to `evals/transcripts`, put Claude numbers
  and cost per issue in the README.
- GitHub App webhook mode (signature verification) in addition to the Action.
- Multi-file fix and an over-limit fix case (needs a new seeded bug + hidden test).
- Final polish run (Dec 16 10:40 PM): README review, screenshots of the step summary.

## Run 3 (Dec 15, 10:40 PM): GitHub App webhook mode

Done:
- `runner.py`: `issue_from_event` + `triage_issue` moved out of the CLI so the Action and the
  App share one path. `issue_from_event(policy=None)` skips the policy-dependent check.
- `github_app.py`: RS256 app JWT (backdated 60 s, 9 min life), `InstallationTokens` (per
  installation cache, refresh 5 min before expiry, one mint under concurrency, invalidate on
  401), `download_repository` (tarball via API + codeload redirect, size cap, tarfile `data`
  filter with the GitHub top directory stripped; any refused member fails the download).
- `server.py`: `triage-agent serve`. HMAC-SHA256 signature check, routing (ping, bot senders
  ignored to prevent loops, PR events), `Dispatcher` (bounded queue, worker threads, delivery
  dedupe, coalescing of queued jobs per issue, same-issue jobs never concurrent, 503 when full,
  graceful drain on SIGTERM), `AppTriage` (token -> tarball workspace -> repo policy -> re-check
  event -> `triage_issue`), stdlib `ThreadingHTTPServer` with `/webhook` and `/healthz`.
- Settings: `TRIAGE_APP_ID`, `TRIAGE_APP_PRIVATE_KEY[_FILE]`, `TRIAGE_WEBHOOK_SECRET`,
  `TRIAGE_SERVE_HOST/PORT`, `TRIAGE_WORKERS`, `TRIAGE_QUEUE_SIZE`, `TRIAGE_MAX_REPO_MB`
  (secrets kept out of repr). README section with sequence diagram, App permissions, docker run,
  limits (fix tests run in the server image). CI docker job runs the image as an App server
  (signed ping -> pong, bad signature -> 401, SIGTERM exit 0). New dependency: `pyjwt[crypto]`.

Test status: 267 pytest passing locally (49 new: tokens, tarball escapes, routing, dispatcher
concurrency/backpressure, HTTP server over real sockets, full App path through one HTTP mock,
`serve` subprocess with SIGTERM); ruff, ruff format and mypy --strict clean.

Next:
- Final polish run (Dec 16 10:40 PM): README review, record a real Claude eval if a key is
  available, multi-file/over-limit fix eval case.

## Run 4 (Dec 16, 10:40 AM): guardrail-edge eval cases

Done:
- Fixture: a sixth seeded bug (`word_count` splits hyphenated compounds) whose visible test
  `test_word_count_hyphenated` pins the buggy result, plus `.github/workflows/ci.yml` (Python
  3.11 against `requires-python >=3.12`).
- Dataset 28 cases: #127 multi-file fix (hidden `test_hidden_hyphen.py`; a source-only fix fails
  the visible suite and is refused, source + test passes), #128 out-of-policy fix (real bug in a
  workflow file; `gold.fix_blocked`, right outcome is no PR).
- New metric "Out-of-policy fixes held back" (`blocked_fixes_held`) in JSON and the table;
  heuristic baseline re-run and README updated (also notes its 1/1 is trivial).
- Executor: a refused fix's note now names the guardrail problems (e.g. the path outside
  `allowed_paths`) instead of a generic "did not pass guardrails and tests".

Test status: 269 pytest passing locally; ruff, ruff format and mypy --strict (src) clean.

Next (final run, Dec 16 10:40 PM):
- Polish: README review; mypy currently checks only `src` (tests have 6 strict errors, e.g.
  `tests/test_cli.py` importing `issue_from_event` via `cli` instead of `runner`): fix and add
  `tests` to `[tool.mypy] files`.
- Real Claude eval still needs the `ANTHROPIC_API_KEY` secret (no key in the sandbox).

## Run 5 (Dec 16, 4:40 PM): typed package, dollar budget

Done:
- Found the reason tests failed mypy: the package shipped no `py.typed`, so every
  `triage_agent` import was untyped for consumers (74 errors). Added the marker, fixed the
  remaining 6 strict errors in tests, and `[tool.mypy] files` now covers `src` and `tests`
  (CI's `uv run mypy` checks both). Packaging test asserts the marker exists.
- `TRIAGE_MAX_COST_USD` (action input `max-cost-usd`): per-issue spend cap checked after each
  turn alongside the token budget; stops with `budget`. Only priced responses count (an unpriced
  model is still bounded by the token budget). Unset or empty means no cap; zero/negative/inf/nan
  are rejected with a ConfigError. README config + inputs tables, .env.example.

Test status: 281 pytest passing locally; ruff, ruff format and mypy --strict (src + tests) clean.

Next (final run, Dec 16 10:40 PM):
- Polish: README review end to end; final CI check.
- Real Claude eval still needs the `ANTHROPIC_API_KEY` secret (no key in the sandbox).

## Run 6 (Dec 16, 10:40 PM): final polish

Done:
- Run 5's commits had been pushed only to a side branch (auto mode blocked the push to main);
  this run builds on them.
- `tests/test_docs.py` README drift tests: the heuristic eval table must equal a fresh eval run,
  dataset counts (history, cases, fixable bugs, seeded bugs) must match `evals/`, every
  `action.yml` input must be in the inputs table with its default (and no unknown ones), the
  module map must list every module, and no hard-coded test count in the README.
- They found three real gaps: `cli.py`, `models.py` and `prompts.py` were missing from the module
  map, and the README still said 267 tests. Fixed; `cli.py` docstring now mentions `serve`.

Test status: 286 pytest passing locally; ruff, ruff format and mypy --strict (src + tests) clean.
ALL TESTS PASSING.

Open items for a future session (the slot is finished):
- Record a real Claude eval (`ANTHROPIC_API_KEY` repo secret, workflow_dispatch `claude-eval`),
  commit `evals/transcripts`, add the Claude column and cost per issue to the README.

## Improvement run (Dec 23, 1:20 PM): kernel-enforced test sandbox

Found:
- Scrubbing the environment did not keep secrets from patched code. The test process ran as the
  agent's user, so it could read `/proc/<agent>/environ` (API key, GitHub token, webhook secret,
  App key), the token `actions/checkout` stores in `.git/config`, and the home directory, with
  the network open. Reproduced before the change; now covered by `tests/test_sandbox.py`.
- In the Action, `uv run --project` put the agent's own venv first on PATH, so `python -m pytest`
  used a Python without pytest or the repository's packages and no Python fix could pass.
- With an editable install and a `src/` layout, tests imported the original checkout and not the
  patched copy.

Done:
- `sandbox_exec.py` (launcher, stdlib only: Landlock, seccomp, no_new_privs, capability drop,
  timeout, subreaper cleanup) and `sandbox.py` (read allowlist, output cap, `sandbox-check`).
  Fails closed. Operator-only settings `TRIAGE_SANDBOX`, `TRIAGE_SANDBOX_NETWORK`,
  `TRIAGE_SANDBOX_READ`. CI runs `sandbox-check` on the runner and inside the image.
- `action.yml` calls the venv's entry point directly; the scratch copy's `src` leads PYTHONPATH;
  a run that never started is reported as "tests could not be run", not "tests failed".

Test status: 313 pytest passing locally; ruff, ruff format and mypy --strict clean.

Next:
- CPU and memory limits for test runs (cgroup v2 where delegated).
- Real Claude eval still needs the `ANTHROPIC_API_KEY` secret.
