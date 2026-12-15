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
- Eval data: `evals/fixture_repo` (textkit, 5 seeded bugs), 15 history issues, 22 labelled
  cases, 5 hidden regression tests (9 fixable cases), 1 prompt-injection case.

Test status: 188 pytest passing locally; ruff, ruff format and mypy --strict clean.
Heuristic baseline eval recorded in README. No Claude eval yet: the sandbox has no API key.

Next:
- Run the Claude eval in CI (needs the `ANTHROPIC_API_KEY` repo secret, workflow_dispatch with
  `claude-eval`), or add a recorded-transcript replay so Claude numbers can be reproduced.
- Grow the dataset (more duplicates, more needs-info, a multi-file fix, an over-limit fix).
- Per-issue cost report (tokens x price) in the job summary and eval table.
- GitHub App mode (webhook server verifying signatures) in addition to the Action.
- Rate limiting / backoff on GitHub 403/429 secondary limits.
