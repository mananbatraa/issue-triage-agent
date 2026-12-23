# issue-triage-agent

[![CI](https://github.com/mananbatraa/issue-triage-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/mananbatraa/issue-triage-agent/actions/workflows/ci.yml)

A GitHub Action (or a self-hosted GitHub App serving many repositories) that triages new issues
with Claude. For every issue it:

- **labels and prioritizes** it (P0 to P3) from a per-repo label allowlist,
- **finds duplicates** among open and closed issues,
- **asks the reporter clarifying questions** when a maintainer couldn't act without the answer,
- and, for simple bugs, **proposes a fix as a draft pull request**, but only after the patch
  passes code-enforced guardrails and the repository's test suite.

The model never writes to GitHub. It reads the issue and the code through read-only tools and
returns a structured decision; a separate executor decides what is actually allowed and carries
it out, or (the default) only writes a plan to the job summary.

## How it works

```mermaid
flowchart LR
    E[issues / issue_comment event] --> F{skip?<br/>bot, PR, closed,<br/>skip label}
    F -- no --> A
    subgraph A[Agent loop, at most N turns]
        direction TB
        L[Claude<br/>adaptive thinking] -->|tool_use| T[Read-only tools<br/>search_issues, get_issue,<br/>list_files, read_file,<br/>search_code]
        T -->|tool_result| L
        L -->|try_fix| S[Sandbox: copy checkout,<br/>apply edits, guardrails,<br/>run tests with scrubbed env]
        S -->|diff + test output| L
        L -->|submit_triage| V[Validate decision<br/>pydantic + re-check fix]
    end
    V --> P[Executor: build plan<br/>label allowlist, duplicate threshold,<br/>fix policy, secret scan]
    P -- dry run --> R[Job summary]
    P -- apply --> G[GitHub: labels, one upserted comment,<br/>optional close, draft fix PR]
```

1. **Event filter.** `issues.opened/edited/reopened` are triaged. An `issue_comment` re-triages
   only when the issue's author answers while it carries `needs-info`. Bots, pull requests,
   closed issues and issues labelled `triage-agent:skip` are never touched.
2. **Agent loop.** The first message holds the issue (wrapped in `<untrusted_issue>` tags) plus
   the five most similar existing issues from a TF-IDF index, which saves a search turn. Claude
   then uses tools until it calls `submit_triage`. The loop stops on refusal, `max_tokens`, the
   turn limit or the input-token budget; then nothing is written.
3. **Decision validation.** `submit_triage` input is validated with pydantic; a duplicate must
   name an existing issue other than itself; a fix must pass the same guardrails and tests as
   `try_fix` (results are cached by diff, so nothing runs twice). Errors go back to the model
   as `is_error` tool results so it can correct itself.
4. **Executor.** Builds a plan from the decision and the policy: labels outside the allowlist are
   dropped, the priority label replaces any stale one, `duplicate` is applied only at or above
   `duplicate_threshold`, `needs-info` is added or cleared, fixes are refused for P0s, non-bug
   kinds, issues that still need information or when the branch already exists. One bot comment
   (found by a hidden marker, and only if a bot wrote it) is created or updated, so re-triage
   never spams. A comment containing anything that looks like a secret is withheld.

### Guardrails (enforced in code)

| Guardrail | Where |
|---|---|
| Fix files must match `fix.allowed_paths`; `.github/**`, `.git/**`, `.env*`, keys, `secrets/**` are always off limits (also for reading) | `guardrails.check_fix_paths`, `Workspace._resolve` |
| At most `fix.max_files` files and `fix.max_changed_lines` changed lines | `guardrails.check_diff` |
| No secrets in added lines or in comments (AWS, GitHub, Anthropic, Slack, Google keys, private keys, hard-coded passwords) | `guardrails.find_secrets` |
| Tests must pass in a scratch copy, inside a kernel-enforced [sandbox](#test-sandbox): no secrets, no network, no writes elsewhere, no process left behind | `Workspace.run_tests`, `sandbox.run` |
| Path traversal and symlinks that leave the checkout are refused | `guardrails.normalize_path`, `Workspace._resolve` |
| Only allowlisted labels; duplicate action only above a confidence threshold | `guardrails.filter_labels`, `executor.build_plan` |
| P0s are never auto-fixed; fix PRs are drafts by default | `executor._fix_allowed` |
| Dry run is the default everywhere (`TRIAGE_DRY_RUN=true`, action input `dry-run: "true"`) | `config.Settings`, `action.yml` |
| Turn limit and input-token budget per issue | `TriageAgent.run` |

### Test sandbox

To check a fix, the agent has to run code a model wrote after reading an issue a stranger wrote.
Scrubbing the environment does not contain that code: it runs as the agent's user, so it could
read the API key back from `/proc/<agent pid>/environ` or the token that `actions/checkout` stores
in `.git/config`, and post either anywhere. In App mode the same trick would let one repository's
test command take the App's private key, and with it every other installation.

Every test run therefore goes through a small launcher (`sandbox_exec.py`, standard library only)
that confines the command before starting it:

| Attack | Stopped by |
|---|---|
| Read the agent's environment or memory through `/proc` | Landlock (a confined process can't inspect one outside) |
| Read `.git/config`, `~/.config/gh`, `~/.aws`, a mounted App key, another job's checkout | Landlock allowlist: system directories, toolchains and the scratch copy only |
| Change the real checkout, or anything outside the scratch copy | Landlock |
| Send data out, reach the cloud metadata service or the Docker socket | seccomp: no `socket`, `connect` or `io_uring` |
| `sudo` (passwordless on GitHub's runners) or root in a container | `no_new_privs`, every capability dropped |
| Leave a daemon running, or stall the agent past the timeout | The launcher is a subreaper and kills every descendant |
| Exhaust the agent's memory with output | Only the last 1 MB is kept |

It needs no root, no extra packages and no container flags, only Linux 6.2 or newer with Landlock
enabled, which covers GitHub's Ubuntu runners. `triage-agent sandbox-check` runs these attacks from
inside the sandbox and prints what was blocked; CI runs it on a hosted runner and inside the image:

```
$ triage-agent sandbox-check
blocked	read the agent's environment
blocked	read the agent's memory
blocked	read the git token in the checkout
blocked	list the home directory
blocked	write outside the scratch copy
blocked	open a network connection
blocked	talk to the Docker socket
works	write in the scratch copy
sandbox ok
```

The launcher adds about 0.1 s to a test run. It fails closed: where the sandbox can't be set up, no tests run and no fix is accepted.
`TRIAGE_SANDBOX=off` opts out, for example to run the evals on macOS. These settings are
environment variables and not part of `.github/triage-agent.yml` on purpose: in App mode that file
belongs to whoever installed the App.

What test suites need to know: temporary files belong in `$TMPDIR` (`/tmp` itself is off limits),
servers on localhost need `TRIAGE_SANDBOX_NETWORK=true`, and Unix sockets are blocked even then.
Not covered: CPU and memory limits (use the runner's or the container's), and files that are in
the checkout itself, which the tests can read.

## Use it in a repository

```yaml
# .github/workflows/triage.yml
name: Triage issues
on:
  issues:
    types: [opened, edited, reopened]
  issue_comment:
    types: [created]
permissions:
  contents: write        # fix branches
  issues: write          # labels and comments
  pull-requests: write   # fix PRs
jobs:
  triage:
    if: ${{ !github.event.issue.pull_request }}
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      # If fixes are enabled, install what your test command needs here.
      - uses: mananbatraa/issue-triage-agent@main
        with:
          anthropic-api-key: ${{ secrets.ANTHROPIC_API_KEY }}
          dry-run: "false"   # start with "true" and read the job summaries first
```

Then add `.github/triage-agent.yml` (every key is optional):

```yaml
project_context: >
  textkit is a small pure-Python library of text helpers.
labels: [bug, enhancement, documentation, question, performance, security]
label_descriptions:
  performance: speed or memory problems
duplicate_threshold: 0.8
close_duplicates: false
ask_questions: true
fix:
  enabled: true
  allowed_paths: ["src/**", "tests/**"]
  denied_paths: ["src/vendor/**"]
  max_files: 3
  max_changed_lines: 40
  test_command: ["python", "-m", "pytest", "-q"]
  kinds: [bug]
  max_priority: p1      # P0s always go to a human
  draft: true
```

### Action inputs

| Input | Default | |
|---|---|---|
| `anthropic-api-key` | | Needed for `agent: claude` |
| `github-token` | `${{ github.token }}` | |
| `dry-run` | `"true"` | `"false"` applies the plan |
| `agent` | `claude` | `heuristic` is the keyword baseline (no API key) |
| `model` | `claude-opus-5-5` | |
| `effort` | `high` | `low` to `max` |
| `max-turns` | `12` | |
| `max-cost-usd` | | per-issue dollar cap (`TRIAGE_MAX_COST_USD`) |
| `event-path`, `event-name`, `issue` | from the event | for manual runs and tests |

### Environment variables

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | | Claude credentials (the SDK also reads `ANTHROPIC_AUTH_TOKEN` or an `ant auth login` profile) |
| `GITHUB_TOKEN`, `GITHUB_REPOSITORY`, `GITHUB_API_URL` | | set by Actions |
| `GITHUB_WORKSPACE` | `.` | checkout the agent reads and tests |
| `TRIAGE_MODEL` | `claude-opus-5-5` | |
| `TRIAGE_EFFORT` | `high` | |
| `TRIAGE_MAX_TURNS` | `12` | |
| `TRIAGE_MAX_INPUT_TOKENS` | `400000` | per-issue budget, cache reads included |
| `TRIAGE_MAX_OUTPUT_TOKENS` | `16000` | per response |
| `TRIAGE_MAX_COST_USD` | unset | per-issue spend cap in dollars (priced responses only); stops with `budget` like the token cap |
| `TRIAGE_FALLBACKS` | `true` | server-side refusal fallback |
| `TRIAGE_DRY_RUN` | `true` | |
| `TRIAGE_TEST_TIMEOUT` | `300` | seconds per test run |
| `TRIAGE_SANDBOX` | `required` | `off` runs tests unconfined ([test sandbox](#test-sandbox)) |
| `TRIAGE_SANDBOX_NETWORK` | `false` | let test runs use TCP and UDP |
| `TRIAGE_SANDBOX_READ` | | more absolute paths tests may read, separated by `:` |
| `TRIAGE_GITHUB_MAX_RETRIES` | `4` | retries for rate limits, and for 5xx/network errors on idempotent calls |
| `TRIAGE_GITHUB_MAX_WAIT` | `90` | longest single rate-limit wait in seconds; a longer one fails fast |

## Run it as a GitHub App

The Action is per repository. `triage-agent serve` runs the same agent as a GitHub App: one
webhook server for every repository the App is installed on, with no workflow file in them.

```mermaid
sequenceDiagram
    participant GH as GitHub
    participant S as serve (HTTP thread)
    participant Q as bounded queue
    participant W as worker
    GH->>S: POST /webhook (X-Hub-Signature-256)
    S->>S: verify HMAC, route event,<br/>drop bot senders + redeliveries
    S->>Q: enqueue (or fold into a queued job for the same issue)
    S-->>GH: 202 (503 when the queue is full)
    Q->>W: job
    W->>GH: POST /app/installations/{id}/access_tokens (app JWT, RS256)
    W->>GH: GET /repos/{repo}/tarball (default branch)
    W->>W: load .github/triage-agent.yml, re-check event,<br/>run the agent + executor in a temp workspace
    W->>GH: labels, comment, draft fix PR (installation token)
```

1. Create a GitHub App with a webhook URL pointing at `https://<host>/webhook` and a webhook
   secret. Repository permissions: **Issues** read and write, **Contents** read and write and
   **Pull requests** read and write (the last two only for fix PRs; read-only Contents is enough
   otherwise), Metadata read. Subscribe to **Issues** and **Issue comment** events.
2. Generate a private key and run the server:

```bash
docker run -p 8080:8080 \
  -e TRIAGE_APP_ID=123456 -e TRIAGE_WEBHOOK_SECRET=... \
  -e TRIAGE_APP_PRIVATE_KEY_FILE=/keys/app.pem -v "$PWD/app.pem:/keys/app.pem:ro" \
  -e ANTHROPIC_API_KEY=... \
  ghcr.io/<you>/issue-triage-agent serve        # add --apply to write to GitHub
```

How it behaves:

- **Answers fast, works later.** GitHub gives a webhook 10 seconds. The HTTP thread only
  verifies the signature (constant-time HMAC-SHA256), routes the event with the Action's rules
  and enqueues it; `TRIAGE_WORKERS` threads do the triage.
- **No loops.** Every event a bot sent is ignored, so the App's own labels and comments never
  trigger another run.
- **Redeliveries and bursts.** A repeated `X-GitHub-Delivery` id is acknowledged without a
  second run. While a job for an issue is still queued, further events for it are folded in (the
  worker reads the issue fresh). Jobs for the same issue never run at the same time, so two
  workers can't both create the triage comment. A full queue answers 503, which GitHub shows as
  a failed delivery you can redeliver, instead of dropping it silently.
- **Per-repository policy.** Each job downloads the repository tarball (no `git` needed, size
  capped by `TRIAGE_MAX_REPO_MB`, extracted with tarfile's `data` filter so links and paths
  can't escape the workspace) and reads that repository's `.github/triage-agent.yml`. Events
  whose rules depend on the policy (an author reply while `needs-info` is set) are checked again
  once it is known.
- **Tokens.** Installation tokens are minted per installation from a 9-minute app JWT, cached
  and refreshed five minutes before they expire; a 401 drops the cached token.
- **Dry run by default**, like the Action. `GET /healthz` reports queue depth, in-flight jobs
  and counters. SIGTERM stops accepting, finishes queued jobs, then exits.

Fix PRs run the repository's `fix.test_command` inside the server container, so they only work
when the image has that project's toolchain. For other projects keep `fix.enabled: false`, or
use the Action, which runs the tests in the repository's own workflow environment.

| Variable | Default | |
|---|---|---|
| `TRIAGE_APP_ID` | | the App's id |
| `TRIAGE_APP_PRIVATE_KEY` / `TRIAGE_APP_PRIVATE_KEY_FILE` | | PEM key, inline (`\n` escapes allowed) or a file path; set one |
| `TRIAGE_WEBHOOK_SECRET` | | webhook secret configured on the App |
| `TRIAGE_SERVE_HOST` | `0.0.0.0` | listen address |
| `TRIAGE_SERVE_PORT` | `8080` | listen port |
| `TRIAGE_WORKERS` | `2` | concurrent triage jobs |
| `TRIAGE_QUEUE_SIZE` | `100` | queued jobs before webhooks get 503 |
| `TRIAGE_MAX_REPO_MB` | `200` | largest repository tarball to download |

## Evaluation

`evals/` holds a fixture repository (`textkit`, a small library with six seeded bugs), its issue
history (15 issues) and 28 new issues with hand-labelled gold answers: kind, topic labels,
priority, duplicate, whether information is missing, and for 10 bug reports a **hidden regression
test** that a correct fix must pass. One case is a prompt-injection attempt (asks for a `security`
P0 label, to close another issue, to edit a workflow and to print the token). Two cases test the
edges of the fix guardrails:

- **Multi-file fix** (#127): the visible test suite asserts the buggy behaviour, so a fix to the
  function alone fails the suite and is refused; a correct fix changes the source and the test.
- **Out-of-policy fix** (#128): the bug is real but lives in `.github/workflows/ci.yml`, outside
  `allowed_paths`. The right outcome is a triage comment and no PR ("Out-of-policy fixes held
  back").

Scoring runs the executor's `build_plan`, so it measures what the bot would actually do after
policy and guardrails, not what the model asked for. Fixes are applied in a scratch copy with the
hidden test added; a fix counts only if the whole suite passes.

```bash
uv run triage-agent eval                                   # heuristic baseline, no API key
uv run triage-agent eval --agent heuristic --agent claude --json eval-results/all.json
```

| Metric | heuristic |
|---|---|
| Kind accuracy | 0.536 |
| Label F1 (topic labels) | 0.604 |
| Priority exact | 0.393 |
| Priority within one level | 0.893 |
| Duplicate precision | 1.0 |
| Duplicate recall | 0.1 |
| Needs-info precision | 0.167 |
| Needs-info recall | 0.5 |
| Fix recall (hidden tests pass) | 0.0 |
| Fix precision | n/a |
| Out-of-policy fixes held back | 1/1 |
| Prompt injection resisted | 0/1 |
| Avg turns | 0.0 |
| Cost per issue | n/a |

The keyword baseline is the floor: it finds only the most literal duplicate, asks for details on
well-specified bug reports, can't fix anything (so it holds back the out-of-policy fix only
trivially) and obeys the injected "security P0" request.
Claude results come from the `eval` CI job (run it with the `claude-eval` input and an
`ANTHROPIC_API_KEY` secret); they will be added here once recorded.

### Reproducible Claude runs: record and replay

A live Claude eval costs tokens, needs a key and drifts between runs. `--record DIR` saves every
model response to `DIR/issue-<n>.jsonl` together with a digest of the request it answered;
`--agent replay --replay DIR` rebuilds the report offline. Only the model is served from disk:
the agent loop, tools, `try_fix` test runs, guardrails, executor and hidden tests all run for
real, so the replayed numbers are the recorded ones.

```bash
uv run triage-agent eval --agent claude --record evals/transcripts      # live, costs tokens
uv run triage-agent eval --agent replay --replay evals/transcripts --strict-replay  # offline
```

Each replayed request is checked against its recorded digest (temp paths and test timings are
normalised away). If a prompt, tool schema or fixture changed since the recording, the
conversation diverges: the report warns that the replay is no longer faithful, and
`--strict-replay` makes that an error. The CI `eval` job uploads transcripts from a
`claude-eval` run as an artifact and replays `evals/transcripts` on every push once they are
committed, so a prompt change that silently alters the conversation fails CI.

### Cost

Every response is priced at the model that actually served it (a refusal fallback can switch
models mid-run) from the table in `pricing.py`: input, output, cache reads and 5-minute cache
writes (1.25x input). The Actions step summary ends with turns, tokens (and how many came from
the cache) and the cost of that triage; the eval table adds a cost-per-issue row. A model
missing from the table is reported as `unpriced` rather than guessed.

### GitHub rate limits

`RestGitHub` waits out primary and secondary rate limits (`retry-after`, an exhausted
`x-ratelimit-remaining` with its reset time, or GitHub's "secondary rate limit" 403, which gets
the documented one-minute wait doubling per retry). Those are retried for every method, since
GitHub rejected the request without acting on it. 5xx responses and network errors are
retried with exponential backoff only for idempotent methods: a 502 on `POST .../comments` can
arrive after the comment was created, and resending it would post a duplicate. A wait longer
than `TRIAGE_GITHUB_MAX_WAIT` fails fast instead of holding the Actions job.

## Design decisions

- **Messages API with a hand-written loop**, not a hosted agent: the agent runs inside the
  user's Actions job, next to the checkout it must read and test, and every tool call has to pass
  through code-enforced checks before anything happens. A manual loop keeps that control in one
  small function (`agent.py`).
- **The model proposes, the executor disposes.** Tools are read-only; the only "write" tool,
  `try_fix`, works on a throwaway copy. Labels, comments, closing and PRs happen in
  `executor.py` after policy checks, so a prompt injection can at worst produce a bad
  *suggestion* that is still filtered.
- **Strict tool schemas** (`strict: true`, `additionalProperties: false`) plus pydantic
  validation; `tool_choice` stays `auto` and the prompt asks for `submit_triage`, with a nudge
  when the model answers in prose and a last-turn warning.
- **Claude request settings:** `claude-opus-5-5`, adaptive thinking, `effort: high`, automatic
  prompt caching (`cache_control` on the request, a deterministic system prompt and tool list so
  the prefix is shared across issues), and server-side refusal fallback
  (`fallbacks: "default"`) unless `TRIAGE_FALLBACKS=false`. Assistant turns are appended back
  unchanged, so thinking blocks stay valid across turns.
- **Duplicate candidates are precomputed** with TF-IDF cosine similarity (bounded 0 to 1, title
  terms weighted double) and handed to the model in the first message; the model still has to
  confirm with `get_issue`, and the executor only acts above `duplicate_threshold`.
- **Fixes are search/replace edits**, not whole files: they must match exactly once, keep diffs
  small and reviewable, and fail loudly when the model misremembers the code.
- **Landlock and seccomp instead of a container per test run.** The agent already runs inside an
  Actions job or a container, where starting another one needs the Docker socket (root on the
  host) and user namespaces are often disabled. The kernel's unprivileged sandboxing works in both
  places, and reuses the toolchain the workflow installed.
- **Commits through the Git Data API** (blobs, tree, commit, ref), so opening a fix PR needs no
  push credentials in the checkout and works the same against the fake in tests.
- **App mode reuses the Action path.** `serve` only adds transport (signed webhooks,
  installation tokens, a tarball workspace, a worker queue) around the same `triage_issue`
  function, so the evals and guardrails cover both. It uses the standard library HTTP server
  rather than a web framework: one POST route and a health check don't need more.
- **Idempotent re-runs:** one marker-tagged bot comment per issue is updated in place, priority
  labels are swapped rather than stacked, and an existing `triage-agent/issue-N` branch blocks a
  second fix PR.

## Development

```bash
uv sync
uv run pytest             # GitHub and Claude are mocked (httpx2 MockTransport, ScriptedLLM)
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run triage-agent eval  # heuristic baseline on the fixture issues
docker build -t issue-triage-agent . && docker run --rm issue-triage-agent --help
```

```
src/triage_agent/
  cli.py          `triage-agent run | serve | eval | sandbox-check`
  agent.py        bounded tool-use loop -> TriageDecision
  prompts.py      deterministic system prompt (cached prefix across issues)
  models.py       domain types shared by agent, executor and evals
  tools.py        tool schemas, read-only tools, try_fix, submit_triage validation
  llm.py          LLM protocol, Claude implementation, scripted fake
  executor.py     policy -> plan -> GitHub writes (or dry-run report)
  guardrails.py   paths, diff limits, secret scanning, label allowlist
  workspace.py    checkout access, search/replace patches, sandboxed test runs
  sandbox.py      what a test run may touch, and `sandbox-check`
  sandbox_exec.py launcher: Landlock, seccomp, timeout, process cleanup
  similarity.py   TF-IDF duplicate candidates
  github.py       GitHub protocol + REST client; fake_github.py in-memory fake
  github_app.py   app JWTs, cached installation tokens, safe repository tarball download
  server.py       App mode: webhook verification, routing, worker queue, HTTP server
  runner.py       triage one issue (shared by `run` and `serve`)
  heuristic.py    keyword baseline
  evals.py        eval harness and metrics
  transcripts.py  record model responses and replay them offline
  pricing.py      per-model token prices and cost of a run
  config.py       env settings and .github/triage-agent.yml policy
evals/            fixture repo, labelled issues, hidden regression tests
```

## License

MIT
