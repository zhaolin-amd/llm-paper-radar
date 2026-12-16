# AGENTS.md — llm-paper-radar

Repo-level guidance for coding agents (Claude Code, etc.) operating in this repo.

## Paper interpretation README format

When creating or revising an `interpretations/<paper>/README.md`, use the
[paper-interpret template](skills/paper-interpret/README.template.md). Before
archiving, run `python3 scripts/check_interpretation_readme.py` with the paths
of the README files you worked on. The [skill](skills/paper-interpret/SKILL.md)
describes how to record partial coverage and papers without a radar score.

## Don't silently skip expensive pipeline steps

When running `scripts/daily.sh`, `scripts/snapshot.sh`, or any wrapper, **do
not** add `PAPER_RIVER_SKIP=1` (or `PAPER_RIVER_MAX=<small N>`, or any
other knob that disables/throttles work the user didn't ask to skip) on
your own initiative — even when you think it'll take too long.

The `auto_paper_river` step runs the `ljg-paper-river` skill in headless
mode for every paper surfaced in the current rollup window (default
`--window-days 1`, matching `daily.sh`'s `--days`). Typical cron runs
generate a handful of `.org` files — but a `--all-history` backfill or
a long `--days` window can balloon to hundreds × 5-10 min each. The
output `.org` files are the whole point of the run.

If you're worried about runtime, **ask** before skipping:

> "auto_paper_river will run /ljg-paper-river per paper for N papers
> (~M minutes each, ~T total). Run it / cap at K / skip entirely?"

Use `AskUserQuestion` with options like:
- Run all (default — matches cron behavior)
- Cap at N this run (set `PAPER_RIVER_MAX=N`)
- Skip this step (set `PAPER_RIVER_SKIP=1`)

Same principle applies to anything else in this repo: don't disable
fetch, dedupe, summarize, translate, render, push, or cron-equivalent
behavior unless the user explicitly asks. This includes `BACKFILL_EMPTY_SKIP=1`
(skips the empty-`arxiv.json` recovery sweep in `daily.sh`) — leave it on
unless the user opts out. The cron-driven invocations
(`cron/daily_wrapper.sh` etc.) intentionally run the full pipeline with
no caps; manual runs should default to the same unless the user opts out.

## Manual reruns

When the user says "rerun", "force", or "redo today" — match what cron
would do. Pass `--force` if needed for idempotency, but keep all the
heavy steps enabled by default.

## Keep the working dir on `main`

**The shared checkout (`/proj/xcohdstaff7/.../llm-paper-radar`, same dir as `/proj/rdi/...`) must be on `main` whenever you are not mid-task.** cron's `daily.sh`/`weekly.sh`/`rollup.sh` commit and `git push` *whatever branch is checked out*. After a feature-branch PR merges, `git checkout main && git pull --ff-only` and delete the branch.

- **Why:** 2026-12-07 — the dir stayed on `fix-arxiv-late-announce` after its PR merged; digests 12-04..07 and W50 went to that branch and remote `main`'s README stalled at 12-02 for days.
- **How to apply:** do feature work on a branch (or a `git worktree`), open a PR, merge, then return to `main` before ending the session. Before finishing, check `git branch --show-current` == `main`. If you find cron commits stranded on a branch, cherry-pick them onto a fresh branch off `origin/main` and PR them.

## Pull before you push

**Always `git pull` (fast-forward, or `--rebase` if you have local commits) before
`git push`** — never push straight from a local checkout that hasn't just synced with
`origin/main`. `daily.sh`/`weekly.sh`/`rollup.sh` already do this internally
(`git pull --rebase --autostash` before their own commit+push); apply the same discipline
to any git action you run manually outside those scripts.

- **Why:** caught in practice on a sibling repo in the same working tree — a session
  committed and nearly pushed on a base 24 commits behind `origin/main`. This repo's cron
  scripts push frequently (daily digest, weekly rollup), so a manual checkout goes stale
  fast.
- **How to apply:** before any manual `git push`, run `git fetch` + check
  `git log HEAD..origin/main`; if behind, pull first. Applies mid-session too — cron may
  have pushed a new digest while you were working.
