# 📡 LLM Paper Radar

> Daily, automated digest of LLM compression and inference-optimization papers.

A small pipeline that fetches papers from arXiv + HF Daily + OpenReview + watched authors, kills obvious off-topic locally with a keyword prefilter, scores the rest with Claude Sonnet 4.6 against a two-axis rubric (topic relevance × practicality), tags each survivor with one of nine topic buckets (PTQ / Low-bit / QAT / KV cache / Pruning & distillation / Diffusion / LLM evaluation / Trending / Survey & methodology), and renders two views: a compact **table-only README** for skimming and a **per-day detail page** with summaries, "why this paper" rationale, and related/compared methods. No numeric threshold — anything not hard-gated surfaces, with per-bucket caps controlling digest length. A single cron job keeps it running.

[Today's digest](#-todays-digest) · [How papers are scored](#-how-papers-are-scored) · [Pipeline](#-pipeline) · [Setup your own radar](SETUP.md) · [Repo layout](#-repo-layout)

---

## 📰 Today's digest

> Auto-updated daily at Beijing 14:00 (= UTC 06:00) — by that hour arxiv has finished publishing the previous UTC day's batch, so the digest covers a complete publication day. The README is the **compact table view** — full summaries, why-selected rationale, and related methods live under [`digests/`](digests/), one md per day. See [INDEX.md](INDEX.md) for history.

<!-- LATEST_START -->
<!-- LATEST_END -->

---

## 🗓️ Weekly rollup

> Auto-updated Mondays — the last 7 daily digests rolled up into one table, best score per paper. Full per-day pages live under [`digests/`](digests/).

<!-- WEEKLY_START -->
<!-- WEEKLY_END -->

---

## 🧮 How papers are scored

Two stages: a cheap local **keyword prefilter**, then **Claude Sonnet 4.6** scoring with [`prompts/relevance.md`](prompts/relevance.md).

### Stage 1 — keyword prefilter (local, free)

Configured under `filter.prefilter` in [`config.yaml`](config.yaml). Each paper's title + abstract is matched against two word-boundary-aware lists:
- **whitelist** (e.g. `PTQ`, `AWQ`, `MXFP4`, `W4A4`, `BitNet`, `KV cache quantization`, …)
- **blacklist** (e.g. `image classification`, `ImageNet`, `federated learning`, `RAG`, …)

If a paper has **zero whitelist hits AND ≥ `max_blacklist_hits` (default 2) blacklist hits**, it's hard-gated locally with no LLM call. Word boundaries are enforced so `QuIP` doesn't match inside `equipping` and `MIT` doesn't match inside `Amit`.

This is conservative on purpose — anything ambiguous goes to the LLM. Add patterns over time based on what you see in rejected.jsonl.

### Stage 2 — Sonnet two-axis rubric

Sonnet returns a structured JSON breakdown which the orchestrator combines into a 0–10 composite.

| axis | range | what it captures |
|---|---|---|
| `topic_relevance` | 0–5 | How squarely the paper sits in LLM compression. 5 = core PTQ/QAT/KV/low-bit/pruning_distill/diffusion work with proper accuracy benchmarks. 3 = compression-adjacent (sparse attention coupled with quant). 0 = unrelated. |
| `practicality` | 0–5 | Algorithm simplicity + clear OR plausible inference perf + low calibration cost + small GPU memory footprint. 5 = AWQ-style "few lines, big speedup, data-free." Already-shipped numbers are a bonus, not a requirement — a credible deployment path is enough. 0 = complex, intractable calibration, no perf story. |

`relevance_score = topic_relevance + practicality` (so 0–10). **There is no numeric threshold** — every paper with `hard_gate=false` is surfaced. Per-bucket caps below control digest length.

### Hard gate

`hard_gate = true` zeros both axes. Triggered when any of:

**Scope:**
- **Unrelated topic** — RAG, agents, alignment, pure training, multimodal-w/o-compression
- **Pure speculative decoding** — coupled spec + quant stays in scope, routed by primary contribution
- **Pure review-article survey** — only enumerates prior methods, no new measurement (empirical comparisons → `survey` bucket instead)
- **No bucket fit** — compression-adjacent but doesn't match any of the nine buckets

**Quality:**
- **`practicality = 2`** — only 1 favorable practicality signal; deployment cost outweighs gain
- **No benchmark AND composite ≤ 7** — `accuracy_benchmarks ∈ {none, unknown}` AND `topic_relevance + practicality ≤ 7`, unless the paper compares against an established baseline (GPTQ, AWQ, SmoothQuant, QuaRot, BitNet, KIVI, …) or both axes ≥ 4

**Scale:**
- **Largest model < 1B** — BERT-base, GPT-2-small (modern LLM family + unknown size = default trust)
- **`ptq` only, < 7B** — stricter PTQ rule: gaps at 1B-scale routinely flip at 7B+, so sub-7B PTQ (OPT-1.3B, Pythia-1.4B, FLAN-T5-base) hard-gates

**Deployment:**
- **Unstructured sparsity** needing novel GPU kernels not in shipping stacks (vLLM / SGLang); N:M structured, MoE expert pruning, layer drop stay in scope

### Topic buckets and per-bucket caps

Nine LLM-pickable buckets — seven strict compression buckets, `eval` for LLM-evaluation methodology, plus `trending` as a soft catch-all for compression-adjacent decoding-acceleration work. No `other` — papers that fit none get hard-gated. Caps in [`config.yaml`](config.yaml) → `render.topic_caps`:

| bucket | cap | what goes here |
|---|---|---|
| **`ptq`** | 8 | Post-training quantization (W-only / W+A / KV-quant when PTQ is the primary contribution), bit-width ≥ 3. GPTQ, AWQ, SmoothQuant, QuaRot, SpinQuant, MXFP4, NVFP4 |
| **`low_bits`** | 5 | Sub-3-bit (≤ 2-bit) quantization, regardless of training method. BitNet b1.58, AQLM, VPTQ, QuIP#, ternary, binary |
| **`qat`** | 5 | Quantization-aware training or PTQ + full-network fine-tune, bit-width ≥ 3. LLM-QAT, EfficientQAT, PB-LLM |
| **`kv_cache`** | 5 | KV cache compression where layout / eviction is the main contribution. KIVI, KVQuant, H2O, StreamingLLM |
| **`pruning_distill`** | 3 | Pruning / sparsity / distillation with a deployable kernel path (N:M, MoE expert pruning, layer drop, SFT KD). Wanda, SparseGPT, Sheared LLaMA, MiniLLM |
| **`diffusion`** | 3 | **Quantization only** on diffusion or flow-matching backbones. Step-distillation / pruning / sampling-trajectory / guidance methods → hard_gate. Q-Diffusion, SVDQuant, DiRotQ |
| **`eval`** | 3 | **LLM evaluation methodology** — *how* to measure LLM / compressed-LLM quality: statistical tests for degradation, eval-noise / variance quantification, metrics beyond top-1 accuracy (divergence, flip rate), eval-cost reduction for reasoning models, benchmark-format pitfalls. New benchmark / leaderboard releases and LLM-as-judge studies still hard_gate. McNemar degradation test, Noise Floor of a Quantization Comparison, ACE-Compression |
| **`trending`** | 3 | Compression-adjacent decoding-acceleration without a direct compression algorithm — parallel/dual-view drafters, spec-decoding frameworks. Use sparingly; routine EAGLE/Medusa still hard_gate. Orthrus, DFlash, PagedAttention (via milestone override) |
| **`survey`** | 3 | Compression-method head-to-head OR compression-actionable measurement (empirical PTQ comparisons, outlier-bottleneck studies, calibration-data studies). Eval methodology → `eval`. Excludes infrastructure/energy benchmarks, downstream-property studies (bias/trust/CL), pure theory/position papers. Pure review surveys still hard_gate. |

**Tie-breaks**
- Bit-width wins: 2-bit PTQ → `low_bits` (not `ptq`); 1.58-bit pretrained → `low_bits` (not `qat`)
- Algorithm beats survey: new loss / rotation / datatype / calibration recipe → bucket by the algorithm even if the paper also benchmarks broadly. `survey` is only when measurement/methodology is *itself* the contribution.
- Eval beats survey: if the contribution is a way to *measure* quality (test, metric, noise floor, eval protocol) rather than a comparison of compression methods → `eval`.

**Caps scope:** the README compact table lists every surviving paper (no cap). Caps only gate which papers get a full detail block on the per-day digest page.

**Milestone override:** papers in [`seeds.yaml`](seeds.yaml) under `category: trending` (vLLM, FlashAttention v1/v2/v3, EAGLE / Medusa / Lookahead, SGLang) get force-routed to the `trending` bucket — bypassing any LLM `hard_gate` — when HF trending rank ≤ 20 OR `code_meta.stars` ≥ 5000. Lets landmark serving / attention / spec-decoding papers surface even though they're "no new compression algorithm." A 14-day cooldown (`MILESTONE_COOLDOWN_DAYS`) suppresses the same milestone paper from re-surfacing day after day while it's stuck near the top of HF trending. See [`pipeline/filter.py`](pipeline/filter.py).

**Watched authors:** `sources.arxiv_authors.authors` in [`config.yaml`](config.yaml) (Dan Alistarh / IST Austria, Song Han / MIT HAN Lab, Qualcomm AI Research) gets a dedicated **👤 Watched authors** block on each detail page that bypasses caps and shows *all* of their papers. The compact table still applies `hard_gate`, so off-topic watched-author work stays detail-page-only.

### Table ordering

**Bucket first** (PTQ → Low-bit → QAT → KV cache → Pruning & distillation → Diffusion → LLM evaluation → Trending → Survey), then composite within bucket:

```
composite   = relevance_score × 30 + heat_score
heat_score  = trending_bonus + hf_daily_upvotes + star_bonus
trending_bonus = 100 / hf_daily_rank             (rank 1..30, else 0)
star_bonus     = min(log(github_stars + 1) × 3, 25)
```

- **Relevance dominates.** A 9/10 paper outweighs ~270 HF upvotes.
- **Heat is the tiebreaker.** HF Daily #1 (+100 bonus) jumps ahead of a same-bucket peer with marginally higher relevance.
- **`star_bonus`** reads HF's `githubStars` field (no API call); ~1k stars ≈ +21, capped at 25 so framework repos can't outweigh relevance. Missing repo = 0, never penalized.
- **Tune** `RELEVANCE_WEIGHT` / `STAR_WEIGHT` / `STAR_BONUS_CAP` in [`pipeline/render.py`](pipeline/render.py).

---

## 🛠 Pipeline

```
   ┌────────────┐     fetchers (one per source, run sequentially in daily.sh)
   │  sources   │ ─── arxiv + arxiv_authors + hf_daily + openreview
   └─────┬──────┘            ↓
         │            data/raw/YYYY-MM-DD/{source}.json
         ↓
   ┌────────────┐     pipeline/dedupe.py
   │   dedupe   │ ─── merge by arXiv id, keep all source attributions
   └─────┬──────┘            ↓
         │            data/deduped/YYYY-MM-DD.json
         ↓
   ┌────────────┐     pipeline/filter.py
   │   filter   │ ─── stage 1: keyword prefilter (local, free) →
   │            │                obvious off-topic → hard_gate, no LLM call
   │            │     stage 2: Claude Sonnet 4.6 + prompts/relevance.md →
   │            │                two-axis score + topic_bucket + breakdown
   └─────┬──────┘            ↓
         │            data/scored/YYYY-MM-DD.json
         ↓
   ┌────────────┐     pipeline/summarize.py  (Claude Opus 4.7, prompts/summary.md)
   │ summarize  │ ─── every non-hard-gated paper → bilingual (zh + en) summary
   │            │                                  + highlights + up to 3 related/compared methods
   └─────┬──────┘            ↓
         │            data/summarized/YYYY-MM-DD.json
         ↓
   ┌────────────┐     scripts/auto_paper_river.py  +  translate_paper_river.py
   │ paper-river│ ─── per surfaced paper: ljg-paper-river skill writes a
   │            │     deep-lineage `.org` analysis, then auto-translates
   │            │     zh → `_en.org`. Skip with PAPER_RIVER_SKIP=1.
   └─────┬──────┘            ↓
         │            paper-river/<acronym>-<id>.org (+ _en.org)
         ↓
   ┌────────────┐     pipeline/render.py
   │   render   │ ─── compact README table (bucket-ordered) +
   │            │     per-day zh detail page (+ _en sibling when bilingual
   │            │     summaries exist), grouped by bucket, capped per-bucket;
   │            │     auto-links matching paper-river/*.org per language
   └────────────┘            ↓
                      digests/YYYY-MM-DD.md (+ _en.md)  +  README.md  +  INDEX.md
```

Each stage is independently runnable from the CLI. Every command defaults to **today only** — add `--backfill-days N` to process today + N days back (e.g. `--backfill-days 6` for a 7-day batch). Windowed sources (`arxiv_authors`, `openreview`) take `--window-days` instead and fetch the whole window in one call.

**arXiv throttling & OAI-PMH fallback.** All arXiv calls go through one shared egress IP and carry a `User-Agent` with a contact `mailto:` — arXiv throttles blank-UA clients harder. The watched-authors source issues a **single** `(au:"A" OR au:"B" …)` query instead of one request per author. The main day-fetch uses the `api/query` endpoint (precise `submittedDate` semantics); if that endpoint exhausts its retry budget or returns a suspected-throttle empty feed, it **falls back to OAI-PMH** (`export.arxiv.org/oai2`), which arXiv throttles far less. OAI filters on announcement date, so the fallback widens the window and re-filters locally to the target submission date (`<created>`). A *genuine* zero day (`opensearch:totalResults=0`, e.g. a quiet weekend) is accepted as-is and does not trigger the fallback. Any day still left with an empty `arxiv.json` after a failed fetch is re-attempted on the next run by `scripts/backfill_empty_arxiv.sh`.

```bash
uv run python -m sources.hf_daily
uv run python -m sources.arxiv
uv run python -m sources.arxiv_authors  --window-days 7
uv run python -m sources.openreview     --window-days 7
uv run python -m pipeline.dedupe
uv run python -m pipeline.filter
uv run python -m pipeline.summarize
uv run python -m pipeline.render
```

`scripts/daily.sh` chains all of the above end-to-end, re-attempts any recently-empty `arxiv.json` via `scripts/backfill_empty_arxiv.sh` (disable with `BACKFILL_EMPTY_SKIP=1`), runs `scripts/snapshot.sh` to archive the rendered paper list under `snapshots/`, then `git commit && git push` if anything changed. `PAPER_RIVER_MAX=N` caps how many paper-river `.org` files get generated per run (default: no cap).

### 🌊 Paper River

**What.** A deep-lineage analysis per surfaced paper — "倒读法": recursively trace 5 layers of intellectual ancestry, then walk forward Feynman-style. Written by Claude via the [`ljg-paper-river`](https://github.com/lijigang/ljg-skills) skill.

**How it plugs in.** `scripts/daily.sh` invokes the skill for each surfaced paper, saves the output as `paper-river/<acronym>-<arxiv-id>.org`, and auto-translates it into an `_en.org` sibling. Render links each digest to its own language (zh digest → `.org`, en digest → `_en.org`). Set `PAPER_RIVER_SKIP=1` to skip; render works fine without any `.org` file.

**Install** (one-time, two slash commands):

```
/plugin marketplace add lijigang/ljg-skills
/plugin install ljg-skills@ljg-skills
```

---

## 🚀 Setup your own radar

Want to point this at a different topic (RL, robotics, agent evals, …) or run your own fork? See **[SETUP.md](SETUP.md)** — covers Anthropic credentials, prompt retargeting, config knobs, cron / GitHub Actions scheduling.

---

## 🗂 Repo layout

```
llm-paper-radar/
├── README.md                    # this file (LATEST_START/END auto-updated)
├── SETUP.md                     # fork + run-your-own-radar guide
├── INDEX.md                     # one-line per past digest, newest first
├── config.yaml                  # source toggles, models, prefilter, topic_caps
├── seeds.yaml                   # curated index of important papers per bucket (used by paper-triage skill)
├── install.sh                   # symlinks skills/* into ~/.claude/skills/; run once after clone
├── docs/
│   └── SPEC.md                  # design spec — buckets, scoring axes, pipeline contract
├── prompts/
│   ├── relevance.md             # filter rubric (two-axis + buckets + anchors)
│   └── summary.md               # bilingual (zh + en) summary format prompt
├── sources/                     # one fetcher per upstream
│   ├── arxiv.py                 # main day-fetch (api/query, OAI-PMH fallback)
│   ├── _arxiv_oai.py            # OAI-PMH harvest used as arxiv.py's throttle fallback
│   ├── _arxiv_lookup.py         # shared arxiv GET + backoff/retry + by-id lookup
│   ├── arxiv_authors.py         # watched authors, single merged OR query
│   ├── hf_daily.py
│   └── openreview.py
├── pipeline/
│   ├── config.py                # Pydantic config model
│   ├── llm_client.py            # async Anthropic wrapper with prompt cache
│   ├── dedupe.py
│   ├── filter.py                # two-axis scoring + milestone trending override
│   ├── summarize.py             # bilingual zh + en summaries
│   ├── render.py                # bucket grouping + README splicing + Paper River link
│   ├── readme_template.md       # static doc template (this file's source)
│   ├── weekly.py                # 7-day roll-up as a compact table
│   └── rollup_digest.py         # monthly/half-year/yearly roll-up (archive-only, render-from-cache)
├── scripts/
│   ├── daily.sh                 # cron entrypoint: fetch → ... → push (--no-fetch skips fetch)
│   ├── backfill_empty_arxiv.sh  # re-fetch days whose arxiv.json was left empty by a throttle
│   ├── snapshot.sh              # captures the current README paper-list into snapshots/daily/
│   ├── rollup.sh                # cron: monthly|halfyear|yearly → snapshots/<cadence>/
│   ├── auto_paper_river.py      # scan summarized/, invoke ljg-paper-river per missing paper
│   ├── gen_paper_river.sh       # headless wrapper that runs the ljg-paper-river skill
│   ├── translate_paper_river.py # auto-translate zh paper-river/*.org → _en.org
│   ├── seed_add.py              # add a paper to seeds.yaml
│   └── seed_reject.py           # log a paper into data/curation/rejected.jsonl
├── skills/                      # in-repo Claude Code skills (symlinked by install.sh)
│   └── paper-triage/            # daily triage workflow over the digest queue
├── digests/
│   ├── YYYY-MM-DD.md            # daily digest archive (Chinese)
│   └── YYYY-MM-DD_en.md         # English sibling (only days summarized after bilingual prompt landed)
├── snapshots/                       # all periodic snapshots (archive-only except weekly splice)
│   ├── daily/YYYYMMDD.md               # single-day per-run paper-list snapshot
│   ├── daily/YYYYMMDD-YYYYMMDD-Ndays.md # multi-day rollup snapshot
│   ├── weekly/YYYYMMDD-YYYYMMDD.md     # 7-day digest (also spliced into README)
│   ├── monthly/YYYYMMDD-YYYYMMDD.md    # previous calendar month
│   ├── halfyear/YYYYMMDD-YYYYMMDD.md   # previous half-year (Jan–Jun / Jul–Dec)
│   └── yearly/YYYYMMDD-YYYYMMDD.md     # previous calendar year
├── paper-river/                 # ljg-paper-river deep-lineage analyses (see Pipeline)
│   ├── <acronym>-<arxiv-id>.org # zh; render auto-links if present
│   └── <acronym>-<arxiv-id>_en.org  # en sibling; auto-translated by daily.sh
├── data/                        # mostly gitignored; seen.json + summarized/ + curation/ kept
│   ├── raw/                     # gitignored
│   ├── deduped/                 # gitignored
│   ├── scored/                  # gitignored
│   ├── summarized/              # tracked
│   ├── curation/                # tracked: rejected.jsonl + seed-curation logs
│   └── seen.json                # tracked: papers seen across days for 🔁 marker
├── .github/workflows/           # daily.yml + weekly.yml
├── tests/
└── pyproject.toml + uv.lock
```

---

## 📜 License

MIT.
