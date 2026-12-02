# submission-bench

An extraction pipeline and evaluation harness for commercial insurance submissions. It turns
messy broker inputs (an email, a PDF proposal form, an Excel schedule of values) into a structured
`Submission` and measures, field by field, how far each extracted value can be trusted.

## The problem

In commercial insurance placement, a broker sends an insurer a *submission*: a covering email, a
proposal form and a schedule of values (SOV) listing every insured location. Before anyone can
quote, an underwriting assistant re-keys dozens of fields (insured name, turnover, headcount,
inception date, requested covers and limits, building and contents values, five years of claims)
into the underwriting system. LLMs can do this re-keying, but placement decisions need to know
*which* fields to trust. This project builds the extraction step and, more importantly, the
harness that measures it: accuracy per field, a failure taxonomy, and (on the roadmap) calibrated
confidence and source grounding. Everything is synthetic. Ground truth is generated first and then
rendered into messy documents, so every document has perfect labels.

## Quick start 

1. Install [uv](https://docs.astral.sh/uv/).
2. Get a free Gemini API key at [Google AI Studio](https://aistudio.google.com/apikey). Sign in
   with a Google account and choose **Create API key**. No billing is needed.
3. Configure and run:

```bash
cp .env.example .env        # then paste your key after GEMINI_API_KEY=
uv sync
uv run sb all --n 30 --seed 42
```

This generates 30 submissions, extracts them (one Gemini call each, rate-limited to stay inside the
free tier) and writes `results/baseline/report.md`. Re-running makes **zero** API calls, because
every response is cached in `data/cache/`. If the run is interrupted, re-running resumes where it
stopped.

Individual steps:

```bash
uv run sb generate --n 30 --seed 42 --difficulty easy
uv run sb extract  --run-id baseline --prompt v1     # model from SB_MODEL
uv run sb evaluate --run-id baseline                 # offline, deterministic
```

Development checks: `uv run pytest`, `uv run ruff check .`, `uv run mypy src`.

## Baseline results

_Pending: produced by `sb all --n 30 --seed 42` once a `GEMINI_API_KEY` is configured. See
[`results/baseline/report.md`](results/baseline/report.md)._

## How it works

```
records.py ──► render_{email,pdf,sov}.py ──► data/synthetic/<id>/{email.txt, proposal.pdf, sov.xlsx, truth.json, meta.json}
                                                   │
loaders.py (text bundle; SOV → compact markdown) ◄─┘
   │
extractor.py ── one structured-output call per submission (prompts/v1.md, llm_schema.py)
   │              └─ llm.py: cache → rolling-window rate limiter → Gemini → retry/backoff
   ▼
to_domain() ──► predictions.jsonl (streamed, fsync'd, resumable)
   │
compare.py (normalise + Hungarian list matching) ──► report.py ──► metrics.json, report.md, chart
```

- **Field outcomes:** `correct`, `wrong`, `missing` (truth present, prediction null) and
  `hallucinated` (truth null, prediction present). A field that is null on both sides counts as
  correct: the model rightly abstained.
- **Normalisation:** money within 0.5% relative tolerance; dates exact; names, addresses and free
  text fuzzy (rapidfuzz token-sort ≥ 0.9); postcodes, SIC codes, emails and IDs whitespace- and
  case-insensitive; enums exact.
- **Lists:** locations (by address), losses (by date + amount) and covers (by line) are aligned with
  `scipy.optimize.linear_sum_assignment`. Unmatched truth items score as missing; spurious
  predicted items score as hallucinated.
- **Cost:** the run is free. The report also shows what it *would* cost on the paid tier, using
  the configurable rates `SB_INPUT_COST_PER_MTOK_GBP` and `SB_OUTPUT_COST_PER_MTOK_GBP`.

## Free tier and data usage

- Defaults (`SB_RPM=5`, `SB_TPM=200000`, `SB_RPD=20`) match the gemini-3.8-flash free tier observed on 2026-12-02 (the API reported 5 requests/min; the daily cap was hit after about 20 requests).
  Google changes these limits, and they vary by model and project, so check yours in AI Studio and
  adjust `.env`. If your daily quota is smaller than the dataset, the run stops cleanly with a
  message. Completed results are kept, and the next day's run resumes from the cache.
- On a 429, the client honours the server's `RetryInfo` delay, falls back to exponential backoff
  with jitter (at most 5 attempts), and stops immediately on a per-day quota error.
- **Data usage:** Google may use free-tier Gemini API inputs and outputs to improve its products.
  That is acceptable here **only because every document is synthetic**: names come from Faker,
  brokers use `*.example` domains, and there are no real insurers or customers. Do not point this
  at real submissions on the free tier.

## Configuration

All settings are environment variables (or `.env`), defined in
[`config.py`](src/submission_bench/config.py). The most useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required for uncached calls) | Free key from AI Studio |
| `SB_MODEL` | `gemini-3.8-flash` | Gemini model ID |
| `SB_RPM` / `SB_TPM` / `SB_RPD` | 5 / 200000 / 20 | Rate limits |
| `SB_MAX_CONCURRENCY` | 4 | Concurrent in-flight requests (still bounded by the limiter) |
| `SB_THINKING_LEVEL` | unset | e.g. `low` to cut latency and output tokens on thinking models |
| `SB_TEMPERATURE` | 0.0 | Sampling temperature |

## Roadmap

- **Day 1 (done):** synthetic data → extraction → field-level evaluation → report, at "easy"
  difficulty.
- **Day 2:** harder data (scanned/noisy PDFs with OCR, conflicting values across documents, missing
  fields) and an error taxonomy in the report.
- **Day 3:** per-field confidence (self-consistency over k samples plus cross-model agreement), a
  calibration curve, a coverage-vs-accuracy curve and an auto-accept threshold.
- **Day 4:** source grounding (each field cites a source span, verified in code) and business-rule
  validators (TIV = sum of SOV, future effective date), with hallucination rate before and after.
- **Day 5:** a GitHub Action that runs the cached eval on PRs and fails on regressions; Groq and
  Ollama clients; a cross-model/prompt comparison of accuracy, cost and latency.
- **Day 6:** a market-selection agent over fictional insurer appetite guides, with labelled
  evaluation.
- **Day 7:** a Streamlit review UI that highlights low-confidence fields with citations.
