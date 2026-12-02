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
confidence and source grounding.

All data is synthetic. Ground truth is generated first and then rendered into messy documents, so
every document has perfect labels. Company and person names come from Faker, broker emails use
`*.example` domains, and no real insurers or customers appear.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/).
2. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey).
3. Configure and run:

```bash
cp .env.example .env        # then paste your key after GEMINI_API_KEY=
uv sync
uv run sb all --n 30 --seed 42
```

This generates 30 submissions, extracts each with a single rate-limited Gemini call, and writes
`results/baseline/report.md`. Every response is cached in `data/cache/`, so re-running makes zero
API calls, and an interrupted run resumes where it stopped.

Individual steps:

```bash
uv run sb generate --n 30 --seed 42 --difficulty easy
uv run sb extract  --run-id baseline --prompt v1     # model from SB_MODEL
uv run sb evaluate --run-id baseline                 # offline, deterministic
```

Development checks: `uv run pytest`, `uv run ruff check .`, `uv run mypy src`.

## Baseline results

30 submissions at "easy" difficulty (`--seed 42`), `gemini-3.5-flash-lite`, prompt `v1`,
temperature 0. Full report: [`results/baseline/report.md`](results/baseline/report.md).

| Metric | Value |
|---|---|
| Scored fields | 2,393 |
| Overall field accuracy | 100.0% |
| Submission exact-match rate | 100.0% (30 / 30) |
| Correct / wrong / missing / hallucinated | 2,393 / 0 / 0 / 0 |
| Extraction failures | 0 |
| Mean input / output tokens per submission | 1,059 / 1,164 |
| Mean latency per submission | 2.9 s |
| Estimated cost per submission | £0.0032 |

Of the 2,393 fields, 2,381 match the truth exactly. The other 12 are trade descriptions that
differ only in letter case, which the case-insensitive comparison treats as equal. The "easy" set
is consistent across documents, with clean formats and every field stated at least once, so a
perfect score is expected; it validates the pipeline and the scorer rather than the model. The
Day 2 data (noisy scans, conflicting values, missing fields) is where accuracy should start to
separate models and prompts.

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

- **Synthetic data:** a seeded generator produces internally consistent submissions (revenue
  plausible for headcount, 1–8 locations, 0–6 losses). Each is rendered as an email (3 templates),
  a proposal PDF (2 layouts) and an SOV workbook with varied headers, column order and totals rows.
  `meta.json` records every rendering choice.
- **Extraction:** one structured-output call per submission. The output is validated with
  Pydantic and converted to the domain schema; on a validation failure the call is retried once
  with the error appended, and a second failure is recorded rather than crashing the run.
- **Field outcomes:** `correct`, `wrong`, `missing` (truth present, prediction null) and
  `hallucinated` (truth null, prediction present). A field that is null on both sides counts as
  correct: the model rightly abstained.
- **Normalisation:** money within 0.5% relative tolerance; dates exact; names, addresses and other
  text fuzzy (rapidfuzz token-sort ≥ 0.9); postcodes, SIC codes, emails and IDs whitespace- and
  case-insensitive; enums exact.
- **Lists:** locations (by address), losses (by date + amount) and covers (by line) are aligned with
  `scipy.optimize.linear_sum_assignment`. Unmatched truth items score as missing; spurious
  predicted items score as hallucinated.
- **Reliability:** an async limiter enforces requests/min, tokens/min and requests/day over a
  rolling window. On a 429 the client honours the server's `RetryInfo` delay, otherwise it backs
  off exponentially with jitter (at most 5 attempts), and it stops cleanly when the daily quota is
  exhausted, keeping completed results for the next run.
- **Metrics:** overall and per-field accuracy, outcome counts, per-submission exact-match rate, and
  mean tokens, latency and estimated cost per submission.

## Configuration

All settings are environment variables (or `.env`), defined in
[`config.py`](src/submission_bench/config.py). The most useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required for uncached calls) | Gemini API key |
| `SB_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `SB_RPM` / `SB_TPM` / `SB_RPD` | 5 / 200000 / 200 | Rate limits; set these to your project's quota |
| `SB_MAX_CONCURRENCY` | 4 | Concurrent in-flight requests (still bounded by the limiter) |
| `SB_THINKING_LEVEL` | unset | e.g. `low` to cut latency and output tokens on thinking models |
| `SB_TEMPERATURE` | 0.0 | Sampling temperature |
| `SB_INPUT_COST_PER_MTOK_GBP` / `SB_OUTPUT_COST_PER_MTOK_GBP` | 0.40 / 2.40 | Token rates for the cost estimate |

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
