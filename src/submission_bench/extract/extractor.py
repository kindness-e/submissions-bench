"""Per-submission extraction (one LLM call, one validation retry) and the resumable run loop."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from submission_bench.extract.llm import DailyQuotaExhaustedError, LLMCallFailedError, LLMClient
from submission_bench.extract.llm_schema import ConversionError, LLMSubmission, to_domain
from submission_bench.extract.loaders import DocumentBundle, load_bundle
from submission_bench.extract.prompts import render_prompt
from submission_bench.schema import PredictedSubmission

Status = Literal["ok", "invalid_output", "api_error"]
# Records with these statuses are final: re-running would only replay the same cached answer.
FINAL_STATUSES: frozenset[Status] = frozenset({"ok", "invalid_output"})

RETRY_SUFFIX = (
    "\n\nYour previous answer was rejected with this error:\n{error}\n"
    "Return corrected JSON that satisfies the schema."
)


class ExtractionRecord(BaseModel):
    """One line of `predictions.jsonl`."""

    submission_id: str
    model: str
    prompt_version: str
    status: Status
    prediction: PredictedSubmission | None
    error: str | None
    attempts: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool


async def extract_one(
    bundle: DocumentBundle,
    client: LLMClient,
    template: str,
    *,
    model: str,
    prompt_version: str,
    temperature: float,
) -> ExtractionRecord:
    """Extract one submission. Invalid output is retried once with the error appended."""
    base_prompt = render_prompt(template, bundle.render())
    prompt = base_prompt
    tokens_in = tokens_out = 0
    latency = 0.0
    cached = True
    error: str | None = None
    attempts = 0
    for attempts in (1, 2):
        result = await client.generate_structured(prompt, LLMSubmission, temperature=temperature)
        tokens_in += result.input_tokens
        tokens_out += result.output_tokens
        latency += result.latency_s
        cached = cached and result.cached
        error = result.validation_error
        if result.parsed is not None:
            try:
                prediction = to_domain(result.parsed)
            except ConversionError as exc:
                error = str(exc)
            else:
                return ExtractionRecord(
                    submission_id=bundle.submission_id,
                    model=model,
                    prompt_version=prompt_version,
                    status="ok",
                    prediction=prediction,
                    error=None,
                    attempts=attempts,
                    input_tokens=tokens_in,
                    output_tokens=tokens_out,
                    latency_s=latency,
                    cached=cached,
                )
        prompt = base_prompt + RETRY_SUFFIX.format(error=error)
    return ExtractionRecord(
        submission_id=bundle.submission_id,
        model=model,
        prompt_version=prompt_version,
        status="invalid_output",
        prediction=None,
        error=error,
        attempts=attempts,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        latency_s=latency,
        cached=cached,
    )


def read_records(path: Path) -> dict[str, ExtractionRecord]:
    """Latest record per submission from a predictions file (later lines win)."""
    records: dict[str, ExtractionRecord] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = ExtractionRecord.model_validate_json(line)
                records[rec.submission_id] = rec
    return records


@dataclass(frozen=True)
class RunSummary:
    """Outcome of an extraction run."""

    completed: int
    skipped: int
    failed: int
    quota_exhausted: bool
    quota_message: str | None


async def run_extraction(
    folders: list[Path],
    predictions_path: Path,
    client: LLMClient,
    template: str,
    *,
    model: str,
    prompt_version: str,
    temperature: float,
    max_concurrency: int,
    on_record: Callable[[ExtractionRecord], None] | None = None,
) -> RunSummary:
    """Extract every folder not already final in `predictions_path`, streaming results to it.

    Each record is appended and fsync'd as soon as it completes, so an interrupted run loses
    nothing; the next run skips finished items and the cache absorbs any repeated calls.
    """
    done = {k for k, r in read_records(predictions_path).items() if r.status in FINAL_STATUSES}
    todo = [f for f in folders if f.name not in done]
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_concurrency)
    completed = failed = 0

    async def work(folder: Path) -> ExtractionRecord:
        async with semaphore:
            bundle = load_bundle(folder)
            try:
                return await extract_one(
                    bundle,
                    client,
                    template,
                    model=model,
                    prompt_version=prompt_version,
                    temperature=temperature,
                )
            except LLMCallFailedError as exc:
                return ExtractionRecord(
                    submission_id=folder.name,
                    model=model,
                    prompt_version=prompt_version,
                    status="api_error",
                    prediction=None,
                    error=str(exc),
                    attempts=0,
                    input_tokens=0,
                    output_tokens=0,
                    latency_s=0.0,
                    cached=False,
                )

    tasks = [asyncio.create_task(work(f)) for f in todo]
    quota_message: str | None = None
    with predictions_path.open("a", encoding="utf-8") as out:
        try:
            for next_done in asyncio.as_completed(tasks):
                record = await next_done
                out.write(record.model_dump_json() + "\n")
                out.flush()
                os.fsync(out.fileno())
                completed += 1
                failed += record.status != "ok"
                if on_record:
                    on_record(record)
        except DailyQuotaExhaustedError as exc:
            quota_message = str(exc)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return RunSummary(completed, len(done), failed, quota_message is not None, quota_message)
