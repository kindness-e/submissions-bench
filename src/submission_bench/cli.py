"""`sb` command-line interface: generate, extract, evaluate, or all three."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from submission_bench.config import Settings, get_settings
from submission_bench.evaluate.compare import CompareConfig, FieldResult, compare_submission
from submission_bench.evaluate.report import compute_metrics, write_report
from submission_bench.extract.extractor import ExtractionRecord, read_records, run_extraction
from submission_bench.extract.llm import (
    CachedLLMClient,
    GeminiClient,
    LLMClient,
    RateLimiter,
    ResponseCache,
)
from submission_bench.extract.prompts import load_prompt
from submission_bench.generate.dataset import generate_dataset
from submission_bench.generate.formatting import DifficultyName
from submission_bench.schema import Submission

app = typer.Typer(add_completion=False, help="Insurance submission extraction benchmark.")

RunId = Annotated[str, typer.Option(help="Name of the results folder under results/.")]
Prompt = Annotated[str, typer.Option(help="Prompt version (file in extract/prompts/).")]
N = Annotated[int, typer.Option(min=1, help="Number of submissions.")]
Seed = Annotated[int, typer.Option(help="Random seed.")]
Level = Annotated[str, typer.Option(help="Messiness preset: easy | medium.")]


def _folders(settings: Settings) -> list[Path]:
    folders = sorted(p for p in settings.data_dir.glob("sub_*") if p.is_dir())
    if not folders:
        raise typer.BadParameter(f"No submissions in {settings.data_dir}; run `sb generate` first.")
    return folders


def _gemini_factory(settings: Settings) -> GeminiClient:
    if settings.gemini_api_key is None:
        typer.secho(
            "GEMINI_API_KEY is not set and some responses are not cached. Get a free key at "
            "https://aistudio.google.com/apikey and put it in .env (see .env.example).",
            fg="red",
            err=True,
        )
        raise typer.Exit(code=1)
    return GeminiClient(
        settings.gemini_api_key.get_secret_value(),
        settings.model,
        RateLimiter(settings.rpm, settings.tpm, settings.rpd),
        max_attempts=settings.max_attempts,
        backoff_base_s=settings.backoff_base_s,
        backoff_max_s=settings.backoff_max_s,
        output_token_allowance=settings.output_token_allowance,
        chars_per_token=settings.chars_per_token,
        thinking_level=settings.thinking_level,
    )


@app.command()
def generate(n: N = 30, seed: Seed = 42, difficulty: Level = "easy") -> None:
    """Generate synthetic submissions (no LLM calls)."""
    if difficulty not in ("easy", "medium"):
        raise typer.BadParameter("difficulty must be 'easy' or 'medium'")
    level: DifficultyName = "easy" if difficulty == "easy" else "medium"
    settings = get_settings()
    folders = generate_dataset(n, seed, level, settings)
    typer.echo(f"Generated {len(folders)} submissions in {settings.data_dir}")


@app.command()
def extract(run_id: RunId = "baseline", prompt: Prompt = "v1") -> None:
    """Extract every submission with the LLM (cache first, resumable)."""
    settings = get_settings()
    template = load_prompt(prompt)
    folders = _folders(settings)
    predictions = settings.results_dir / run_id / "predictions.jsonl"
    client = CachedLLMClient(
        lambda: _gemini_factory(settings),
        ResponseCache(settings.cache_dir),
        model=settings.model,
        prompt_version=prompt,
    )

    def progress(rec: ExtractionRecord) -> None:
        tag = "cache" if rec.cached else "api"
        typer.echo(
            f"  {rec.submission_id}: {rec.status} ({tag}, {rec.input_tokens}+"
            f"{rec.output_tokens} tok)"
        )

    llm: LLMClient = client
    summary = asyncio.run(
        run_extraction(
            folders,
            predictions,
            llm,
            template,
            model=settings.model,
            prompt_version=prompt,
            temperature=settings.temperature,
            max_concurrency=settings.max_concurrency,
            on_record=progress,
        )
    )
    typer.echo(
        f"Extracted {summary.completed} (skipped {summary.skipped} already done, "
        f"{summary.failed} failed). API calls: {client.api_calls}, "
        f"cache hits: {client.cache_hits}."
    )
    if summary.quota_exhausted:
        typer.secho(summary.quota_message or "Daily quota exhausted.", fg="yellow", err=True)
        raise typer.Exit(code=2)


@app.command()
def evaluate(run_id: RunId = "baseline") -> None:
    """Score predictions against ground truth and write the report (offline, deterministic)."""
    settings = get_settings()
    run_dir = settings.results_dir / run_id
    records = read_records(run_dir / "predictions.jsonl")
    if not records:
        raise typer.BadParameter(f"No predictions in {run_dir}; run `sb extract` first.")
    cfg = CompareConfig(settings.money_rel_tol, settings.fuzzy_threshold, settings.match_threshold)
    results: list[FieldResult] = []
    folders = _folders(settings)
    missing = [f.name for f in folders if f.name not in records]
    if missing:
        typer.secho(
            f"Warning: {len(missing)} submissions have no prediction yet and are "
            "excluded: " + ", ".join(missing[:5]),
            fg="yellow",
            err=True,
        )
    for folder in folders:
        record = records.get(folder.name)
        if record is None:
            continue
        truth = Submission.model_validate_json((folder / "truth.json").read_text("utf-8"))
        results += compare_submission(folder.name, truth, record.prediction, cfg)
    scored = [records[f.name] for f in folders if f.name in records]
    metrics = compute_metrics(
        results,
        scored,
        input_cost_per_mtok=settings.input_cost_per_mtok_gbp,
        output_cost_per_mtok=settings.output_cost_per_mtok_gbp,
    )
    first = scored[0]
    write_report(run_dir, run_id, first.model, first.prompt_version, results, metrics)
    typer.echo(
        json.dumps(
            {
                k: metrics[k]
                for k in (
                    "n_submissions",
                    "overall_field_accuracy",
                    "submission_exact_match_rate",
                    "outcome_counts",
                )
            },
            indent=2,
        )
    )
    typer.echo(f"Report: {run_dir / 'report.md'}")


@app.command(name="all")
def run_all(
    n: N = 30,
    seed: Seed = 42,
    difficulty: Level = "easy",
    run_id: RunId = "baseline",
    prompt: Prompt = "v1",
) -> None:
    """generate + extract + evaluate."""
    generate(n=n, seed=seed, difficulty=difficulty)
    extract(run_id=run_id, prompt=prompt)
    evaluate(run_id=run_id)


if __name__ == "__main__":
    app()
