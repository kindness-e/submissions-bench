"""Extraction with a fake LLM client: retry on invalid output, streaming and resume."""

from __future__ import annotations

import json
from pathlib import Path

from submission_bench.config import Settings
from submission_bench.extract.extractor import RunSummary, read_records, run_extraction
from submission_bench.extract.llm import LLMResult, T, parse_structured
from submission_bench.extract.prompts import load_prompt
from submission_bench.generate.dataset import generate_dataset
from submission_bench.schema import Submission


class FixtureClient:
    """Returns the truth JSON (as the LLM schema) for whichever submission the prompt names."""

    def __init__(self, truths: dict[str, Submission], bad_first: bool = False) -> None:
        self.truths = truths
        self.bad_first = bad_first
        self.prompts: list[str] = []

    async def generate_structured(
        self, prompt: str, schema: type[T], *, temperature: float
    ) -> LLMResult[T]:
        self.prompts.append(prompt)
        if self.bad_first and len(self.prompts) == 1:
            raw = json.dumps({"effective_date": "next month"})
        else:
            sub = next(s for s in self.truths.values() if s.insured_name in prompt)
            raw = sub.model_dump_json()
        parsed, error = parse_structured(schema, raw)
        return LLMResult(parsed, raw, error, 100, 50, 0.01)


def _setup(tmp_path: Path, n: int) -> tuple[list[Path], dict[str, Submission]]:
    folders = generate_dataset(n, 11, "easy", Settings(data_dir=tmp_path / "data"))
    truths = {
        f.name: Submission.model_validate_json((f / "truth.json").read_text()) for f in folders
    }
    return folders, truths


async def _run(folders: list[Path], out: Path, client: FixtureClient) -> RunSummary:
    return await run_extraction(
        folders,
        out,
        client,
        load_prompt("v1"),
        model="fake",
        prompt_version="v1",
        temperature=0.0,
        max_concurrency=2,
    )


async def test_streams_records_and_resumes(tmp_path: Path) -> None:
    folders, truths = _setup(tmp_path, 4)
    out = tmp_path / "run" / "predictions.jsonl"
    client = FixtureClient(truths)
    summary = await _run(folders[:2], out, client)  # simulate an interrupted run
    assert summary.completed == 2 and len(client.prompts) == 2

    resumed = FixtureClient(truths)
    summary = await _run(folders, out, resumed)
    assert summary.skipped == 2 and summary.completed == 2
    assert len(resumed.prompts) == 2  # only the unfinished items were called
    records = read_records(out)
    assert set(records) == {f.name for f in folders}
    assert all(r.status == "ok" for r in records.values())
    assert records["sub_0000"].prediction is not None
    assert records["sub_0000"].prediction.insured_name == truths["sub_0000"].insured_name


async def test_invalid_output_retried_once_with_error(tmp_path: Path) -> None:
    folders, truths = _setup(tmp_path, 1)
    client = FixtureClient(truths, bad_first=True)
    await _run(folders, tmp_path / "p.jsonl", client)
    record = read_records(tmp_path / "p.jsonl")["sub_0000"]
    assert record.status == "ok" and record.attempts == 2
    assert "effective_date" in client.prompts[1] and "rejected" in client.prompts[1]
    assert record.input_tokens == 200
