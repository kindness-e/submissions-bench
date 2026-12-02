"""Generator determinism and dataset structure."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from submission_bench.config import Settings
from submission_bench.extract.loaders import load_bundle
from submission_bench.generate.dataset import generate_dataset
from submission_bench.generate.records import generate_records

REF = dt.date(2026, 1, 5)


def test_same_seed_same_records() -> None:
    assert generate_records(20, 42, REF) == generate_records(20, 42, REF)
    assert generate_records(5, 42, REF) != generate_records(5, 43, REF)


def test_records_are_internally_consistent() -> None:
    for r in generate_records(50, 1, REF):
        assert 1 <= len(r.locations) <= 8
        assert 0 <= len(r.loss_history) <= 6
        assert 14 <= (r.effective_date - REF).days <= 84
        assert r.locations[0].address == r.trading_address
        assert all(REF - dt.timedelta(days=5 * 365) < loss.date < REF for loss in r.loss_history)
        assert r.cover_requested[0].line == "property"
        assert 20_000 <= r.annual_revenue / r.employee_count <= 300_000


def test_dataset_is_byte_identical_across_runs(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    generate_dataset(3, 42, "easy", Settings(data_dir=a))
    generate_dataset(3, 42, "easy", Settings(data_dir=b))
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert len(files_a) == 3 * 5
    for rel in files_a:
        if rel.suffix == ".xlsx":  # xlsx zips embed timestamps; compare extracted content
            continue
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    assert load_bundle(a / "sub_0000").render() == load_bundle(b / "sub_0000").render()


def test_bundle_contains_every_document(tmp_path: Path) -> None:
    generate_dataset(1, 3, "medium", Settings(data_dir=tmp_path))
    bundle = load_bundle(tmp_path / "sub_0000")
    sources = {p.source for p in bundle.parts}
    assert sources == {"email.txt", "proposal.pdf", "sov.xlsx"}
    sov = next(p.text for p in bundle.parts if p.source == "sov.xlsx")
    assert sov.startswith("| ") and "|---|" in sov
