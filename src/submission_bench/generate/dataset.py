"""Build the on-disk synthetic dataset: one folder of documents plus labels per submission."""

from __future__ import annotations

import json
import random
from pathlib import Path

from submission_bench.config import Settings
from submission_bench.generate.formatting import DIFFICULTIES, DifficultyName
from submission_bench.generate.records import generate_records
from submission_bench.generate.render_email import render_email
from submission_bench.generate.render_pdf import render_pdf
from submission_bench.generate.render_sov import render_sov


def submission_id(index: int) -> str:
    """Stable folder name for the `index`-th submission."""
    return f"sub_{index:04d}"


def generate_dataset(
    n: int, seed: int, difficulty: DifficultyName, settings: Settings
) -> list[Path]:
    """Generate `n` submissions into `settings.data_dir`; returns the created folders."""
    preset = DIFFICULTIES[difficulty]
    records = generate_records(n, seed, settings.reference_date)
    folders: list[Path] = []
    for i, record in enumerate(records):
        folder = settings.data_dir / submission_id(i)
        folder.mkdir(parents=True, exist_ok=True)
        rng = random.Random(f"{seed}:{i}")  # str seeds are hashed deterministically
        meta = {
            "seed": seed,
            "index": i,
            "difficulty": difficulty,
            "email": render_email(record, rng, preset, folder / "email.txt"),
            "proposal": render_pdf(record, rng, preset, folder / "proposal.pdf"),
            "sov": render_sov(record, rng, preset, folder / "sov.xlsx"),
        }
        (folder / "truth.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        folders.append(folder)
    return folders
