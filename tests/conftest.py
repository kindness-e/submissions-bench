"""Shared fixtures: a small deterministic truth record and helpers to build predictions."""

from __future__ import annotations

import datetime as dt

import pytest

from submission_bench.generate.records import generate_records
from submission_bench.schema import PredictedSubmission, Submission

REFERENCE_DATE = dt.date(2026, 1, 5)


@pytest.fixture
def truth() -> Submission:
    """A ground-truth record with several locations and losses."""
    records = generate_records(10, seed=7, reference_date=REFERENCE_DATE)
    return max(records, key=lambda r: (len(r.locations), len(r.loss_history)))


def as_prediction(sub: Submission) -> PredictedSubmission:
    """A perfect prediction for `sub`."""
    return PredictedSubmission.model_validate(sub.model_dump())
