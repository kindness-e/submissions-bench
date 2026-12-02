"""List matching, outcome classification and end-to-end field comparison."""

from __future__ import annotations

from decimal import Decimal

import pytest

from submission_bench.evaluate.compare import (
    CompareConfig,
    classify,
    compare_submission,
    match_lists,
)
from submission_bench.schema import Submission
from tests.conftest import as_prediction

CFG = CompareConfig()


def test_match_lists_finds_optimal_assignment() -> None:
    truth = [10, 20, 30]
    pred = [31, 9, 100]

    def sim(t: int, p: int) -> float:
        return max(0.0, 1 - abs(t - p) / 10)

    pairs, lone_t, lone_p = match_lists(truth, pred, sim, threshold=0.5)
    assert sorted(pairs) == [(0, 1), (2, 0)]
    assert lone_t == [1]
    assert lone_p == [2]


def test_match_lists_handles_empty_sides() -> None:
    assert match_lists([1, 2], [], lambda a, b: 1.0, 0.5) == ([], [0, 1], [])
    assert match_lists([], [1], lambda a, b: 1.0, 0.5) == ([], [], [0])


@pytest.mark.parametrize(
    ("path", "truth", "pred", "outcome"),
    [
        ("annual_revenue", Decimal(1_000_000), Decimal(1_003_000), "correct"),
        ("annual_revenue", Decimal(1_000_000), Decimal(1_100_000), "wrong"),
        ("annual_revenue", Decimal(1_000_000), None, "missing"),
        ("cover_requested[0].limit", None, Decimal(5), "hallucinated"),
        ("cover_requested[0].limit", None, None, "correct"),
        ("insured_name", "Butler-Gough Ltd", "Butler Gough Ltd", "correct"),
        ("insured_name", "Butler-Gough Ltd", "Acme Ltd", "wrong"),
        ("trading_address.postcode", "BR0X 4DJ", "br0x4dj", "correct"),
        ("currency", "GBP", "gbp", "wrong"),  # enums are exact
        ("employee_count", 35, 35, "correct"),
        ("loss_history[0].open", True, False, "wrong"),
    ],
)
def test_classify(path: str, truth: object, pred: object, outcome: str) -> None:
    assert classify(path, truth, pred, CFG) == outcome  # type: ignore[arg-type]


def test_perfect_prediction_is_all_correct(truth: Submission) -> None:
    results = compare_submission("s", truth, as_prediction(truth), CFG)
    assert results and all(r.outcome == "correct" for r in results)


def test_list_order_does_not_matter(truth: Submission) -> None:
    pred = as_prediction(truth).model_copy(
        update={
            "locations": list(reversed(as_prediction(truth).locations)),
            "loss_history": list(reversed(as_prediction(truth).loss_history)),
            "cover_requested": list(reversed(as_prediction(truth).cover_requested)),
        }
    )
    assert all(r.outcome == "correct" for r in compare_submission("s", truth, pred, CFG))


def test_failed_extraction_is_all_missing_or_abstained(truth: Submission) -> None:
    results = compare_submission("s", truth, None, CFG)
    assert {r.outcome for r in results} <= {"missing", "correct"}
    assert sum(r.outcome == "missing" for r in results) > 10


def test_dropped_and_extra_list_items(truth: Submission) -> None:
    perfect = as_prediction(truth)
    extra = perfect.locations[0].model_copy(
        update={
            "address": perfect.locations[0].address.model_copy(  # type: ignore[union-attr]
                update={"line1": "1 Nowhere Lane", "city": "Atlantis", "postcode": "ZZ9 9ZZ"}
            )
        }
    )
    pred = perfect.model_copy(update={"locations": [*perfect.locations[1:], extra]})
    results = compare_submission("s", truth, pred, CFG)
    by_outcome = {o: [r for r in results if r.outcome == o] for o in ("missing", "hallucinated")}
    assert {r.path.split(".")[0] for r in by_outcome["missing"]} == {"locations[0]"}
    assert all(r.path.startswith("locations[extra0]") for r in by_outcome["hallucinated"])
    assert all(r.field.startswith("locations[].") for r in by_outcome["hallucinated"])


def test_wrong_scalar_is_reported_at_its_path(truth: Submission) -> None:
    pred = as_prediction(truth).model_copy(update={"employee_count": truth.employee_count + 1})
    wrong = [r for r in compare_submission("s", truth, pred, CFG) if r.outcome != "correct"]
    assert [(r.path, r.outcome) for r in wrong] == [("employee_count", "wrong")]


def test_missing_nested_object(truth: Submission) -> None:
    pred = as_prediction(truth).model_copy(update={"trading_address": None})
    bad = {r.path for r in compare_submission("s", truth, pred, CFG) if r.outcome != "correct"}
    assert bad == {f"trading_address.{k}" for k in ("line1", "city", "postcode", "country")}
