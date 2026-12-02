"""`to_domain` conversion from the LLM-facing schema."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from submission_bench.extract.llm_schema import (
    ConversionError,
    LLMAddress,
    LLMCoverRequest,
    LLMLocation,
    LLMLoss,
    LLMSubmission,
    to_domain,
)


def test_converts_types() -> None:
    out = to_domain(
        LLMSubmission(
            insured_name="Acme Ltd",
            trading_address=LLMAddress(line1="1 High St", city="Leeds", postcode="LS1 1AA"),
            annual_revenue=4_200_000.0,
            employee_count=35,
            effective_date="2026-03-01",
            currency="GBP",
            cover_requested=[LLMCoverRequest(line="cyber", limit=1e6, deductible=None)],
            locations=[
                LLMLocation(location_id="L01", building_value=1_234_567.0, construction="brick")
            ],
            loss_history=[LLMLoss(date="2024-05-06", cause="Fire", amount_paid=1500.5, open=False)],
        )
    )
    assert out.annual_revenue == Decimal("4200000.0")
    assert out.effective_date == dt.date(2026, 3, 1)
    assert out.trading_address is not None and out.trading_address.country is None
    assert out.cover_requested[0].limit == Decimal(1_000_000)
    assert out.cover_requested[0].deductible is None
    assert out.locations[0].building_value == Decimal("1234567.0")
    assert out.locations[0].address is None
    assert out.loss_history[0].date == dt.date(2024, 5, 6)
    assert out.loss_history[0].amount_paid == Decimal("1500.5")


def test_all_null_is_valid() -> None:
    out = to_domain(LLMSubmission())
    assert out.insured_name is None and out.locations == []


@pytest.mark.parametrize("bad", ["14/03/2026", "2026-13-01", "soon"])
def test_non_iso_date_raises_with_path(bad: str) -> None:
    with pytest.raises(ConversionError, match="effective_date"):
        to_domain(LLMSubmission(effective_date=bad))


def test_nested_bad_date_names_index() -> None:
    with pytest.raises(ConversionError, match=r"loss_history\[1\]\.date"):
        to_domain(LLMSubmission(loss_history=[LLMLoss(date="2024-01-01"), LLMLoss(date="x")]))


def test_blank_date_is_null() -> None:
    assert to_domain(LLMSubmission(effective_date="  ")).effective_date is None


def test_nan_money_raises() -> None:
    with pytest.raises(ConversionError, match="annual_revenue"):
        to_domain(LLMSubmission(annual_revenue=float("nan")))
