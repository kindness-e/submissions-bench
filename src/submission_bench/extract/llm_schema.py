"""LLM-facing output schema (Gemini `response_schema` compatible) and its domain conversion.

Gemini supports a subset of OpenAPI, so this mirrors `schema.py` using only simple types:
money as float, dates as ISO strings, enums as Literal, every scalar optional.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ValidationError

from submission_bench.schema import (
    Construction,
    CoverLine,
    Currency,
    PredictedAddress,
    PredictedCoverRequest,
    PredictedLocation,
    PredictedLoss,
    PredictedSubmission,
)


class ConversionError(ValueError):
    """Raised when LLM output cannot be converted into a valid `PredictedSubmission`."""


class LLMAddress(BaseModel):
    line1: str | None = None
    city: str | None = None
    postcode: str | None = None
    country: str | None = None


class LLMLocation(BaseModel):
    location_id: str | None = None
    address: LLMAddress | None = None
    building_value: float | None = None
    contents_value: float | None = None
    business_interruption_value: float | None = None
    construction: Construction | None = None
    year_built: int | None = None


class LLMLoss(BaseModel):
    date: str | None = None
    cause: str | None = None
    amount_paid: float | None = None
    open: bool | None = None


class LLMCoverRequest(BaseModel):
    line: CoverLine | None = None
    limit: float | None = None
    deductible: float | None = None


class LLMSubmission(BaseModel):
    insured_name: str | None = None
    trading_address: LLMAddress | None = None
    sic_code: str | None = None
    trade_description: str | None = None
    annual_revenue: float | None = None
    employee_count: int | None = None
    effective_date: str | None = None
    currency: Currency | None = None
    cover_requested: list[LLMCoverRequest] = []
    locations: list[LLMLocation] = []
    loss_history: list[LLMLoss] = []
    broker_contact_name: str | None = None
    broker_contact_email: str | None = None


def _money(value: float | None, path: str) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(repr(value))
    except InvalidOperation as exc:  # NaN/inf are the only realistic causes
        raise ConversionError(f"{path}: {value!r} is not a valid amount") from exc


def _date(value: str | None, path: str) -> dt.date | None:
    if value is None or not value.strip():
        return None
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ConversionError(f"{path}: {value!r} is not an ISO date (YYYY-MM-DD)") from exc


def _address(a: LLMAddress | None) -> PredictedAddress | None:
    return None if a is None else PredictedAddress(**a.model_dump())


def to_domain(llm_out: LLMSubmission) -> PredictedSubmission:
    """Convert LLM output to the domain prediction model, raising `ConversionError` if invalid."""
    try:
        return PredictedSubmission(
            insured_name=llm_out.insured_name,
            trading_address=_address(llm_out.trading_address),
            sic_code=llm_out.sic_code,
            trade_description=llm_out.trade_description,
            annual_revenue=_money(llm_out.annual_revenue, "annual_revenue"),
            employee_count=llm_out.employee_count,
            effective_date=_date(llm_out.effective_date, "effective_date"),
            currency=llm_out.currency,
            cover_requested=[
                PredictedCoverRequest(
                    line=c.line,
                    limit=_money(c.limit, f"cover_requested[{i}].limit"),
                    deductible=_money(c.deductible, f"cover_requested[{i}].deductible"),
                )
                for i, c in enumerate(llm_out.cover_requested)
            ],
            locations=[
                PredictedLocation(
                    location_id=loc.location_id,
                    address=_address(loc.address),
                    building_value=_money(loc.building_value, f"locations[{i}].building_value"),
                    contents_value=_money(loc.contents_value, f"locations[{i}].contents_value"),
                    business_interruption_value=_money(
                        loc.business_interruption_value,
                        f"locations[{i}].business_interruption_value",
                    ),
                    construction=loc.construction,
                    year_built=loc.year_built,
                )
                for i, loc in enumerate(llm_out.locations)
            ],
            loss_history=[
                PredictedLoss(
                    date=_date(loss.date, f"loss_history[{i}].date"),
                    cause=loss.cause,
                    amount_paid=_money(loss.amount_paid, f"loss_history[{i}].amount_paid"),
                    open=loss.open,
                )
                for i, loss in enumerate(llm_out.loss_history)
            ],
            broker_contact_name=llm_out.broker_contact_name,
            broker_contact_email=llm_out.broker_contact_email,
        )
    except ValidationError as exc:
        raise ConversionError(str(exc)) from exc
