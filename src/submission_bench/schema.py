"""Domain models: the ground-truth `Submission` and its all-optional `PredictedSubmission` twin.

The domain schema is the source of truth for evaluation. `Predicted*` mirrors it with every
scalar optional, because an extractor may legitimately fail to find a field.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

Construction = Literal["brick", "steel_frame", "timber", "concrete", "other"]
CoverLine = Literal[
    "property",
    "employers_liability",
    "public_liability",
    "products_liability",
    "professional_indemnity",
    "cyber",
    "motor_fleet",
]
Currency = Literal["GBP", "USD", "EUR"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Address(_Model):
    line1: str
    city: str
    postcode: str
    country: str


class Location(_Model):
    location_id: str
    address: Address
    building_value: Decimal
    contents_value: Decimal
    business_interruption_value: Decimal
    construction: Construction
    year_built: int | None


class Loss(_Model):
    date: dt.date
    cause: str
    amount_paid: Decimal
    open: bool


class CoverRequest(_Model):
    line: CoverLine
    limit: Decimal | None
    deductible: Decimal | None


class Submission(_Model):
    insured_name: str
    trading_address: Address
    sic_code: str
    trade_description: str
    annual_revenue: Decimal
    employee_count: int
    effective_date: dt.date
    currency: Currency
    cover_requested: list[CoverRequest]
    locations: list[Location]
    loss_history: list[Loss]  # last 5 years
    broker_contact_name: str
    broker_contact_email: str


class PredictedAddress(_Model):
    line1: str | None = None
    city: str | None = None
    postcode: str | None = None
    country: str | None = None


class PredictedLocation(_Model):
    location_id: str | None = None
    address: PredictedAddress | None = None
    building_value: Decimal | None = None
    contents_value: Decimal | None = None
    business_interruption_value: Decimal | None = None
    construction: Construction | None = None
    year_built: int | None = None


class PredictedLoss(_Model):
    date: dt.date | None = None
    cause: str | None = None
    amount_paid: Decimal | None = None
    open: bool | None = None


class PredictedCoverRequest(_Model):
    line: CoverLine | None = None
    limit: Decimal | None = None
    deductible: Decimal | None = None


class PredictedSubmission(_Model):
    insured_name: str | None = None
    trading_address: PredictedAddress | None = None
    sic_code: str | None = None
    trade_description: str | None = None
    annual_revenue: Decimal | None = None
    employee_count: int | None = None
    effective_date: dt.date | None = None
    currency: Currency | None = None
    cover_requested: list[PredictedCoverRequest] = []
    locations: list[PredictedLocation] = []
    loss_history: list[PredictedLoss] = []
    broker_contact_name: str | None = None
    broker_contact_email: str | None = None
