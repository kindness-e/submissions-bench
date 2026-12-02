"""Deterministic ground-truth `Submission` generator.

All randomness flows from one seeded `random.Random` and one seeded `Faker`; no global state.
Dates are anchored to a fixed reference date (never `today()`), so a seed fully determines output.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from decimal import Decimal

from faker import Faker

from submission_bench.schema import (
    Address,
    Construction,
    CoverLine,
    CoverRequest,
    Currency,
    Location,
    Loss,
    Submission,
)

COUNTRY = "United Kingdom"


@dataclass(frozen=True)
class Trade:
    """A business sector with plausible economics (UK SIC 2007 codes)."""

    sic_code: str
    description: str
    revenue_per_employee: tuple[int, int]  # GBP
    extra_lines: tuple[CoverLine, ...]


TRADES: tuple[Trade, ...] = (
    Trade(
        "10710",
        "Manufacture of bread and fresh pastry goods",
        (90_000, 160_000),
        ("employers_liability", "public_liability", "products_liability"),
    ),
    Trade(
        "25620",
        "Precision machining of metal components",
        (100_000, 180_000),
        ("employers_liability", "public_liability", "products_liability"),
    ),
    Trade(
        "47110",
        "Retail sale in non-specialised stores",
        (120_000, 220_000),
        ("employers_liability", "public_liability"),
    ),
    Trade(
        "56101",
        "Licensed restaurants",
        (50_000, 90_000),
        ("employers_liability", "public_liability"),
    ),
    Trade(
        "62020",
        "Information technology consultancy",
        (110_000, 200_000),
        ("employers_liability", "professional_indemnity", "cyber"),
    ),
    Trade(
        "52103",
        "Warehousing and storage",
        (130_000, 250_000),
        ("employers_liability", "public_liability", "motor_fleet"),
    ),
    Trade(
        "69201",
        "Accounting and auditing services",
        (80_000, 150_000),
        ("employers_liability", "professional_indemnity", "cyber"),
    ),
    Trade(
        "45200",
        "Maintenance and repair of motor vehicles",
        (90_000, 170_000),
        ("employers_liability", "public_liability", "motor_fleet"),
    ),
)

CONSTRUCTIONS: tuple[Construction, ...] = ("brick", "steel_frame", "timber", "concrete", "other")
CONSTRUCTION_WEIGHTS = (40, 25, 10, 20, 5)
LOSS_CAUSES = (
    "Escape of water",
    "Fire",
    "Theft",
    "Storm damage",
    "Accidental damage",
    "Employee injury",
    "Customer slip and fall",
    "Vehicle collision",
    "Flood",
)
CURRENCIES: tuple[Currency, ...] = ("GBP", "USD", "EUR")
CURRENCY_WEIGHTS = (80, 10, 10)
LIMIT_OPTIONS = {
    "employers_liability": (10_000_000,),
    "public_liability": (1_000_000, 2_000_000, 5_000_000, 10_000_000),
    "products_liability": (1_000_000, 2_000_000, 5_000_000),
    "professional_indemnity": (500_000, 1_000_000, 2_000_000, 5_000_000),
    "cyber": (250_000, 500_000, 1_000_000, 2_000_000),
    "motor_fleet": (5_000_000,),
}
DEDUCTIBLE_OPTIONS = (250, 500, 1_000, 2_500, 5_000, 10_000)


def _round_to(value: float, step: int) -> Decimal:
    return Decimal(max(step, round(value / step) * step))


class RecordGenerator:
    """Generates internally consistent submissions from a seed."""

    def __init__(self, seed: int, reference_date: dt.date) -> None:
        self._rng = random.Random(seed)
        self._fake = Faker("en_GB")
        self._fake.seed_instance(seed)
        self._reference_date = reference_date

    def _address(self) -> Address:
        return Address(
            line1=self._fake.street_address().replace("\n", ", "),
            city=self._fake.city(),
            postcode=self._fake.postcode(),
            country=COUNTRY,
        )

    def _location(self, index: int, address: Address, scale: float) -> Location:
        rng = self._rng
        building = _round_to(rng.uniform(250_000, 4_000_000) * scale, 5_000)
        return Location(
            location_id=f"L{index + 1:02d}",
            address=address,
            building_value=building,
            contents_value=_round_to(float(building) * rng.uniform(0.1, 0.6), 1_000),
            business_interruption_value=_round_to(float(building) * rng.uniform(0.2, 0.8), 1_000),
            construction=rng.choices(CONSTRUCTIONS, CONSTRUCTION_WEIGHTS)[0],
            year_built=None if rng.random() < 0.15 else rng.randint(1890, 2022),
        )

    def _loss(self) -> Loss:
        rng = self._rng
        days_ago = rng.randint(30, 5 * 365 - 1)
        return Loss(
            date=self._reference_date - dt.timedelta(days=days_ago),
            cause=rng.choice(LOSS_CAUSES),
            amount_paid=_round_to(rng.lognormvariate(9.0, 1.2), 50),
            open=days_ago < 365 and rng.random() < 0.5,
        )

    def _covers(self, trade: Trade) -> list[CoverRequest]:
        rng = self._rng
        covers = [
            CoverRequest(
                line="property", limit=None, deductible=Decimal(rng.choice(DEDUCTIBLE_OPTIONS))
            )
        ]
        k = rng.randint(1, len(trade.extra_lines))
        for line in rng.sample(trade.extra_lines, k):
            covers.append(
                CoverRequest(
                    line=line,
                    limit=Decimal(rng.choice(LIMIT_OPTIONS[line])),
                    deductible=None
                    if line == "employers_liability"
                    else Decimal(rng.choice(DEDUCTIBLE_OPTIONS)),
                )
            )
        return covers

    def submission(self) -> Submission:
        """Generate the next ground-truth submission."""
        rng, fake = self._rng, self._fake
        trade = rng.choice(TRADES)
        employees = max(3, round(rng.lognormvariate(3.5, 0.9)))
        revenue = _round_to(employees * rng.uniform(*trade.revenue_per_employee), 10_000)
        trading_address = self._address()
        n_locations = rng.randint(1, 8)
        scale = 0.5 + min(employees, 400) / 200
        locations = [
            self._location(i, trading_address if i == 0 else self._address(), scale)
            for i in range(n_locations)
        ]
        losses = sorted((self._loss() for _ in range(rng.randint(0, 6))), key=lambda x: x.date)
        broker_first, broker_last = fake.first_name(), fake.last_name()
        brokerage = fake.last_name().lower()
        return Submission(
            insured_name=fake.company(),
            trading_address=trading_address,
            sic_code=trade.sic_code,
            trade_description=trade.description,
            annual_revenue=revenue,
            employee_count=employees,
            effective_date=self._reference_date + dt.timedelta(days=rng.randint(14, 84)),
            currency=rng.choices(CURRENCIES, CURRENCY_WEIGHTS)[0],
            cover_requested=self._covers(trade),
            locations=locations,
            loss_history=losses,
            broker_contact_name=f"{broker_first} {broker_last}",
            broker_contact_email=f"{broker_first}.{broker_last}@{brokerage}-brokers.example".lower(),
        )


def generate_records(n: int, seed: int, reference_date: dt.date) -> list[Submission]:
    """Generate `n` ground-truth submissions; the same seed always yields the same records."""
    gen = RecordGenerator(seed, reference_date)
    return [gen.submission() for _ in range(n)]
