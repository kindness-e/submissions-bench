"""Messiness knobs and the value formatters the renderers use.

Each `Difficulty` preset lists the formats a renderer may draw from; renderers record the
choices they made in `meta.json`, so every document's quirks are reproducible.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

MoneyStyle = Literal["plain", "symbol", "code", "short"]
DateStyle = Literal["iso", "dmy_slash", "long", "short_month"]
DifficultyName = Literal["easy", "medium"]

CURRENCY_SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}

CONSTRUCTION_LABELS: dict[str, tuple[str, str]] = {
    # canonical -> (full label, abbreviation)
    "brick": ("Brick", "Brk"),
    "steel_frame": ("Steel frame", "Stl Frm"),
    "timber": ("Timber", "Tmbr"),
    "concrete": ("Concrete", "Conc"),
    "other": ("Other", "Oth"),
}


@dataclass(frozen=True)
class Difficulty:
    """A messiness preset: which formats renderers may use."""

    name: DifficultyName
    money_styles: tuple[MoneyStyle, ...]
    date_styles: tuple[DateStyle, ...]
    abbreviate: bool


DIFFICULTIES: dict[DifficultyName, Difficulty] = {
    "easy": Difficulty("easy", ("symbol",), ("dmy_slash", "long"), abbreviate=False),
    "medium": Difficulty(
        "medium",
        ("plain", "symbol", "code", "short"),
        ("iso", "dmy_slash", "long", "short_month"),
        abbreviate=True,
    ),
}


def format_money(value: Decimal, currency: str, style: MoneyStyle) -> str:
    """Render an amount, e.g. `£2,000,000`, `2,000,000`, `GBP 2.0M`, `£2m`."""
    if style == "plain":
        return f"{value:,.0f}"
    if style == "symbol":
        return f"{CURRENCY_SYMBOL[currency]}{value:,.0f}"
    if style == "code":
        return f"{currency} {value / 1_000_000:.3f}".rstrip("0").rstrip(".") + "M"
    # "short": £2m / £450k, with enough decimals to stay exact for values rounded to 1,000
    sym = CURRENCY_SYMBOL[currency]
    if value >= 1_000_000:
        return f"{sym}{value / 1_000_000:.3f}".rstrip("0").rstrip(".") + "m"
    if value >= 1_000:
        return f"{sym}{value / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return f"{sym}{value:,.0f}"


def format_date(value: dt.date, style: DateStyle) -> str:
    """Render a date, e.g. `2026-03-14`, `14/03/2026`, `14 March 2026`, `14-Mar-26`."""
    if style == "iso":
        return value.isoformat()
    if style == "dmy_slash":
        return value.strftime("%d/%m/%Y")
    if style == "long":
        return f"{value.day} {value:%B %Y}"
    return value.strftime("%d-%b-%y")


def construction_label(canonical: str, abbreviate: bool) -> str:
    """Human label for a construction class, optionally abbreviated."""
    full, short = CONSTRUCTION_LABELS[canonical]
    return short if abbreviate else full
