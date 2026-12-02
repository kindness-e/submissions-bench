"""Pure normalisation helpers for money, dates, strings and identifiers."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

from rapidfuzz import fuzz

_MONEY_RE = re.compile(
    r"^(?P<num>-?\d+(?:\.\d+)?)\s*(?P<suffix>k|m|mn|bn|thousand|million|billion)?$"
)
_SUFFIX = {
    None: 1,
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "million": 1_000_000,
    "bn": 1_000_000_000,
    "billion": 1_000_000_000,
}
_CURRENCY_TOKENS = re.compile(r"(gbp|usd|eur|£|\$|€)", re.IGNORECASE)
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d/%m/%y",
    "%d %B %Y",
    "%d %b %Y",
    "%d-%b-%y",
    "%d-%b-%Y",
    "%d.%m.%Y",
)


def parse_money(value: Decimal | float | int | str | None) -> Decimal | None:
    """Parse amounts like `£2m`, `2,000,000`, `GBP 2.0M` or `450k` into a Decimal."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int | float):
        return Decimal(repr(value))
    text = _CURRENCY_TOKENS.sub("", value).replace(",", "").strip().lower()
    match = _MONEY_RE.match(text.replace(" ", ""))
    if not match:
        return None
    try:
        return Decimal(match["num"]) * _SUFFIX[match["suffix"]]
    except InvalidOperation:
        return None


def money_equal(a: Decimal, b: Decimal, rel_tol: float) -> bool:
    """Equal within `rel_tol` relative tolerance (relative to the larger magnitude)."""
    scale = max(abs(a), abs(b))
    return scale == 0 or abs(a - b) <= scale * Decimal(repr(rel_tol))


def parse_date(value: dt.date | str | None) -> dt.date | None:
    """Parse ISO and common UK day-first date formats."""
    if value is None or isinstance(value, dt.date):
        return value
    text = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def normalise_text(value: str) -> str:
    """Casefold, drop punctuation and collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold()).split())


def text_similarity(a: str, b: str) -> float:
    """Order-insensitive fuzzy similarity in [0, 1] on normalised text."""
    return fuzz.token_sort_ratio(normalise_text(a), normalise_text(b)) / 100.0


def normalise_code(value: str) -> str:
    """For identifiers (postcodes, SIC codes, emails, IDs): casefold and remove all whitespace."""
    return "".join(value.casefold().split())
