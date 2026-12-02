"""Normalisation edge cases."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest

from submission_bench.evaluate.normalise import (
    money_equal,
    normalise_code,
    normalise_text,
    parse_date,
    parse_money,
    text_similarity,
)
from submission_bench.generate.formatting import format_date, format_money


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("£2m", Decimal(2_000_000)),
        ("2,000,000", Decimal(2_000_000)),
        ("GBP 2.0M", Decimal(2_000_000)),
        ("£4.2m", Decimal(4_200_000)),
        ("450k", Decimal(450_000)),
        ("€1,250", Decimal(1250)),
        ("$ 3.5 million", Decimal(3_500_000)),
        ("USD 1.25bn", Decimal(1_250_000_000)),
        (1500.0, Decimal(1500)),
        (None, None),
        ("n/a", None),
        ("", None),
    ],
)
def test_parse_money(raw: str | float | None, expected: Decimal | None) -> None:
    assert parse_money(raw) == expected


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        (Decimal(1_000_000), Decimal(1_004_999), True),
        (Decimal(1_000_000), Decimal(1_006_000), False),
        (Decimal(0), Decimal(0), True),
        (Decimal(0), Decimal(1), False),
    ],
)
def test_money_equal_tolerance(a: Decimal, b: Decimal, equal: bool) -> None:
    assert money_equal(a, b, rel_tol=0.005) is equal


@pytest.mark.parametrize("style", ["plain", "symbol", "code", "short"])
@pytest.mark.parametrize("value", [Decimal(2_000_000), Decimal(2_345_000), Decimal(450_000)])
def test_money_round_trips_every_render_style(style: str, value: Decimal) -> None:
    rendered = format_money(value, "GBP", style)  # type: ignore[arg-type]
    parsed = parse_money(rendered)
    assert parsed is not None and money_equal(parsed, value, 0.005)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-03-14", dt.date(2026, 3, 14)),
        ("14/03/2026", dt.date(2026, 3, 14)),
        ("03/04/2025", dt.date(2025, 4, 3)),  # UK day-first
        ("14 March 2026", dt.date(2026, 3, 14)),
        ("14-Mar-26", dt.date(2026, 3, 14)),
        (" 1 Feb 2026 ", dt.date(2026, 2, 1)),
        ("not a date", None),
        (None, None),
    ],
)
def test_parse_date(raw: str | None, expected: dt.date | None) -> None:
    assert parse_date(raw) == expected


@pytest.mark.parametrize("style", ["iso", "dmy_slash", "long", "short_month"])
def test_date_round_trips_every_render_style(style: str) -> None:
    d = dt.date(2026, 2, 9)
    assert parse_date(format_date(d, style)) == d  # type: ignore[arg-type]


def test_text_normalisation_and_similarity() -> None:
    assert normalise_text("  Butler-Gough   LTD. ") == "butler gough ltd"
    assert text_similarity("Holmes, Lloyd and Duncan", "holmes lloyd & duncan") >= 0.9
    assert text_similarity("Lynn Hill, Melissaborough", "Melissaborough Lynn Hill") == 1.0
    assert text_similarity("Butler-Gough", "Acme Widgets") < 0.5


def test_normalise_code() -> None:
    assert normalise_code("bR0x 4dj") == normalise_code("BR0X4DJ")
