"""Render a fictional proposal form (`proposal.pdf`) in one of two layouts."""

from __future__ import annotations

import random
from decimal import Decimal
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from submission_bench.generate.formatting import (
    DateStyle,
    Difficulty,
    MoneyStyle,
    format_date,
    format_money,
)
from submission_bench.generate.render_email import LINE_NAMES
from submission_bench.schema import Submission

_STYLES = getSampleStyleSheet()
_GRID = TableStyle(
    [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]
)


def _address(sub: Submission) -> str:
    a = sub.trading_address
    return f"{a.line1}, {a.city}, {a.postcode}, {a.country}"


def _cover_rows(sub: Submission, money: MoneyStyle) -> list[list[str]]:
    def fmt(v: Decimal | None) -> str:
        return "-" if v is None else format_money(v, sub.currency, money)

    rows = [["Class of cover", "Limit of indemnity", "Deductible"]]
    rows += [
        [LINE_NAMES[c.line].capitalize(), fmt(c.limit), fmt(c.deductible)]
        for c in sub.cover_requested
    ]
    return rows


def _loss_rows(sub: Submission, money: MoneyStyle, date: DateStyle) -> list[list[str]]:
    rows = [["Date of loss", "Cause", "Amount paid", "Status"]]
    rows += [
        [
            format_date(x.date, date),
            x.cause,
            format_money(x.amount_paid, sub.currency, money),
            "Open" if x.open else "Closed",
        ]
        for x in sub.loss_history
    ]
    return rows


def _losses_block(sub: Submission, money: MoneyStyle, date: DateStyle) -> Flowable:
    if not sub.loss_history:
        return Paragraph("No losses in the last five years.", _STYLES["Normal"])
    return Table(_loss_rows(sub, money, date), style=_GRID)


def _table_layout(sub: Submission, money: MoneyStyle, date: DateStyle) -> list[Flowable]:
    details = [
        ["Field", "Value"],
        ["Insured name", sub.insured_name],
        ["Trading address", _address(sub)],
        ["SIC code", sub.sic_code],
        ["Business description", sub.trade_description],
        ["Annual revenue", format_money(sub.annual_revenue, sub.currency, money)],
        ["Number of employees", str(sub.employee_count)],
        ["Proposed inception date", format_date(sub.effective_date, date)],
        ["Policy currency", sub.currency],
        ["Broker contact", sub.broker_contact_name],
        ["Broker email", sub.broker_contact_email],
    ]
    h2 = _STYLES["Heading2"]
    return [
        Paragraph("Commercial Combined Proposal Form", _STYLES["Title"]),
        Table(details, colWidths=[150, 330], style=_GRID),
        Spacer(1, 12),
        Paragraph("Cover required", h2),
        Table(_cover_rows(sub, money), style=_GRID),
        Spacer(1, 12),
        Paragraph("Claims history (last 5 years)", h2),
        _losses_block(sub, money, date),
        Spacer(1, 12),
        Paragraph(
            f"Premises: see attached schedule of values ({len(sub.locations)} locations).",
            _STYLES["Normal"],
        ),
    ]


def _sections_layout(sub: Submission, money: MoneyStyle, date: DateStyle) -> list[Flowable]:
    h2, p = _STYLES["Heading2"], _STYLES["Normal"]
    return [
        Paragraph("Business Insurance Proposal", _STYLES["Title"]),
        Paragraph("1. The proposer", h2),
        Paragraph(
            f"The proposer is <b>{sub.insured_name}</b>, whose principal trading address is "
            f"{_address(sub)}. Its business is {sub.trade_description.lower()} "
            f"(SIC {sub.sic_code}).",
            p,
        ),
        Paragraph("2. Financials and staff", h2),
        Paragraph(
            f"Annual revenue for the last financial year was "
            f"{format_money(sub.annual_revenue, sub.currency, money)}. "
            f"Total employees: {sub.employee_count}. All figures are in {sub.currency}.",
            p,
        ),
        Paragraph("3. Cover", h2),
        Paragraph(f"Cover is requested to commence on {format_date(sub.effective_date, date)}.", p),
        Table(_cover_rows(sub, money), style=_GRID),
        Paragraph("4. Previous claims", h2),
        _losses_block(sub, money, date),
        Paragraph("5. Premises", h2),
        Paragraph(f"Refer to the schedule of values for all {len(sub.locations)} premises.", p),
        Paragraph("6. Introducing broker", h2),
        Paragraph(f"{sub.broker_contact_name} ({sub.broker_contact_email})", p),
    ]


LAYOUTS = {"table": _table_layout, "sections": _sections_layout}


def render_pdf(
    sub: Submission, rng: random.Random, difficulty: Difficulty, out: Path
) -> dict[str, str]:
    """Write `proposal.pdf` and return the layout/format choices for `meta.json`."""
    layout = rng.choice(sorted(LAYOUTS))
    money_style = rng.choice(difficulty.money_styles)
    date_style = rng.choice(difficulty.date_styles)
    # invariant=True drops timestamps/random IDs so the same input yields identical bytes.
    doc = SimpleDocTemplate(str(out), pagesize=A4, invariant=True, title="Proposal form")
    doc.build(LAYOUTS[layout](sub, money_style, date_style))
    return {"layout": layout, "money_style": money_style, "date_style": date_style}
