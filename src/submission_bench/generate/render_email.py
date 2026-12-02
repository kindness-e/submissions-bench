"""Render a submission as a broker-style email (`email.txt`) in one of several templates."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

from submission_bench.generate.formatting import Difficulty, format_date, format_money
from submission_bench.schema import Submission

LINE_NAMES = {
    "property": "property",
    "employers_liability": "employers' liability",
    "public_liability": "public liability",
    "products_liability": "products liability",
    "professional_indemnity": "professional indemnity",
    "cyber": "cyber",
    "motor_fleet": "motor fleet",
}


def _cover_phrase(sub: Submission) -> str:
    names = [LINE_NAMES[c.line] for c in sub.cover_requested]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _formal(sub: Submission, money: str, date: str) -> str:
    first = sub.broker_contact_name.split()[0]
    return f"""Subject: New business submission - {sub.insured_name}

Dear Underwriting Team,

We are pleased to present {sub.insured_name} for your consideration, with cover incepting on \
{date}. The client is engaged in {sub.trade_description.lower()} and trades from \
{sub.trading_address.line1}, {sub.trading_address.city}.

The insured reports annual turnover of {money} and currently employs {sub.employee_count} staff. \
They are seeking {_cover_phrase(sub)} cover.

Please find attached the completed proposal form (proposal.pdf) and the schedule of values \
(sov.xlsx) covering {len(sub.locations)} location(s).

We look forward to receiving your terms.

Kind regards,

{sub.broker_contact_name}
Account Executive
{sub.broker_contact_email}
(please reply to {first} directly)
"""


def _casual(sub: Submission, money: str, date: str) -> str:
    return f"""Subject: {sub.insured_name} - quote please

Hi all,

Hope you're well. Got a nice one for you - {sub.insured_name}, \
{sub.trade_description.lower()}. Turnover's {money}, {sub.employee_count} staff. \
They'd like {_cover_phrase(sub)} from {date}.

Proposal form and SOV attached ({len(sub.locations)} site(s) on the schedule). \
Shout if you need anything else.

Cheers,
{sub.broker_contact_name}
{sub.broker_contact_email}
"""


def _terse(sub: Submission, money: str, date: str) -> str:
    return f"""Subject: Submission: {sub.insured_name}

Insured: {sub.insured_name}
Inception: {date}
Turnover: {money}
Staff: {sub.employee_count}
Covers: {_cover_phrase(sub)}

Attachments: proposal.pdf, sov.xlsx

{sub.broker_contact_name} | {sub.broker_contact_email}
"""


TEMPLATES: dict[str, Callable[[Submission, str, str], str]] = {
    "formal": _formal,
    "casual": _casual,
    "terse": _terse,
}


def render_email(
    sub: Submission, rng: random.Random, difficulty: Difficulty, out: Path
) -> dict[str, str]:
    """Write `email.txt` and return the template/format choices for `meta.json`."""
    template = rng.choice(sorted(TEMPLATES))
    money_style = rng.choice(difficulty.money_styles)
    date_style = rng.choice(difficulty.date_styles)
    text = TEMPLATES[template](
        sub,
        format_money(sub.annual_revenue, sub.currency, money_style),
        format_date(sub.effective_date, date_style),
    )
    out.write_text(text, encoding="utf-8")
    return {"template": template, "money_style": money_style, "date_style": date_style}
