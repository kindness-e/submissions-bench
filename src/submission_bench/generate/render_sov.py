"""Render the schedule of values (`sov.xlsx`) with varied headers, column order and layout."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

from openpyxl import Workbook

from submission_bench.generate.formatting import Difficulty, construction_label
from submission_bench.schema import Location, Submission

Cell = str | int | float | None

# canonical column -> (header aliases, value getter)
COLUMNS: dict[str, tuple[tuple[str, ...], Callable[[Location, bool], Cell]]] = {
    "location_id": (("Loc ID", "Location No.", "Site Ref"), lambda x, _: x.location_id),
    "line1": (("Address", "Street Address", "Address Line 1"), lambda x, _: x.address.line1),
    "city": (("City", "Town", "Town/City"), lambda x, _: x.address.city),
    "postcode": (("Postcode", "Post Code", "Zip/Postcode"), lambda x, _: x.address.postcode),
    "country": (("Country",), lambda x, _: x.address.country),
    "building_value": (
        ("Building Value", "Buildings SI", "Bldg"),
        lambda x, _: int(x.building_value),
    ),
    "contents_value": (
        ("Contents Value", "Contents SI", "Contents"),
        lambda x, _: int(x.contents_value),
    ),
    "business_interruption_value": (
        ("BI Value", "Business Interruption", "BI / Gross Profit"),
        lambda x, _: int(x.business_interruption_value),
    ),
    "construction": (
        ("Construction", "Constr. Type", "Building Construction"),
        lambda x, abbr: construction_label(x.construction, abbr),
    ),
    "year_built": (("Year Built", "YOC", "Year of Construction"), lambda x, _: x.year_built),
}
MONEY_COLUMNS = ("building_value", "contents_value", "business_interruption_value")


def render_sov(
    sub: Submission, rng: random.Random, difficulty: Difficulty, out: Path
) -> dict[str, object]:
    """Write `sov.xlsx` and return the header/layout choices for `meta.json`."""
    order = list(COLUMNS)
    # keep the ID first most of the time, shuffle the rest
    head, rest = order[:1], order[1:]
    rng.shuffle(rest)
    order = head + rest if rng.random() < 0.7 else rest + head
    headers = [rng.choice(COLUMNS[c][0]) for c in order]
    header_row = 1 + rng.randint(0, 3)
    totals = rng.random() < 0.5

    wb = Workbook()
    ws = wb.active
    assert ws is not None  # a fresh Workbook always has an active sheet
    ws.title = "SOV"
    if header_row > 1:
        ws.cell(row=1, column=1, value=f"Schedule of Values - {sub.insured_name}")
    for col, header in enumerate(headers, start=1):
        ws.cell(row=header_row, column=col, value=header)
    for r, loc in enumerate(sub.locations, start=header_row + 1):
        for col, canonical in enumerate(order, start=1):
            cell = ws.cell(
                row=r, column=col, value=COLUMNS[canonical][1](loc, difficulty.abbreviate)
            )
            if canonical in MONEY_COLUMNS:
                cell.number_format = "#,##0"
    if totals:
        r = header_row + len(sub.locations) + 1
        ws.cell(row=r, column=1, value="TOTAL")
        for canonical in MONEY_COLUMNS:
            col = order.index(canonical) + 1
            ws.cell(row=r, column=col, value=sum(int(getattr(x, canonical)) for x in sub.locations))
    wb.save(out)
    return {"columns": order, "headers": headers, "header_row": header_row, "totals_row": totals}
