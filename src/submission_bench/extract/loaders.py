"""Read a submission's documents (email, PDF, xlsx) into a compact text `DocumentBundle`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from openpyxl import load_workbook


class MissingDocumentsError(FileNotFoundError):
    """Raised when a submission folder contains none of the expected documents."""


@dataclass(frozen=True)
class DocumentPart:
    """One unit of source text: a whole email, a PDF page or a spreadsheet sheet."""

    source: str
    locator: str  # e.g. "page 1" or "sheet SOV"
    text: str


@dataclass(frozen=True)
class DocumentBundle:
    """All document text for one submission, in a stable order."""

    submission_id: str
    parts: tuple[DocumentPart, ...]

    def render(self) -> str:
        """Render the bundle as prompt text with one header per part."""
        return "\n\n".join(f"### {p.source} ({p.locator})\n{p.text.strip()}" for p in self.parts)


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).replace("|", "/").replace("\n", " ").strip()


def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render rows as a markdown table, dropping fully empty rows and columns."""
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    keep = [c for c in range(width) if any(r[c] for r in padded)]
    compact = [[r[c] for c in keep] for r in padded]
    lines = ["| " + " | ".join(compact[0]) + " |", "|" + "---|" * len(keep)]
    lines += ["| " + " | ".join(r) + " |" for r in compact[1:]]
    return "\n".join(lines)


def load_xlsx(path: Path) -> list[DocumentPart]:
    """Each sheet becomes one compact markdown table."""
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        return [
            DocumentPart(
                path.name,
                f"sheet {ws.title}",
                rows_to_markdown(
                    [[_cell_text(v) for v in row] for row in ws.iter_rows(values_only=True)]
                ),
            )
            for ws in wb.worksheets
        ]
    finally:
        wb.close()


def load_pdf(path: Path) -> list[DocumentPart]:
    """Each PDF page becomes one part (text layer only; OCR arrives on Day 2)."""
    with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]
        return [
            DocumentPart(path.name, f"page {i + 1}", page.get_text()) for i, page in enumerate(doc)
        ]


def load_bundle(folder: Path) -> DocumentBundle:
    """Load every known document in a submission folder."""
    parts: list[DocumentPart] = []
    email = folder / "email.txt"
    if email.exists():
        parts.append(DocumentPart(email.name, "body", email.read_text(encoding="utf-8")))
    if (folder / "proposal.pdf").exists():
        parts.extend(load_pdf(folder / "proposal.pdf"))
    if (folder / "sov.xlsx").exists():
        parts.extend(load_xlsx(folder / "sov.xlsx"))
    if not parts:
        raise MissingDocumentsError(
            f"No email.txt, proposal.pdf or sov.xlsx in {folder}; run `sb generate` first."
        )
    return DocumentBundle(folder.name, tuple(parts))
