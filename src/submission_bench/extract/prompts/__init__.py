"""Versioned prompt templates (`v1.md`, ...)."""

from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).parent
DOCUMENTS_PLACEHOLDER = "{{documents}}"


class UnknownPromptError(LookupError):
    """Raised when a prompt version has no matching template file."""


def load_prompt(version: str) -> str:
    """Return the template text for `version` (e.g. "v1")."""
    path = PROMPTS_DIR / f"{version}.md"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in PROMPTS_DIR.glob("*.md")))
        raise UnknownPromptError(f"No prompt {version!r} in {PROMPTS_DIR}; available: {available}")
    text = path.read_text(encoding="utf-8")
    if DOCUMENTS_PLACEHOLDER not in text:
        raise UnknownPromptError(f"{path} must contain the {DOCUMENTS_PLACEHOLDER} placeholder")
    return text


def render_prompt(template: str, documents: str) -> str:
    """Fill the documents placeholder."""
    return template.replace(DOCUMENTS_PLACEHOLDER, documents)
