"""Pydantic v2 data contracts (execute-plan §7).

These are the **integration surface** for downstream portfolio projects (B1, B2) — keep them
stable. Three invariants are enforced by ``rag.py`` before a ``CodingResult`` leaves the public API:

1. every suggested ``code`` exists in the loaded catalogue (no hallucination);
2. ``note[start:end] == quote`` for every evidence span (the LLM's quote is verbatim and verifiable);
3. suggestions are sorted by confidence descending and ``rank`` is assigned 1..N, unique.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class EvidenceSpan(BaseModel):
    """A verbatim substring of the note that justifies a code."""

    quote: str  # verbatim substring of the note (LLM-provided)
    start: int  # char offset, computed via note.find(quote)
    end: int  # start + len(quote)


class CodeSuggestion(BaseModel):
    """One ranked ICD-10-CM suggestion for a note."""

    code: str  # ICD-10-CM, dotted form e.g. "E11.9"
    description: str  # catalogue description for `code`
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: EvidenceSpan
    rank: int = Field(ge=1)  # 1 = top suggestion


class CodingResult(BaseModel):
    """The full coding output for one note."""

    note_id: str | None = None
    suggestions: list[CodeSuggestion] = []

    @model_validator(mode="after")
    def _ranks_unique_and_sorted(self):
        ranks = [s.rank for s in self.suggestions]
        assert ranks == sorted(ranks), "suggestions must be rank-ordered"
        assert len(set(ranks)) == len(ranks), "ranks must be unique"
        return self


def category_of(code: str) -> str:
    """3-char ICD-10-CM category, e.g. ``"E11.9"`` -> ``"E11"``.

    Codes are stored/displayed in dotted form; the category is the first three chars regardless
    of the dot position.
    """
    return code[:3]
