"""Phase 1 — baseline LLM coder (no retrieval).

Gives the note straight to the LLM and asks for ICD-10-CM codes + a verbatim evidence quote per
code. This is the naive comparison point: it will *invent* codes (codes outside the catalogue),
which is exactly what motivates RAG-constrained coding in Phase 2.

Evidence spans are computed here too (``note.find(quote)``) so the same ``CodeSuggestion``
contract is reused; the baseline does **not** enforce the no-hallucination or quote-found
invariants — those are Phase 2/3 guards. A quote that isn't found gets ``start == end == -1``
(a deliberately invalid span) so downstream eval can see the baseline's roughness honestly.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from auto_medical_coder.llm import LLMClient, LLMOutputError
from auto_medical_coder.models import CodeSuggestion, CodingResult, EvidenceSpan

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a careful clinical coding assistant. Read the clinical note and return the most "
    "appropriate ICD-10-CM diagnosis codes, in dotted form (e.g. 'E11.9', 'I10'). For each code, "
    "give a confidence between 0 and 1 and a short verbatim quote copied character-for-character "
    "from the note that justifies the code. Rank by confidence (highest first). Do not invent "
    "codes you are unsure about, but code only from the note — there is no catalogue provided."
)


class RawSuggestion(BaseModel):
    code: str
    description: str
    confidence: float = Field(ge=0.0, le=1.0)
    quote: str


class RawSuggestions(BaseModel):
    suggestions: list[RawSuggestion]


def baseline_code(
    note: str, *, note_id: str | None = None, client: LLMClient | None = None
) -> CodingResult:
    """Code a note with the naive baseline (no retrieval). See module docstring."""
    client = client or LLMClient()
    try:
        raw: RawSuggestions = client.complete_structured(SYSTEM, note, RawSuggestions)
    except LLMOutputError as exc:
        log.error("baseline LLM output error: %s", exc)
        return CodingResult(note_id=note_id, suggestions=[])
    suggestions = _to_suggestions(raw.suggestions, note)
    return CodingResult(note_id=note_id, suggestions=suggestions)


def _to_suggestions(raws: list[RawSuggestion], note: str) -> list[CodeSuggestion]:
    items: list[tuple[CodeSuggestion, float]] = []
    for r in raws:
        code = r.code.strip()
        quote = r.quote.strip()
        start = note.find(quote) if quote else -1
        ev = EvidenceSpan(quote=quote, start=start, end=(start + len(quote)) if start >= 0 else -1)
        items.append(
            (
                CodeSuggestion(
                    code=code,
                    description=r.description,
                    confidence=r.confidence,
                    evidence=ev,
                ),
                r.confidence,
            )
        )
    # sort by confidence desc; assign rank 1..N
    items.sort(key=lambda t: t[1], reverse=True)
    out: list[CodeSuggestion] = []
    for rank, (sug, _conf) in enumerate(items, start=1):
        out.append(sug.model_copy(update={"rank": rank}))
    return out


def parse_raw(raw: Any) -> RawSuggestions:
    """Helper for tests/tests_of_convenience: parse a raw JSON dict/string into the schema."""
    if isinstance(raw, str):
        raw = json.loads(raw)
    return RawSuggestions.model_validate(raw)
