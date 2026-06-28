"""Public API: ``code(note) -> CodingResult``.

``code`` is the one door to the (RAG-constrained) coder. It keeps the project's promised conract
(execute-plan §3 / §6 layout): a single function returning ranked ``CodeSuggestion`` objects,
each carrying a confidence and a **verbatim, verifiable evidence span**.

Framing: these are human-in-the-loop **suggestions, not autocoding** — a coder still confirms
specificity before anything reaches a claim. SURFACE THIS IN API DOCS + UI COPY (Phase 4).
"""

from __future__ import annotations

from auto_medical_coder.models import CodeSuggestion, CodingResult
from auto_medical_coder.rag import rag_code


def code(note: str, *, note_id: str | None = None) -> list[CodeSuggestion]:
    """Suggest ranked ICD-10-CM codes for ``note`` (the public entry point).

    Returns ``list[CodeSuggestion]`` ranked 1..N by confidence, each with a verbatim evidence
    span ``note[start:end] == quote`` and a guarantee the ``code`` is a real catalogue code.
    These are **suggestions for a human coder**, not an automatic coding decision.
    """
    return _result(note, note_id=note_id).suggestions


def code_result(note: str, *, note_id: str | None = None) -> CodingResult:
    """Same as ``code`` but returns the full ``CodingResult`` (note id + suggestions)."""
    return _result(note, note_id=note_id)


def _result(note: str, *, note_id: str | None) -> CodingResult:
    return rag_code(note, note_id=note_id)
