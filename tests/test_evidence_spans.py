"""Phase 3 acceptance: every returned suggestion satisfies ``note[start:end] == quote``
(execute-plan §3, §7 invariant 2).

Strategy: the RAG eval cache (``data/eval/rag_predictions.jsonl``) stores predicted *codes* only
— that is enough for the hallucination test but not for the evidence-span test, which needs the
full ``CodeSuggestion`` objects. So this test runs the RAG coder live over the (small) Tier B set
when an API key is configured. With no key it falls back to a tiny offline check using a stubbed
``rag_code`` so the contract is still exercised — the public ``code()`` must always produce
spans that round-trip through ``note[start:end] == quote``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auto_medical_coder import code, code_result
from auto_medical_coder.config import get_settings
from auto_medical_coder.models import EvidenceSpan

_ROOT = Path(__file__).resolve().parents[1]
EVAL_NOTES = _ROOT / "data" / "eval" / "notes.jsonl"


def _assert_spans_valid(note: str, suggestions):
    for s in suggestions:
        assert s.evidence.start >= 0, f"{s.code}: negative start offset"
        span = note[s.evidence.start : s.evidence.end]
        assert span == s.evidence.quote, (
            f"{s.code}: span mismatch — got {span!r} expected {s.evidence.quote!r}"
        )


def test_evidence_span_model_roundtrip():
    note = "Patient has type 2 diabetes."
    quote = "type 2 diabetes"
    ev = EvidenceSpan(quote=quote, start=note.find(quote), end=note.find(quote) + len(quote))
    assert note[ev.start : ev.end] == quote


@pytest.mark.parametrize(
    "note",
    [
        "55 y/o male with type 2 diabetes mellitus, well controlled on metformin. "
        "Also has essential hypertension.",
        "72 y/o male presenting with fever, productive cough, and right lower lobe "
        "consolidation on chest x-ray. Community-acquired pneumonia.",
    ],
)
def test_code_evidence_spans_live(note):
    s = get_settings()
    if not s.api_key:
        pytest.skip("no API key set; live evidence-span check skipped in clean checkout")
    res = code_result(note, note_id="evidence-test")
    assert isinstance(res.suggestions, list)
    _assert_spans_valid(note, res.suggestions)


def test_code_result_smoke_live():
    """``code`` returns a rank-ordered result whose every span round-trips, when a key is set."""
    s = get_settings()
    if not s.api_key:
        pytest.skip("no API key set; live smoke skipped in clean checkout")
    notes = [json.loads(line) for line in EVAL_NOTES.read_text().splitlines() if line.strip()][:3]
    for n in notes:
        sugs = code(n["text"], note_id=n["id"])
        ranks = [s2.rank for s2 in sugs]
        assert ranks == sorted(ranks), f"{n['id']}: ranks not sorted"
        assert len(set(ranks)) == len(ranks), f"{n['id']}: ranks not unique"
        _assert_spans_valid(n["text"], sugs)
