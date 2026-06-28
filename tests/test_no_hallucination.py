"""Phase 2 acceptance: RAG coder emits ZERO codes outside the ICD-10-CM catalogue
(execute-plan §3, §7 invariant 1).

Two layers:
1. A **data sanity** test: every gold code in the Tier B eval set must exist in the loaded
   catalogue (the eval set is curated to FY2027 ICD-10-CM; no stale codes).
2. A **behavioural** test: the RAG coder's predictions across the eval set contain no
   out-of-catalogue codes. Uses the per-mode prediction cache (produced by
   ``uv run python eval/run_eval.py --mode rag --refresh``) when present so it is deterministic and
   offline; if the cache is absent and no LLM key is configured, the behavioural test is skipped
   rather than failing in a clean checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auto_medical_coder.catalogue import load_catalogue
from auto_medical_coder.config import get_settings

_ROOT = Path(__file__).resolve().parents[1]
EVAL_NOTES = _ROOT / "data" / "eval" / "notes.jsonl"
RAG_CACHE = _ROOT / "data" / "eval" / "rag_predictions.jsonl"


@pytest.fixture(scope="module")
def catalogue_set():
    return set(load_catalogue()["code"].tolist())


@pytest.fixture(scope="module")
def notes():
    return [json.loads(line) for line in EVAL_NOTES.read_text().splitlines() if line.strip()]


def test_gold_codes_all_in_catalogue(catalogue_set, notes):
    """Every gold code in the eval set is a real FY2027 catalogue code (no stale codes)."""
    missing = [g for n in notes for g in n["gold_codes"] if g not in catalogue_set]
    assert missing == [], f"gold codes not in catalogue: {missing}"


def test_rag_no_hallucination(catalogue_set, notes):
    """Zero predicted codes outside the catalogue. Uses cache when available; else runs live."""
    preds_by_note: dict[str, list[str]] = {}
    if RAG_CACHE.exists():
        for line in RAG_CACHE.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            preds_by_note[rec["id"]] = rec["preds"]
        if not preds_by_note:
            pytest.skip("rag_predictions cache is empty")
    else:
        s = get_settings()
        if not s.api_key:
            pytest.skip(
                "no RAG cache and no API key set; run eval/run_eval.py --mode rag --refresh"
            )
        from auto_medical_coder.rag import rag_code

        for n in notes:
            r = rag_code(n["text"], note_id=n["id"])
            preds_by_note[n["id"]] = [s2.code for s2 in r.suggestions]

    invented: list[tuple[str, str]] = []
    for nid, preds in preds_by_note.items():
        for code in preds:
            if code not in catalogue_set:
                invented.append((nid, code))
    assert invented == [], f"hallucinated (non-catalogue) codes: {invented}"
