"""Phase 2 — RAG-constrained coding (execute-plan §10).

Pipeline:

1. **Concept extraction** — a cheap LLM call pulls a handful of short candidate-diagnosis phrases
   from the note (e.g. "type 2 diabetes", "diabetic nephropathy", "stage 3 chronic kidney disease").
   The note itself is also used as a whole-note query so nothing is missed.
2. **Retrieval** — each concept (and the whole note) queries the local embedding index of the
   catalogue; results are pooled, de-duplicated by code, and capped by similarity score. The union
   is the **candidate set** — every candidate is, by construction, a real catalogue code.
3. **Select & rank** — the LLM is given the note + the enumerated candidate set and may choose
   *only* from it. Any code it returns that is not in the candidate set is dropped (the
   hallucination guard, invariant §7.1).

Evidence spans (Phase 3 invariants §7.2) are computed here too: the model returns a verbatim
``quote``; we resolve offsets with ``note.find(quote)`` and drop any suggestion whose quote isn't
found character-for-character. Suggestions are then sorted by confidence and re-ranked 1..N.
"""

from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from auto_medical_coder import index
from auto_medical_coder.llm import LLMClient, LLMOutputError
from auto_medical_coder.models import CodeSuggestion, CodingResult, EvidenceSpan

log = logging.getLogger(__name__)

# Retrieval knobs (kept conservative; catalogue is ~75k codes).
MAX_CONCEPTS = 8
K_PER_CONCEPT = 6
K_NOTE_QUERY = 12
MAX_CANDIDATES = 60

_CONCEPT_SYSTEM = (
    "You are a clinical concept extractor. Read the note and return up to "
    f"{MAX_CONCEPTS} short candidate diagnosis / condition phrases (2-8 words each) that a coder "
    "would look up in an ICD-10-CM catalogue. One phrase per concept. Use the patient's actual "
    "problems; include complications and comorbidities. Do not include normal findings, the plan, "
    "or procedures. Return plain phrases, not codes."
)

_SELECT_SYSTEM = (
    "You are a careful ICD-10-CM coding assistant. You are given a clinical note and a candidate "
    "list of real ICD-10-CM codes (code --- description). Select the codes that are supported by "
    "the note and rank them by relevance (most relevant first). For each chosen code you MUST copy "
    "a short verbatim quote from the note, character-for-character, as evidence. "
    "IMPORTANT: choose ONLY from the candidate list — every code you return must appear in the "
    "candidate list exactly. Give each a confidence between 0 and 1."
)


class _Concepts(BaseModel):
    concepts: list[str] = []


class RawSuggestion(BaseModel):
    code: str
    description: str
    confidence: float = Field(ge=0.0, le=1.0)
    quote: str


class RawSuggestions(BaseModel):
    suggestions: list[RawSuggestion] = []


def rag_code(
    note: str,
    *,
    note_id: str | None = None,
    client: LLMClient | None = None,
    max_candidates: int = MAX_CANDIDATES,
) -> CodingResult:
    """RAG-constrained coding. See module docstring."""
    client = client or LLMClient()

    # 1. concepts + whole-note query
    concepts = _extract_concepts(note, client)
    queries = concepts + [note]
    candidates = _retrieve(queries, max_candidates)
    if not candidates:
        log.warning("[%s] retrieval returned no candidates", note_id)
        return CodingResult(note_id=note_id, suggestions=[])

    # 2. select/rank from candidates only
    raws = _select(note, list(candidates.items()), client)
    # 3. enforce invariants + finalise
    suggestions = _finalize(
        raws.suggestions, note, candidate_codes=candidates.keys(), note_id=note_id
    )
    return CodingResult(note_id=note_id, suggestions=suggestions)


def _extract_concepts(note: str, client: LLMClient) -> list[str]:
    try:
        out: _Concepts = client.complete_structured(_CONCEPT_SYSTEM, note, _Concepts)
        return [c.strip() for c in out.concepts if c.strip()][:MAX_CONCEPTS]
    except LLMOutputError as exc:
        log.warning("concept extraction failed (%s); falling back to whole-note retrieval", exc)
        return []


def _retrieve(queries: list[str], max_candidates: int) -> dict[str, str]:
    """Run index.query per query, pool by code (best score wins), cap at max_candidates by score."""
    best: dict[str, tuple[float, str]] = {}
    for q in queries:
        k = K_NOTE_QUERY if q == queries[-1] else K_PER_CONCEPT
        for hit in index.query(q, k=k):
            cur = best.get(hit.code)
            if cur is None or hit.score > cur[0]:
                best[hit.code] = (hit.score, hit.description)
    ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
    return {code: desc for code, (score, desc) in ranked[:max_candidates]}


def _select(note: str, candidates: list[tuple[str, str]], client: LLMClient) -> RawSuggestions:
    cand_lines = "\n".join(f"{i + 1}. {c} --- {d}" for i, (c, d) in enumerate(candidates))
    user = f"CANDIDATES (code --- description):\n{cand_lines}\n\nCLINICAL NOTE:\n{note}"
    try:
        return client.complete_structured(_SELECT_SYSTEM, user, RawSuggestions)
    except LLMOutputError as exc:
        log.error("rag selection LLM output error: %s", exc)
        return RawSuggestions(suggestions=[])


def _finalize(
    raws: list[RawSuggestion],
    note: str,
    *,
    candidate_codes,
    note_id: str | None,
) -> list[CodeSuggestion]:
    """Enforce invariants §7.1-§7.3 and return rank-sorted CodeSuggestions."""
    candidate_set = set(candidate_codes)
    seen: set[str] = set()
    kept: list[RawSuggestion] = []
    for r in raws:
        code = r.code.strip()
        if code not in candidate_set:  # invariant §7.1 (hallucination guard)
            log.info("[%s] dropping non-candidate code: %s", note_id, code)
            continue
        quote = r.quote.strip()
        start = note.find(quote) if quote else -1
        if start < 0:  # invariant §7.2 (evidence must be verbatim)
            log.info("[%s] dropping %s: quote not found verbatim", note_id, code)
            continue
        if code in seen:  # de-dup: keep first (highest confidence)
            continue
        seen.add(code)
        kept.append(r)
    # sort by confidence desc then re-rank 1..N (invariant §7.3)
    kept.sort(key=lambda r: r.confidence, reverse=True)
    out: list[CodeSuggestion] = []
    for rank, r in enumerate(kept, start=1):
        quote = r.quote.strip()
        start = note.find(quote)
        out.append(
            CodeSuggestion(
                code=r.code.strip(),
                description=r.description,
                confidence=r.confidence,
                evidence=EvidenceSpan(quote=quote, start=start, end=start + len(quote)),
                rank=rank,
            )
        )
    return out


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    note = "55 y/o male with type 2 diabetes and essential hypertension. A1c 6.9%."
    print(rag_code(note, note_id="demo"))
