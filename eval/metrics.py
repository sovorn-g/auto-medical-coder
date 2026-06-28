"""Metric implementations for multi-label clinical coding (execute-plan §8).

Coding is **multi-label**: per note we have a gold set ``G`` and a ranked prediction list ``P``.
All metrics are computed at two granularities:
  - ``exact``: full dotted code match (``E11.9``).
  - ``category``: both sides truncated to the 3-char ICD category (``E11``) before matching.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from auto_medical_coder.models import category_of

EXACT = "exact"
CATEGORY = "category"


@dataclass
class NoteMetrics:
    recall_at_5: float
    precision_at_5: float


def _to_set(vals: Iterable[str], granularity: str) -> set[str]:
    return {category_of(v) if granularity == CATEGORY else v for v in vals}


def recall_at_k(
    preds: Sequence[str], gold_set: set[str], k: int = 5, granularity: str = EXACT
) -> float:
    """``|topk(P) ∩ G| / |G|`` for one note (0.0 when gold is empty)."""
    if not gold_set:
        return 0.0
    g = _to_set(gold_set, granularity)
    topk = _to_set(preds[:k], granularity)
    if not g:
        return 0.0
    return len(topk & g) / len(g)


def precision_at_k(
    preds: Sequence[str], gold_set: set[str], k: int = 5, granularity: str = EXACT
) -> float:
    """``|topk(P) ∩ G| / k`` for one note."""
    g = _to_set(gold_set, granularity)
    topk = _to_set(preds[:k], granularity)
    return len(topk & g) / k


def hallucination_rate(preds_per_note: Iterable[Sequence[str]], catalogue: Iterable[str]) -> float:
    """``(# predicted codes not in catalogue) / (# predicted codes)`` across all notes.

    A ``0.0`` rate means every suggested code is a real catalogue code. The RAG target is exactly 0.0.
    """
    cat = set(catalogue)
    total = 0
    invented = 0
    for preds in preds_per_note:
        for code in preds:
            total += 1
            if code not in cat:
                invented += 1
    return invented / total if total else 0.0


@dataclass
class Aggregate:
    granularity: str
    recall_at_5: float
    precision_at_5: float
    n_notes: int


def aggregate(
    cases: Iterable[tuple[Sequence[str], Sequence[str]]], granularity: str = EXACT, k: int = 5
) -> Aggregate:
    """Average Recall@k and Precision@k over many ``(preds, gold)`` cases."""
    recall_sum = 0.0
    prec_sum = 0.0
    n = 0
    for preds, gold in cases:
        g = _to_set(gold, granularity)
        recall_sum += recall_at_k(preds, g, k, granularity)
        prec_sum += precision_at_k(preds, g, k, granularity)
        n += 1
    if n == 0:
        return Aggregate(granularity=granularity, recall_at_5=0.0, precision_at_5=0.0, n_notes=0)
    return Aggregate(
        granularity=granularity,
        recall_at_5=recall_sum / n,
        precision_at_5=prec_sum / n,
        n_notes=n,
    )
