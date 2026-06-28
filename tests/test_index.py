"""Phase 0 acceptance: querying 'type 2 diabetes' returns an E11.* in the top-5 (execute-plan §10)."""

from __future__ import annotations

import pytest

from auto_medical_coder import index


@pytest.fixture(scope="module")
def built_index():
    """Build the index once for the whole module (slow: first call embeds ~70k codes)."""
    index.build_index()
    return index


def test_index_built(built_index):
    assert built_index.collection_count() > 60_000


def test_query_returns_e11_for_diabetes(built_index):
    hits = index.query("type 2 diabetes, no complications", k=5)
    assert len(hits) == 5
    assert any(h.code.startswith("E11") for h in hits), [h.code for h in hits]


def test_query_returns_i10_for_hypertension(built_index):
    hits = index.query("essential hypertension", k=5)
    assert any(h.code.startswith("I1") for h in hits), [h.code for h in hits]


def test_hits_have_scores_in_unit_interval(built_index):
    hits = index.query("pneumonia", k=5)
    for h in hits:
        assert 0.0 <= h.score <= 1.0
