"""Unit tests for the §8 metric implementations (pure logic, no network)."""

from __future__ import annotations

from eval import metrics  # noqa: E402  (eval is a package)

from auto_medical_coder.models import category_of


def test_category_of():
    assert category_of("E11.9") == "E11"
    assert category_of("I10") == "I10"
    assert category_of("A41.51") == "A41"


def test_recall_at_5_exact():
    preds = ["E11.9", "I10", "F33.2"]
    gold = {"E11.9", "N18.3"}
    # top5 ∩ gold = {E11.9} => 1/2
    assert metrics.recall_at_k(preds, gold, k=5, granularity=metrics.EXACT) == 0.5


def test_recall_full_hit():
    preds = ["E11.9", "N18.3"]
    gold = {"E11.9", "N18.3"}
    assert metrics.recall_at_k(preds, gold, k=5) == 1.0


def test_recall_category_granularity_lenifies_specificity():
    preds = ["E11.9"]  # wrong exact, right category
    gold = {"E11.22"}
    assert metrics.recall_at_k(preds, gold, k=5, granularity=metrics.EXACT) == 0.0
    assert metrics.recall_at_k(preds, gold, k=5, granularity=metrics.CATEGORY) == 1.0


def test_precision_at_5():
    preds = ["E11.9", "I10", "J44.9", "F33.2", "N39.0"]
    gold = {"E11.9", "F33.2"}
    assert metrics.precision_at_k(preds, gold, k=5) == 2 / 5


def test_hallucination_rate_zero_when_all_in_catalogue():
    preds = [["E11.9", "I10"], ["J44.1"]]
    cat = {"E11.9", "I10", "J44.1"}
    assert metrics.hallucination_rate(preds, cat) == 0.0


def test_hallucination_rate_counts_invented():
    preds = [["E11.9", "ZZZ99", "FOO.1"], ["I10"]]
    cat = {"E11.9", "I10"}
    # 4 total predictions; 2 not in catalogue => 0.5
    assert metrics.hallucination_rate(preds, cat) == 0.5


def test_aggregate_averages_over_notes():
    cases = [
        (["E11.9"], {"E11.9"}),  # recall 1.0
        (["I10"], {"J44.9"}),  # recall 0.0
    ]
    agg = metrics.aggregate(cases, granularity=metrics.EXACT)
    assert agg.n_notes == 2
    assert abs(agg.recall_at_5 - 0.5) < 1e-9
