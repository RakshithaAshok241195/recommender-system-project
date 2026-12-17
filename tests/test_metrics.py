"""Metrics checked against values worked out by hand."""

import math

import pytest

from recsys.metrics import coverage_at_k, ndcg_at_k, recall_at_k

GAINS = {"a": 3, "b": 2, "c": 1, "d": 0}  # d was skipped


def test_recall_counts_only_relevant_videos():
    # Relevant: a, b, c. The top 2 contains a; d was skipped, so it is not a hit.
    assert recall_at_k(["a", "d", "b"], GAINS, 2) == pytest.approx(1 / 3)


def test_recall_with_stricter_hit_definition():
    assert recall_at_k(["a", "c"], GAINS, 2, min_gain=2) == pytest.approx(1 / 2)


def test_ndcg_by_hand():
    # DCG = 1/log2(2) + 3/log2(3); ideal order a, b = 3/log2(2) + 2/log2(3)
    expected = (1 + 3 / math.log2(3)) / (3 + 2 / math.log2(3))
    assert ndcg_at_k(["c", "a"], GAINS, 2) == pytest.approx(expected)


def test_ndcg_limits():
    assert ndcg_at_k(["a", "b", "c"], GAINS, 10) == pytest.approx(1)
    assert ndcg_at_k(["x", "y"], GAINS, 10) == 0


def test_users_without_relevant_videos_are_undefined():
    assert math.isnan(ndcg_at_k(["d"], {"d": 0}, 10))
    assert math.isnan(recall_at_k(["d"], {"d": 0}, 10))


def test_coverage():
    assert coverage_at_k([["a", "b"], ["a", "c"]], 10, 2) == pytest.approx(0.3)
