"""Taste profile, list similarity and the multi-month comparison."""

import numpy as np
import pandas as pd
import pytest

from recsys.comparison import mean_difference, monthly_splits
from recsys.metrics import list_similarity
from recsys.retrieval.taste_profile import TasteProfile


def test_list_similarity():
    assert list_similarity(["a", "a", "a"]) == 1
    assert list_similarity(["a", "b", "c"]) == 0
    # 6 pairs, of which (a, a) is the only one that matches.
    assert list_similarity(["a", "a", "b", "c"]) == pytest.approx(1 / 6)


def test_taste_profile_follows_engagement():
    videos = pd.DataFrame(
        {"video_id": ["c1", "c2", "s1", "t1"], "category": ["cook", "cook", "sport", "travel"]}
    )
    history = pd.DataFrame(
        {"user_id": "u1", "video_id": ["c1", "s1"], "gain": [3, 1]}
    )
    model = TasteProfile().fit(history, None, videos, None)
    assert model.score("u1", ["c2", "s1", "t1"]) == pytest.approx([0.75, 0.25, 0], abs=1e-5)
    assert np.allclose(model.score("new user", ["c2"]), 0, atol=1e-5)


def test_december_is_protected():
    inter = pd.DataFrame(
        {
            "interaction_timestamp": pd.to_datetime(["2025-01-01"]),
            "user_id": "u1",
            "video_id": "v1",
            "gain": 1,
        }
    )
    assert list(monthly_splits(inter, "2025-10", "2025-11")) == ["2025-10", "2025-11"]
    with pytest.raises(ValueError, match="December"):
        monthly_splits(inter, "2025-11", "2025-12")


def test_mean_difference():
    index = pd.MultiIndex.from_product([["m1", "m2"], ["u1", "u2"]], names=["month", "user"])
    a = pd.DataFrame({"NDCG@10": [0.5, 0.5, 0.5, 0.5]}, index=index)
    result = mean_difference(a, a - 0.1)
    assert result == pytest.approx({"difference": 0.1, "low": 0.1, "high": 0.1})
