"""item-kNN checked against similarities worked out by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from recsys.retrieval.item_knn import ItemKNN

USERS = pd.DataFrame({"user_id": ["anna", "ben", "cara", "you"]})
VIDEOS = pd.DataFrame({"video_id": ["A", "B", "C", "new"]})
# A and B share two viewers (Anna, Ben); A and C share one (Cara). You watched A.
HISTORY = pd.DataFrame(
    [
        ("anna", "A", 1),
        ("anna", "B", 1),
        ("ben", "A", 1),
        ("ben", "B", 1),
        ("cara", "A", 1),
        ("cara", "C", 1),
        ("you", "A", 1),
    ],
    columns=["user_id", "video_id", "gain"],
)


def test_scores_match_cosine_similarity_by_hand():
    model = ItemKNN(k=3).fit(HISTORY, USERS, VIDEOS, None)
    # A has 4 viewers, B has 2, C has 1; "new" has none.
    expected = [2 / math.sqrt(4 * 2), 1 / math.sqrt(4 * 1), 0]
    assert model.score("you", ["B", "C", "new"]) == pytest.approx(expected)


def test_keeps_only_k_neighbours():
    model = ItemKNN(k=1).fit(HISTORY, USERS, VIDEOS, None)
    assert np.all((model.similarity > 0).sum(axis=1) <= 1)


def test_shrinkage_lowers_similarity():
    plain = ItemKNN(k=3).fit(HISTORY, USERS, VIDEOS, None)
    shrunk = ItemKNN(k=3, shrink=5).fit(HISTORY, USERS, VIDEOS, None)
    assert shrunk.score("you", ["B"]) < plain.score("you", ["B"])
