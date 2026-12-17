"""Relevance grading, the temporal split and the no-leakage rules, on toy data."""

import numpy as np
import pandas as pd

from recsys.data import make_split, relevance_gain
from recsys.evaluate import recommend

CUTOFF = pd.Timestamp("2025-11-01")
END = pd.Timestamp("2025-12-01")


def toy_interactions():
    rows = [
        ("u1", "old", "2025-10-31 23:59", 1),
        ("u1", "old", "2025-11-05", 3),  # rewatch
        ("u1", "new", "2025-11-01 00:00", 1),
        ("u1", "new", "2025-11-09", 3),  # same video again: keep the best gain
        ("u1", "late", "2025-12-01 00:00", 2),  # after the window
    ]
    df = pd.DataFrame(
        rows, columns=["user_id", "video_id", "interaction_timestamp", "gain"]
    )
    df["interaction_timestamp"] = pd.to_datetime(
        df["interaction_timestamp"], format="mixed"
    )
    return df


class ConstantModel:
    def score(self, user_id, video_ids):
        return np.zeros(len(video_ids))


def test_relevance_gain():
    df = pd.DataFrame(
        {
            "liked": [1, 0, 0, 0, 1],
            "shared": 0,
            "commented": 0,
            "interaction_type": ["like", "view", "view", "skip", "skip"],
            "completion_rate": [0.3, 0.8, 0.79, 0.1, 0.1],
        }
    )
    assert list(relevance_gain(df)) == [3, 2, 1, 0, 3]


def test_split_is_temporal_and_drops_rewatches():
    split = make_split(toy_interactions(), CUTOFF, END)
    assert split.history["interaction_timestamp"].max() < CUTOFF
    assert split.truth.to_dict("records") == [
        {"user_id": "u1", "video_id": "new", "gain": 3}
    ]


def test_split_can_keep_rewatches():
    split = make_split(toy_interactions(), CUTOFF, END, allow_rewatch=True)
    assert set(split.truth["video_id"]) == {"old", "new"}


def test_recommend_skips_watched_and_unpublished_videos():
    videos = pd.DataFrame(
        {
            "video_id": ["old", "new", "future"],
            "upload_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-11-01"]),
        }
    )
    split = make_split(toy_interactions(), CUTOFF, END)
    assert recommend(ConstantModel(), split, videos, ["u1"]) == {"u1": ["new"]}
