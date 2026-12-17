"""Simple baselines that every later model has to beat.

All recommenders share one interface: `fit(history, users, videos, cutoff)` and
`score(user_id, video_ids)`, which returns one score per video (higher = better).
"""

import numpy as np
import pandas as pd


class RandomBaseline:
    """Random scores: the floor."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def fit(self, history, users, videos, cutoff):
        return self

    def score(self, user_id, video_ids):
        return self.rng.random(len(video_ids))


class Popularity:
    """Most-engaged videos, the same for everyone.

    Counts interactions with gain >= 1. With `window_days`, only the last days before
    the cutoff count, which gives the "trending" baseline.
    """

    def __init__(self, window_days=None):
        self.window_days = window_days

    def fit(self, history, users, videos, cutoff):
        relevant = history[history["gain"] >= 1]
        if self.window_days is not None:
            start = cutoff - pd.Timedelta(days=self.window_days)
            relevant = relevant[relevant["interaction_timestamp"] >= start]
        self.counts = relevant["video_id"].value_counts()
        return self

    def score(self, user_id, video_ids):
        return self.counts.reindex(video_ids, fill_value=0).to_numpy(dtype=float)


class FavouriteCategory:
    """Videos from the user's stated favourite categories.

    Inside the favourites, trending videos come first. With a `seed`, the order is
    random instead, which shows how much of a score is down to lucky ordering.
    """

    def __init__(self, window_days=30, seed=None):
        self.trending = Popularity(window_days)
        self.rng = None if seed is None else np.random.default_rng(seed)

    def fit(self, history, users, videos, cutoff):
        self.trending.fit(history, users, videos, cutoff)
        self.category = videos.set_index("video_id")["category"]
        self.favourites = users.set_index("user_id")["preferred_categories"]
        return self

    def score(self, user_id, video_ids):
        in_favourites = self.category.loc[video_ids].isin(self.favourites[user_id])
        if self.rng is not None:
            return in_favourites.to_numpy(dtype=float) + 0.5 * self.rng.random(
                len(video_ids)
            )
        trend = self.trending.score(user_id, video_ids)
        # trend / (max + 1) stays below 1, so it only orders videos within each group.
        return in_favourites.to_numpy(dtype=float) + trend / (trend.max() + 1)
