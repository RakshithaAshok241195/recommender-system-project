"""Content-based recommender: a taste profile learned from viewing (Aggarwal, Ch. 4)."""

import numpy as np


class TasteProfile:
    """Describe each user by how their engagement is spread over the categories.

    A user with 60% of their engagement in Cooking scores every Cooking video 0.6.
    Unlike FavouriteCategory, it never uses the favourites that users stated.
    Category says nothing about which video inside it is better, so ties are random.
    """

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def fit(self, history, users, videos, cutoff):
        self.category = videos.set_index("video_id")["category"]
        engaged = history.assign(category=history["video_id"].map(self.category))
        totals = engaged.pivot_table(
            index="user_id",
            columns="category",
            values="gain",
            aggfunc="sum",
            fill_value=0,
        )
        totals = totals[totals.sum(axis=1) > 0]
        self.profiles = totals.div(totals.sum(axis=1), axis=0)
        return self

    def score(self, user_id, video_ids):
        tie_break = 1e-6 * self.rng.random(len(video_ids))
        if user_id not in self.profiles.index:
            return tie_break  # no history, so no taste to learn from
        match = self.category.loc[video_ids].map(self.profiles.loc[user_id])
        return match.fillna(0).to_numpy(dtype=float) + tie_break
