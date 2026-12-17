"""Stage 2 setup: collect candidates from every source and describe them with features.

To avoid leakage, the retrieval models are refitted before each label month. The ranker
then learns from retrieval scores that never saw the answers, as in real use.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from recsys.data import make_split
from recsys.evaluate import recommend
from recsys.retrieval.ials import IALS
from recsys.retrieval.item_knn import ItemKNN
from recsys.retrieval.popularity import FavouriteCategory, Popularity


FEATURES = [
    "ials_score",
    "knn_score",
    "in_favourites",
    "favourite_position",
    "trending",
    "days_since_upload",
]


def train_ranker(table, features=FEATURES):
    """Learn to order each user's candidates so that high-gain videos come first."""
    ranker = LGBMRanker(
        objective="lambdarank",
        label_gain=[0, 1, 2, 3],  # same linear gains as our NDCG
        n_estimators=100,
        num_leaves=7,
        learning_rate=0.05,
        min_child_samples=100,
        random_state=42,
        verbose=-1,
    )
    list_sizes = table.groupby("group", sort=False).size()
    return ranker.fit(table[features], table["gain"], group=list_sizes)


def build_candidates(split, users, videos, per_source=100):
    """One row per (user, suggested video), with features and the true `gain`.

    Candidates are the union of each source's top `per_source` videos.
    """
    sources = [FavouriteCategory(), IALS(), ItemKNN()]
    for model in sources:
        model.fit(split.history, users, videos, split.cutoff)
    _, ials, knn = sources
    trending = Popularity(window_days=30).fit(
        split.history, users, videos, split.cutoff
    )
    user_ids = split.truth["user_id"].unique()
    lists = [recommend(m, split, videos, user_ids, per_source) for m in sources]
    favourites = users.set_index("user_id")["preferred_categories"]
    info = videos.set_index("video_id")

    parts = []
    for user in user_ids:
        pool = sorted(set().union(*(source[user] for source in lists)))
        rows = info.loc[pool]
        position = {c: n for n, c in enumerate(favourites[user])}
        parts.append(
            pd.DataFrame(
                {
                    "user_id": user,
                    "video_id": pool,
                    "ials_score": ials.score(user, pool),
                    "knn_score": knn.score(user, pool),
                    "in_favourites": rows["category"].isin(position).to_numpy(int),
                    # Missing (NaN) when the category is not a favourite.
                    "favourite_position": rows["category"].map(position).to_numpy(float),
                    "trending": trending.score(user, pool),
                    "days_since_upload": (split.cutoff - rows["upload_date"])
                    .dt.days.to_numpy(),
                    "video_length": rows["video_length"].to_numpy(),
                    "catalogue_views": rows["views"].to_numpy(),
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)
    table = table.merge(split.truth, on=["user_id", "video_id"], how="left")
    table["gain"] = table["gain"].fillna(0).astype(int)
    return table


def build_training_table(inter, users, videos, cutoff, months=3):
    """Candidates for the last `months` months before `cutoff`, one split per month.

    `group` identifies one ranked list: one user in one month.
    """
    parts = []
    for back in range(months, 0, -1):
        start = cutoff - pd.DateOffset(months=back)
        split = make_split(inter, start, start + pd.DateOffset(months=1))
        part = build_candidates(split, users, videos)
        part["group"] = start.strftime("%Y-%m") + "_" + part["user_id"]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def to_lists(table, scores, k=100):
    """Turn one score per candidate row into a ranked list of videos per user."""
    ranked = table.assign(score=np.asarray(scores)).sort_values(
        ["user_id", "score"], ascending=[True, False], kind="stable"
    )
    return {
        user: list(rows["video_id"].head(k)) for user, rows in ranked.groupby("user_id")
    }
