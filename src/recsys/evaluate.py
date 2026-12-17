"""Score any recommender under one shared protocol, so results are comparable."""

import numpy as np
import pandas as pd

from recsys.metrics import coverage_at_k, list_similarity, ndcg_at_k, recall_at_k


def recommend(model, split, videos, user_ids, k=100):
    """Top-k video ids per user, best first.

    Only videos uploaded before the cutoff can be recommended, and (unless the split
    allows rewatches) not the ones the user has already watched.
    """
    available = videos.loc[videos["upload_date"] < split.cutoff, "video_id"].to_numpy()
    seen = split.history.groupby("user_id")["video_id"].agg(set).to_dict()
    lists = {}
    for user in user_ids:
        scores = np.asarray(model.score(user, available), dtype=float)
        order = available[np.argsort(-scores, kind="stable")]
        if not split.allow_rewatch:
            watched = seen.get(user, set())
            order = [v for v in order if v not in watched]
        lists[user] = list(order[:k])
    return lists


def evaluate(lists, split, videos, min_gain=1):
    """Return (summary dict, per-user DataFrame) for the recommended lists."""
    truth = {
        user: dict(zip(rows["video_id"], rows["gain"]))
        for user, rows in split.truth.groupby("user_id")
    }
    category = videos.set_index("video_id")["category"].to_dict()
    per_user = pd.DataFrame(
        {
            user: {
                "NDCG@10": ndcg_at_k(lists[user], gains, 10),
                "Recall@10": recall_at_k(lists[user], gains, 10, min_gain),
                "Recall@100": recall_at_k(lists[user], gains, 100, min_gain),
                "Similarity@10": list_similarity(
                    [category[v] for v in lists[user][:10]]
                ),
            }
            for user, gains in truth.items()
        }
    ).T
    available = (videos["upload_date"] < split.cutoff).sum()
    summary = per_user.mean().to_dict()
    summary["Coverage@10"] = coverage_at_k(lists.values(), available, 10)
    return summary, per_user


def bootstrap_ci(values, n_boot=2000, seed=42):
    """95% confidence interval of a mean, resampling users with replacement.

    For "does A beat B?", pass the per-user differences A - B.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
