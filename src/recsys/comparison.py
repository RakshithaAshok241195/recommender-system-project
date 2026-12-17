"""Compare recommenders over several months, so one lucky month cannot decide.

Each month is its own test: learn from everything before it, then predict it.
Results are tables with one row per (month, user) and one column per metric.
"""

import numpy as np
import pandas as pd

from recsys.data import TEST_START, make_split
from recsys.evaluate import evaluate, recommend
from recsys.ranking import FEATURES, build_candidates, to_lists, train_ranker


def monthly_splits(inter, first, last):
    """One split per month from `first` to `last`, e.g. "2025-07" to "2025-11"."""
    starts = pd.date_range(first, last, freq="MS")
    if starts[-1] >= TEST_START:
        raise ValueError("December is the final test month. Do not use it here.")
    return {
        start.strftime("%Y-%m"): make_split(
            inter, start, start + pd.DateOffset(months=1)
        )
        for start in starts
    }


def compare_model(make_model, splits, users, videos, seeds=(None,)):
    """Score one recommender in every month.

    `make_model` builds a fresh model. With several `seeds` it is called once per seed
    and the scores are averaged, which removes the luck of a random order.
    """
    results = {}
    for month, split in splits.items():
        user_ids = split.truth["user_id"].unique()
        runs = []
        for seed in seeds:
            model = make_model() if seed is None else make_model(seed)
            model.fit(split.history, users, videos, split.cutoff)
            lists = recommend(model, split, videos, user_ids)
            runs.append(evaluate(lists, split, videos)[1])
        results[month] = sum(runs) / len(runs)
    return pd.concat(results, names=["month", "user"])


def rank_months(inter, splits, users, videos, features=FEATURES, months_back=3):
    """Ranked lists per month; each month's ranker learns from the months before it."""
    tables = {}

    def table_for(start):
        if start not in tables:
            split = make_split(inter, start, start + pd.DateOffset(months=1))
            table = build_candidates(split, users, videos)
            table["group"] = start.strftime("%Y-%m") + "_" + table["user_id"]
            tables[start] = table
        return tables[start]

    ranked = {}
    for month, split in splits.items():
        past = [
            table_for(split.cutoff - pd.DateOffset(months=back))
            for back in range(months_back, 0, -1)
        ]
        ranker = train_ranker(pd.concat(past, ignore_index=True), features)
        current = table_for(split.cutoff)
        ranked[month] = to_lists(current, ranker.predict(current[features]))
    return ranked


def score_lists(lists_by_month, splits, videos):
    """Score ready-made lists, such as the ranker's, in every month."""
    return pd.concat(
        {m: evaluate(lists_by_month[m], splits[m], videos)[1] for m in splits},
        names=["month", "user"],
    )


def mean_difference(a, b, metric="NDCG@10", n_boot=4000, seed=42):
    """Average of a - b, with a 95% confidence interval.

    Resamples whole users, because one user's months are not independent. If the
    interval contains 0, the difference could be luck.
    """
    difference = (a[metric] - b[metric]).dropna()
    per_user = difference.groupby("user").agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_user), (n_boot, len(per_user)))
    totals = per_user[picks].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return {"difference": difference.mean(), "low": low, "high": high}
