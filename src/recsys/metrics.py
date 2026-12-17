"""Ranking metrics for one user's list, plus catalogue coverage.

`ranked` is a list of video ids, best first. `gains` maps the user's answer-key
videos to their relevance gain (0-3). A video is a hit if its gain >= `min_gain`.
"""

import numpy as np


def recall_at_k(ranked, gains, k, min_gain=1):
    """Share of the user's relevant videos that appear in the top k."""
    relevant = {v for v, g in gains.items() if g >= min_gain}
    if not relevant:
        return np.nan
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def dcg(gains_in_order):
    """Sum of gains, each divided by log2(position + 1)."""
    gains_in_order = np.asarray(gains_in_order, dtype=float)
    positions = np.arange(1, len(gains_in_order) + 1)
    return float(np.sum(gains_in_order / np.log2(positions + 1)))


def ndcg_at_k(ranked, gains, k):
    """DCG of the list divided by the DCG of the best possible list (linear gains)."""
    ideal = dcg(sorted(gains.values(), reverse=True)[:k])
    if ideal == 0:
        return np.nan
    return dcg([gains.get(v, 0) for v in ranked[:k]]) / ideal


def list_similarity(categories):
    """Share of video pairs in one list that have the same category.

    1 = every video has the same category, 0 = all different. Lower is more varied.
    """
    n = len(categories)
    if n < 2:
        return np.nan
    counts = np.unique(np.asarray(categories), return_counts=True)[1]
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1)))


def coverage_at_k(ranked_lists, catalogue_size, k):
    """Share of the catalogue that appears in at least one user's top k."""
    shown = {v for ranked in ranked_lists for v in ranked[:k]}
    return len(shown) / catalogue_size
