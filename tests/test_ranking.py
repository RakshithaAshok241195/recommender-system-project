"""The ranker's training data must never contain the future."""

import pandas as pd

import recsys.ranking as ranking


def test_training_months_end_at_the_cutoff(monkeypatch):
    used = []

    def record_split(inter, start, end):
        used.append((start, end))
        return start

    monkeypatch.setattr(ranking, "make_split", record_split)
    monkeypatch.setattr(
        ranking,
        "build_candidates",
        lambda split, users, videos: pd.DataFrame({"user_id": ["u1"]}),
    )
    cutoff = pd.Timestamp("2025-11-01")
    table = ranking.build_training_table(None, None, None, cutoff, months=2)
    assert used == [
        (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-10-01")),
        (pd.Timestamp("2025-10-01"), cutoff),
    ]
    # The same user in two months is two separate ranked lists.
    assert table["group"].nunique() == 2


def test_to_lists_orders_by_score():
    table = pd.DataFrame({"user_id": ["u1"] * 3, "video_id": ["a", "b", "c"]})
    assert ranking.to_lists(table, [0.1, 0.9, 0.5], k=2) == {"u1": ["b", "c"]}
