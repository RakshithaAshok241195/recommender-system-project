"""Load the raw tables, grade each interaction, and split by time."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Split boundaries (EDA step 8): train Jan-Oct, validation Nov, test Dec 2025.
VAL_START = pd.Timestamp("2025-11-01")
TEST_START = pd.Timestamp("2025-12-01")
TEST_END = pd.Timestamp("2026-01-01")

# Completion at which the like/share/comment rate jumps from 13% to 34% (EDA step 2).
FULL_WATCH = 0.8


def load_raw(raw_dir=RAW_DIR):
    """Return (interactions, users, videos); interactions get a `gain` column."""
    raw_dir = Path(raw_dir)
    inter = pd.read_csv(
        raw_dir / "interactions.csv", parse_dates=["interaction_timestamp"]
    )
    users = pd.read_csv(raw_dir / "users.csv")
    videos = pd.read_csv(raw_dir / "videos.csv", parse_dates=["upload_date"])
    users["preferred_categories"] = users["preferred_categories"].str.split("|")
    inter["gain"] = relevance_gain(inter)
    return inter, users, videos


def relevance_gain(inter):
    """Grade each interaction from 0 to 3.

    3 = liked, shared or commented (even if the video was skipped)
    2 = no action, watched at least 80%
    1 = no action, watched less than 80%
    0 = skipped
    """
    acted = inter[["liked", "shared", "commented"]].max(axis=1) == 1
    skipped = inter["interaction_type"] == "skip"
    watched_fully = inter["completion_rate"] >= FULL_WATCH
    return np.select([acted, skipped, watched_fully], [3, 0, 2], default=1)


def engagement_matrix(history, users, videos):
    """Users x videos table of engagement strength: the summed gains of each pair."""
    rows = history["user_id"].map({u: n for n, u in enumerate(users["user_id"])})
    cols = history["video_id"].map({v: n for n, v in enumerate(videos["video_id"])})
    strength = np.zeros((len(users), len(videos)))
    np.add.at(strength, (rows, cols), history["gain"])
    return strength


@dataclass
class EvalSplit:
    """What a model may see (`history`) and what it must predict (`truth`)."""

    cutoff: pd.Timestamp
    history: pd.DataFrame  # every interaction before the cutoff
    truth: pd.DataFrame  # user_id, video_id, gain: best gain per pair in the window
    allow_rewatch: bool = False


def make_split(inter, cutoff, end, allow_rewatch=False):
    """Split at `cutoff`; the answer key is everything in [cutoff, end).

    By default, videos the user already watched before the cutoff are dropped from
    the answer key, so the task is discovery (EDA step 7). Set `allow_rewatch` for
    the robustness check.
    """
    time = inter["interaction_timestamp"]
    history = inter[time < cutoff]
    window = inter[(time >= cutoff) & (time < end)]
    truth = window.groupby(["user_id", "video_id"], as_index=False)["gain"].max()
    if not allow_rewatch:
        seen = pd.MultiIndex.from_frame(history[["user_id", "video_id"]])
        pairs = pd.MultiIndex.from_frame(truth[["user_id", "video_id"]])
        truth = truth[~pairs.isin(seen)].reset_index(drop=True)
    return EvalSplit(cutoff, history, truth, allow_rewatch)


def validation_split(inter, **kwargs):
    """Learn from Jan-Oct, predict November. Use this one while developing."""
    return make_split(inter, VAL_START, TEST_START, **kwargs)


def test_split(inter, **kwargs):
    """Learn from Jan-Nov, predict December. Run once, for the final results."""
    return make_split(inter, TEST_START, TEST_END, **kwargs)


# Stop pytest from collecting this function as a test.
test_split.__test__ = False
