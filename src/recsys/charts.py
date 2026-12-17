"""Slide-ready charts (16:9). Every number comes from the results that are passed in."""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

FIGURES = Path(__file__).resolve().parents[2] / "reports" / "figures"

INK, SOFT, GREY = "#14161f", "#6b7080", "#d3d7df"
ACCENT = "#fe2c55"  # our system, or the one thing to notice
FONT = {"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK}
TOPIC_COLOURS = ["#257de0", "#f2a600", "#00b894", "#7a4fd0", "#f47230", "#ee7fac"]


def _slide(title, subtitle):
    """An empty 16:9 canvas with a headline. Returns the figure."""
    fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
    fig.text(0.055, 0.90, title, fontsize=30, weight="bold", va="center")
    fig.text(0.055, 0.83, subtitle, fontsize=16, color=SOFT, va="center")
    return fig


def _canvas(fig):
    """One invisible drawing area, measured in inches."""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    return ax


def _box(ax, x, y, width, height, colour, radius=0.15, **style):
    """A rounded rectangle."""
    shape = f"round,pad=0,rounding_size={radius}"
    ax.add_patch(
        FancyBboxPatch((x, y), width, height, boxstyle=shape, fc=colour, **{"lw": 0, **style})
    )


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)  # so a notebook shows the returned figure once, not twice
    return fig


@plt.rc_context(FONT)
def results(all_months, ours="Ranker + cap"):
    """Ranking quality and repetition side by side, one row per method."""
    table = pd.DataFrame({name: rows.mean() for name, rows in all_months.items()}).T
    table = table.sort_values("NDCG@10")
    colours = [ACCENT if name == ours else GREY for name in table.index]
    fig = _slide(
        "As accurate as the best, with the most varied feed",
        "Average of July to December 2025",
    )
    panels = [
        ("NDCG@10", "Ranking quality (NDCG@10)", "higher is better", "{:.3f}", 0.20),
        ("Similarity@10", "Repetition (same-category pairs)", "lower is better", "{:.0%}", 0.62),
    ]
    for column, heading, hint, number, left in panels:
        ax = fig.add_axes([left, 0.07, 0.31, 0.60])
        ax.barh(table.index, table[column], height=0.58, color=colours)
        for row, (name, value) in enumerate(table[column].items()):
            ax.text(
                value + table[column].max() * 0.02, row, number.format(value),
                va="center", fontsize=15,
                weight="bold" if name == ours else "normal",
                color=ACCENT if name == ours else INK,
            )
        ax.set_xlim(0, table[column].max() * 1.15)
        ax.axis("off")
        fig.text(left, 0.735, heading, fontsize=17, weight="bold")
        fig.text(left, 0.695, hint, fontsize=13, color=SOFT)
        if left == 0.20:
            for row, name in enumerate(table.index):
                ax.text(
                    -table[column].max() * 0.03, row, name, ha="right", va="center",
                    fontsize=15, weight="bold" if name == ours else "normal",
                )
    return _save(fig, "results")


@plt.rc_context(FONT)
def phones(feeds, user, category):
    """The same user's top 10 from three systems, drawn as phone screens."""
    topics = Counter(category[v] for feed in feeds.values() for v in feed[user][:10])
    colour = dict(zip(topics, TOPIC_COLOURS))
    fig = _slide("Same person, three different feeds", "Top 10 videos for one user")
    ax = _canvas(fig)
    width, height = 2.75, 4.75
    for n, (name, feed) in enumerate(feeds.items()):
        last = n == len(feeds) - 1
        left, bottom = 0.95 + n * 4.35, 0.95
        _box(ax, left, bottom, width, height, INK, radius=0.32)
        _box(ax, left + 0.1, bottom + 0.1, width - 0.2, height - 0.2, "white", radius=0.24)
        ax.text(
            left + width / 2, bottom + height - 0.36, name, ha="center", va="center",
            fontsize=15, weight="bold", color=ACCENT if last else INK,
        )
        shown = [category[v] for v in feed[user][:10]]
        for place, topic in enumerate(shown):
            row, column = divmod(place, 2)
            x = left + 0.22 + column * 1.18
            y = bottom + height - 1.38 - row * 0.79
            _box(ax, x, y, 1.12, 0.72, colour[topic], radius=0.1)
            ax.text(
                x + 0.56, y + 0.36, topic, ha="center", va="center",
                fontsize=11.5, weight="bold", color="white" if colour[topic] in ("#257de0", "#7a4fd0") else INK,
            )
        topic, count = Counter(shown).most_common(1)[0]
        ax.text(
            left + width / 2, 0.52, f"{count} of 10 are {topic}", ha="center", va="center",
            fontsize=16, weight="bold" if last else "normal", color=ACCENT if last else INK,
        )
    return _save(fig, "phones")


@plt.rc_context(FONT)
def monthly_lead(all_months, a="Ranker", b="Favourites, shuffled", highlight="2025-11"):
    """How far `a` is ahead of `b` in every month."""
    lead = (all_months[a]["NDCG@10"] - all_months[b]["NDCG@10"]).groupby("month").mean()
    fig = _slide(
        "One good month can fool you",
        "How far our ranker was ahead of the simple favourites rule (NDCG@10)",
    )
    ax = fig.add_axes([0.07, 0.10, 0.86, 0.62])
    ax.bar(
        range(len(lead)), lead, width=0.55,
        color=[ACCENT if month == highlight else GREY for month in lead.index],
    )
    ax.axhline(0, color=INK, lw=1.2)
    room = lead.abs().max() * 0.05
    for n, (month, value) in enumerate(lead.items()):
        special = month == highlight
        up = value >= 0
        ax.text(
            n, value + (room if up else -room), f"{value:+.3f}", ha="center",
            va="bottom" if up else "top", fontsize=17,
            weight="bold" if special else "normal", color=ACCENT if special else INK,
        )
        ax.text(
            n, -room if up else room, pd.Timestamp(month).strftime("%B"), ha="center",
            va="top" if up else "bottom", fontsize=15, color=SOFT,
        )
    ax.set_ylim(lead.min() - 4 * room, lead.max() + 3 * room)
    ax.axis("off")
    return _save(fig, "monthly_lead")


@plt.rc_context(FONT)
def pipeline(n_videos, n_candidates, limit):
    """The three stages, and how many videos are left after each one."""
    fig = _slide("From hundreds of videos to one feed", "Our three-stage recommender")
    ax = _canvas(fig)
    stages = [
        ("1  Retrieval", "Find good candidates", "Favourites\niALS\nItem-kNN"),
        ("2  Ranking", "Put the best on top", "LightGBM\nwith six clues"),
        ("3  Reordering", "Keep the feed varied", f"At most {limit} videos\nper category"),
    ]
    for n, (name, goal, parts) in enumerate(stages):
        left = 0.75 + n * 4.15
        last = n == 2
        _box(ax, left, 2.35, 3.55, 3.05, ACCENT if last else "#f1f3f7", radius=0.22)
        main = "white" if last else INK
        ax.text(left + 0.3, 4.93, name, fontsize=20, weight="bold", va="center", color=main)
        ax.text(left + 0.3, 4.48, goal, fontsize=14, va="center", color="white" if last else SOFT)
        ax.text(left + 0.3, 3.95, parts, fontsize=17, va="top", linespacing=1.45, color=main)
        if not last:
            ax.annotate(
                "", (left + 4.08, 3.87), (left + 3.62, 3.87),
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2, "mutation_scale": 20},
            )
    counts = [f"{n_videos} → {n_candidates} videos", f"{n_candidates} videos in order", "Final top 10"]
    for n, text in enumerate(counts):
        ax.text(
            0.75 + n * 4.15 + 1.775, 1.75, text, ha="center", va="center", fontsize=18,
            weight="bold", color=ACCENT if n == 2 else INK,
        )
    return _save(fig, "pipeline")
