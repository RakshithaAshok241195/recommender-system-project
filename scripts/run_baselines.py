"""Score the baselines and candidate generators on the validation month (November).

Usage: python scripts/run_baselines.py
"""

from pathlib import Path

import pandas as pd

from recsys.data import load_raw, validation_split
from recsys.evaluate import bootstrap_ci, evaluate, recommend
from recsys.retrieval.ials import IALS
from recsys.retrieval.item_knn import ItemKNN
from recsys.retrieval.popularity import FavouriteCategory, Popularity, RandomBaseline

OUT = Path(__file__).resolve().parents[1] / "reports" / "results" / "baselines_val.csv"

MODELS = {
    "Random": RandomBaseline(),
    "Popularity (all-time)": Popularity(),
    "Trending (30 days)": Popularity(window_days=30),
    "Favourite category": FavouriteCategory(),
    "iALS": IALS(),
    "item-kNN": ItemKNN(),
}


def main():
    inter, users, videos = load_raw()
    split = validation_split(inter)
    user_ids = split.truth["user_id"].unique()
    print(f"{len(user_ids)} validation users, {len(split.truth)} answer-key pairs\n")

    rows = []
    for name, model in MODELS.items():
        model.fit(split.history, users, videos, split.cutoff)
        lists = recommend(model, split, videos, user_ids)
        summary, per_user = evaluate(lists, split, videos)
        low, high = bootstrap_ci(per_user["NDCG@10"])
        rows.append({"Model": name, **summary, "NDCG@10 low": low, "NDCG@10 high": high})

    table = pd.DataFrame(rows).set_index("Model").round(4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT)
    print(table.to_string())


if __name__ == "__main__":
    main()
