"""Try settings for a candidate generator on the validation month (November).

Usage: python scripts/tune_retrieval.py ials
       python scripts/tune_retrieval.py item_knn
"""

import sys
from itertools import product
from pathlib import Path

import pandas as pd

from recsys.data import load_raw, validation_split
from recsys.evaluate import evaluate, recommend
from recsys.retrieval.ials import IALS
from recsys.retrieval.item_knn import ItemKNN

RESULTS = Path(__file__).resolve().parents[1] / "reports" / "results"

GRIDS = {
    "ials": (
        IALS,
        {"factors": [4, 8, 16, 32], "reg": [1, 10, 50, 100], "alpha": [0.1, 0.5, 2]},
    ),
    "item_knn": (
        ItemKNN,
        {"k": [10, 20, 50, 100, 200, 1000], "shrink": [0, 10, 50, 200]},
    ),
}


def main(name):
    model_class, grid = GRIDS[name]
    inter, users, videos = load_raw()
    split = validation_split(inter)
    user_ids = split.truth["user_id"].unique()

    rows = []
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        model = model_class(**params).fit(split.history, users, videos, split.cutoff)
        lists = recommend(model, split, videos, user_ids)
        summary, _ = evaluate(lists, split, videos)
        rows.append({**params, **summary})

    # Candidate generators are tuned on Recall@100.
    table = pd.DataFrame(rows).sort_values("Recall@100", ascending=False).round(4)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"{name}_tuning_val.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in GRIDS:
        sys.exit(__doc__)
    main(sys.argv[1])
