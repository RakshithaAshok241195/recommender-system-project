"""Calculate the November recommendations once and save them for the Streamlit demo.

Only model output is saved. Course IDs, video lengths and watch history are left out.
Running this needs the course data in data/raw/.
"""
import json
import random
from pathlib import Path

import numpy as np

from recsys.data import load_raw, validation_split
from recsys.evaluate import evaluate, recommend
from recsys.ranking import FEATURES, build_candidates, build_training_table, to_lists, train_ranker
from recsys.retrieval.popularity import Popularity

LABELS = dict(zip(FEATURES, ["iALS taste match", "Similar to videos you watched", "In your preferred categories", "Order of your preferences", "Popular this month", "Video age"]))

inter, users, videos = load_raw()
split = validation_split(inter)
ids = split.truth["user_id"].unique()
category = videos.set_index("video_id")["category"].to_dict()

ranker = train_ranker(build_training_table(inter, users, videos, split.cutoff))
table = build_candidates(split, users, videos)
table["score"] = ranker.predict(table[FEATURES])
parts = ranker.booster_.predict(table[FEATURES], pred_contrib=True)[:, :-1]   # what raised each score
full = to_lists(table, table["score"], k=1000)
popular = recommend(Popularity().fit(split.history, users, videos, split.cutoff), split, videos, ids)


def capped(ranked, limit):
    top, rest, used = [], [], {}
    for v in ranked:
        c = category[v]
        if len(top) < 10 and used.get(c, 0) < limit:
            top.append(v)
            used[c] = used.get(c, 0) + 1
        else:
            rest.append(v)
    return (top + rest)[:100]


average = {}
for limit in (1, 2, 3, 4, 5, 10):
    m, _ = evaluate({u: capped(r, limit) for u, r in full.items()}, split, videos)
    average[limit] = [round(m["NDCG@10"], 3), round(m["Similarity@10"], 2)]

history = split.history.sort_values("interaction_timestamp")
# The first avatar is the example user from the slides. The other two are random men aged 18 to 35.
about = users.set_index("user_id")
young = [u for u in ids if about.loc[u, "gender"] == "Male" and 18 <= about.loc[u, "age"] <= 35 and (history["user_id"] == u).sum() >= 60]
chosen = ["u_00000"] + random.Random(42).sample(sorted(young), 2)
prefs = users.set_index("user_id")["preferred_categories"]
reason = {}
for (u, v), row in zip(zip(table["user_id"], table["video_id"]), parts):
    reason[u, v] = [LABELS[FEATURES[i]] for i in np.argsort(-row)[:2] if row[i] > 0]


alias = {}   # video ID -> a new number that only exists in this demo


def number(v):
    return alias.setdefault(v, len(alias) + 1)


def card(v, why=None):
    return {"id": number(v), "c": category[v], **({"w": why} if why else {})}


data = {"average": average, "users": {}}
for n, u in enumerate(chosen, start=1):
    # Keep the candidates any limit could need: the first 10 of each category, best first.
    count, keep = {}, []
    for v in full[u]:
        count[category[v]] = count.get(category[v], 0) + 1
        if count[category[v]] <= 10:
            keep.append(v)
    data["users"][f"User {n}"] = {
        "likes": prefs[u],
        "popular": [card(v) for v in popular[u][:10]],
        "ranked": [card(v, reason[u, v]) for v in keep],
        "check": {k: [number(v) for v in capped(full[u], k)[:10]] for k in average},
    }
(Path(__file__).parent / "assets" / "data.json").write_text(json.dumps(data), encoding="utf-8")
print("Saved", list(data["users"]))
