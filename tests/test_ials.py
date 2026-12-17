"""iALS on a toy world with two taste groups."""

import numpy as np
import pandas as pd

from recsys.retrieval.ials import IALS


def fit_toy_model(**params):
    users = pd.DataFrame({"user_id": [f"u{n}" for n in range(7)]})
    videos = pd.DataFrame({"video_id": [f"v{n}" for n in range(7)]})
    # u0-u2 watch v0-v2 and u3-u5 watch v3-v5, but u0 has not seen v2.
    # u6 and v6 have no history.
    pairs = [(u, v) for u in range(3) for v in range(3) if (u, v) != (0, 2)]
    pairs += [(u, v) for u in range(3, 6) for v in range(3, 6)]
    history = pd.DataFrame(
        [(f"u{u}", f"v{v}", 2) for u, v in pairs],
        columns=["user_id", "video_id", "gain"],
    )
    return IALS(factors=2, reg=0.1, **params).fit(history, users, videos, None)


def test_recommends_what_similar_users_watched():
    unseen = ["v2", "v3", "v4", "v5", "v6"]
    scores = fit_toy_model().score("u0", unseen)
    assert unseen[int(np.argmax(scores))] == "v2"


def test_solution_minimises_the_paper_objective():
    # Each solved row must be a stationary point of the confidence-weighted loss.
    rng = np.random.default_rng(0)
    strength = rng.integers(0, 4, (5, 8)).astype(float)
    fixed = rng.normal(size=(8, 3))
    model = IALS(factors=3, reg=0.5, alpha=2.0)
    solved = model._solve(strength, fixed)
    error = (strength > 0) - solved @ fixed.T
    gradient = ((1 + 2.0 * strength) * error) @ fixed - 0.5 * solved
    assert np.allclose(gradient, 0)


def test_no_history_means_no_signal():
    model = fit_toy_model()
    assert np.allclose(model.score("u6", ["v0", "v3"]), 0)
    assert np.allclose(model.score("u0", ["v6"]), 0)
