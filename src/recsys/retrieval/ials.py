"""Matrix factorisation for implicit feedback (Hu, Koren & Volinsky, 2008)."""

import numpy as np

from recsys.data import engagement_matrix


class IALS:
    """Learn a short taste vector per user and per video from behaviour alone.

    Each (user, video) cell has two values:
      preference p = 1 if the user engaged with the video, else 0
      confidence c = 1 + alpha * strength (the summed gains of that pair)

    Empty cells count as weak zeros (c = 1): "probably not interested", not "dislikes".
    A user's score for a video is the dot product of their two vectors.
    """

    def __init__(self, factors=16, reg=10.0, alpha=0.5, iterations=15, seed=42):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def fit(self, history, users, videos, cutoff):
        self.user_index = {u: n for n, u in enumerate(users["user_id"])}
        self.video_index = {v: n for n, v in enumerate(videos["video_id"])}
        strength = engagement_matrix(history, users, videos)

        rng = np.random.default_rng(self.seed)
        self.user_vectors = np.zeros((len(users), self.factors))
        self.video_vectors = rng.normal(0, 0.1, (len(videos), self.factors))
        # Fix one side, solve the other exactly, swap, repeat.
        for _ in range(self.iterations):
            self.user_vectors = self._solve(strength, self.video_vectors)
            self.video_vectors = self._solve(strength.T, self.user_vectors)
        return self

    def _solve(self, strength, fixed):
        """Best vector for each row of `strength`, with the other side held fixed.

        Solves (F'F + F'(C - I)F + reg * I) x = F'C p for every row. F'F is shared by
        all rows, so each row only adds the videos (or users) it engaged with.
        """
        shared = fixed.T @ fixed + self.reg * np.eye(self.factors)
        solved = np.zeros((len(strength), self.factors))
        for n, row in enumerate(strength):
            engaged = row > 0
            if not engaged.any():
                continue  # no history: the vector stays zero
            vectors = fixed[engaged]
            extra_confidence = self.alpha * row[engaged]
            a = shared + (vectors.T * extra_confidence) @ vectors
            b = vectors.T @ (1 + extra_confidence)
            solved[n] = np.linalg.solve(a, b)
        return solved

    def score(self, user_id, video_ids):
        cols = [self.video_index[v] for v in video_ids]
        return self.video_vectors[cols] @ self.user_vectors[self.user_index[user_id]]
