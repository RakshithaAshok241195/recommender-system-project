"""Item-based neighbourhood collaborative filtering (Aggarwal, Ch. 2)."""

import numpy as np

from recsys.data import engagement_matrix


class ItemKNN:
    """Recommend videos that were watched by the same people as the user's videos.

    Two videos are similar if their columns in the users x videos table point the same
    way (cosine similarity). Each video keeps only its `k` most similar neighbours.
    A user's score for a video sums its similarity to everything they engaged with,
    weighted by how strongly they engaged.

    `shrink` pulls down similarities of videos with little data, which are unreliable.
    """

    def __init__(self, k=20, shrink=0.0):
        self.k = k
        self.shrink = shrink

    def fit(self, history, users, videos, cutoff):
        self.user_index = {u: n for n, u in enumerate(users["user_id"])}
        self.video_index = {v: n for n, v in enumerate(videos["video_id"])}
        self.strength = engagement_matrix(history, users, videos)

        overlap = self.strength.T @ self.strength
        lengths = np.sqrt(np.diag(overlap))
        denominator = np.outer(lengths, lengths) + self.shrink
        similarity = np.divide(
            overlap, denominator, out=np.zeros_like(overlap), where=denominator > 0
        )
        np.fill_diagonal(similarity, 0)  # a video is not its own neighbour

        # Row n keeps the similarities of video n to its k nearest neighbours only.
        if self.k < len(videos):
            drop = np.argsort(-similarity, axis=1, kind="stable")[:, self.k :]
            np.put_along_axis(similarity, drop, 0, axis=1)
        self.similarity = similarity
        return self

    def score(self, user_id, video_ids):
        cols = [self.video_index[v] for v in video_ids]
        return self.similarity[cols] @ self.strength[self.user_index[user_id]]
