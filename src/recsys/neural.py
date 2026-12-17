"""Two extra neural recommenders from papers, in small versions for a quick comparison.

NCF: neural collaborative filtering (He et al., 2017)
BERT4Rec: masked sequence model (Sun et al., 2019)

Both learn only from what people watched. They were lightly tuned on November.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _number_videos(videos):
    """Give every video a number from 1. Number 0 means "empty"."""
    return {video: n + 1 for n, video in enumerate(videos["video_id"])}


class _NCFNetwork(nn.Module):
    """Two views of a (user, video) pair, joined into one score.

    1. Multiply their taste vectors, as in matrix factorisation.
    2. Feed a second pair of vectors through a small neural network.
    """

    def __init__(self, n_users, n_videos, size, dropout):
        super().__init__()
        self.user_mf = nn.Embedding(n_users, size)
        self.video_mf = nn.Embedding(n_videos + 1, size)
        self.user_mlp = nn.Embedding(n_users, size)
        self.video_mlp = nn.Embedding(n_videos + 1, size)
        for table in (self.user_mf, self.video_mf, self.user_mlp, self.video_mlp):
            nn.init.normal_(table.weight, std=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(2 * size, size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(size, size // 2),
            nn.ReLU(),
        )
        self.output = nn.Linear(size + size // 2, 1)

    def forward(self, user, video):
        product = self.user_mf(user) * self.video_mf(video)
        pair = torch.cat([self.user_mlp(user), self.video_mlp(video)], dim=-1)
        return self.output(torch.cat([product, self.mlp(pair)], dim=-1)).squeeze(-1)


class NCF:
    """Learn to tell watched videos from randomly picked unwatched ones."""

    def __init__(self, size=16, epochs=10, dropout=0.2, negatives=4, seed=42):
        self.size = size
        self.epochs = epochs
        self.dropout = dropout
        self.negatives = negatives  # random unwatched videos per watched one
        self.seed = seed

    def fit(self, history, users, videos, cutoff):
        torch.manual_seed(self.seed)
        self.user_index = {user: n for n, user in enumerate(users["user_id"])}
        self.number = _number_videos(videos)

        engaged = history[history["gain"] >= 1]
        watched = torch.zeros(len(users), len(videos) + 1, dtype=torch.bool)
        watched[
            torch.tensor(engaged["user_id"].map(self.user_index).to_numpy()),
            torch.tensor(engaged["video_id"].map(self.number).to_numpy()),
        ] = True
        user, video = watched.nonzero(as_tuple=True)

        self.model = _NCFNetwork(len(users), len(videos), self.size, self.dropout)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=0.002, weight_decay=1e-5
        )
        for _ in range(self.epochs):
            # Fresh negatives every epoch, skipping videos the user did watch.
            other_user = user.repeat(self.negatives)
            other_video = torch.randint(1, len(videos) + 1, other_user.shape)
            unwatched = ~watched[other_user, other_video]
            all_users = torch.cat([user, other_user[unwatched]])
            all_videos = torch.cat([video, other_video[unwatched]])
            labels = torch.zeros(len(all_users))
            labels[: len(user)] = 1
            for batch in torch.randperm(len(all_users)).split(1024):
                guesses = self.model(all_users[batch], all_videos[batch])
                loss = F.binary_cross_entropy_with_logits(guesses, labels[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def score(self, user_id, video_ids):
        video = torch.tensor([self.number[v] for v in video_ids])
        user = torch.full_like(video, self.user_index[user_id])
        return self.model(user, video).numpy()


class _BERTNetwork(nn.Module):
    """A transformer that looks at the whole sequence, both before and after a gap."""

    def __init__(self, n_videos, size, max_len, dropout):
        super().__init__()
        self.n_videos = n_videos
        self.video = nn.Embedding(n_videos + 2, size, padding_idx=0)  # +1 for the mask
        self.position = nn.Embedding(max_len, size)
        layer = nn.TransformerEncoderLayer(
            size, 2, size * 2, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.attention = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(size)
        self.bias = nn.Parameter(torch.zeros(n_videos + 1))
        nn.init.normal_(self.video.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, sequence):
        x = self.video(sequence) + self.position(torch.arange(sequence.shape[1]))
        x = self.norm(self.attention(x, src_key_padding_mask=sequence == 0))
        return x @ self.video.weight[: self.n_videos + 1].T + self.bias


class BERT4Rec:
    """Hide some videos in each history and learn to fill the gaps.

    To recommend, a gap is added at the end: "which video belongs here?"
    """

    def __init__(
        self, size=32, epochs=100, hide=0.2, max_len=50, dropout=0.2, seed=42
    ):
        self.size = size
        self.epochs = epochs
        self.hide = hide
        self.max_len = max_len
        self.dropout = dropout
        self.seed = seed

    def fit(self, history, users, videos, cutoff):
        torch.manual_seed(self.seed)
        self.number = _number_videos(videos)
        self.gap = len(videos) + 1
        watched = history[history["gain"] >= 1].sort_values("interaction_timestamp")
        self.sequences = {
            user: [self.number[v] for v in group]
            for user, group in watched.groupby("user_id")["video_id"]
        }
        rows = torch.tensor(
            [
                self._pad(sequence[max(0, end - self.max_len) : end])
                for sequence in self.sequences.values()
                for end in range(len(sequence), 0, -self.max_len)
            ]
        )

        self.model = _BERTNetwork(len(videos), self.size, self.max_len, self.dropout)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        for epoch in range(1, self.epochs + 1):
            for batch in torch.randperm(len(rows)).split(64):
                sequence = rows[batch]
                hidden = torch.rand(sequence.shape) < self.hide
                if epoch % 5 == 0:  # sometimes hide only the last video, as when recommending
                    hidden = torch.zeros_like(hidden)
                    hidden[:, -1] = True
                hidden &= sequence > 0
                if not hidden.any():
                    continue
                guesses = self.model(sequence.masked_fill(hidden, self.gap))
                loss = F.cross_entropy(guesses[hidden], sequence[hidden])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def _pad(self, sequence):
        return [0] * (self.max_len - len(sequence)) + sequence

    @torch.no_grad()
    def score(self, user_id, video_ids):
        recent = self.sequences.get(user_id, [])[-(self.max_len - 1) :]
        if not recent:
            return np.zeros(len(video_ids))
        sequence = torch.tensor([self._pad(recent + [self.gap])])
        scores = self.model(sequence)[0, -1].numpy()
        return scores[[self.number[v] for v in video_ids]]
