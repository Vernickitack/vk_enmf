import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from data.splits import ranked_movies, user_position
from training.metrics import rank, top_unseen


class Popularity:
    def __init__(self, data):
        self.counts = data.item_support()
        self.order = np.argsort(-self.counts, kind="stable")
        self.scores = torch.tensor(self.counts, dtype=torch.float32)

    def score_batch(self, users, history):
        return self.scores.repeat(len(users), 1)

    def stable_top(self, seen, k):
        return self.order[~np.isin(self.order, seen)][:k]

    def predict(self, data, stable=False, k=200):
        if stable:
            return np.stack(
                [
                    self.stable_top(data.seen_indices(user), k)
                    for user in range(len(data.users))
                ]
            )
        return rank(data, self.score_batch, k)

    def recommend(self, data, user_id, k):
        seen = data.seen_indices(user_position(data, user_id))
        items = self.stable_top(seen, k)
        return ranked_movies(data.movies, items, self.counts[items])


def normalize_items(train):
    interactions = train.astype(np.float32)
    support = np.asarray(interactions.sum(axis=0)).ravel()
    return interactions.multiply(1 / np.sqrt(support.clip(min=1))).tocsr()


def nearest_block(items, normalized, start, stop, neighbors):
    similarity = torch.from_numpy((items[start:stop] @ normalized).toarray())
    similarity[:, start:stop].fill_diagonal_(-torch.inf)
    values, columns = similarity.topk(neighbors)
    return values.numpy(), columns.numpy()


def neighbor_graph(train, neighbors, block_size):
    normalized = normalize_items(train)
    items = normalized.T.tocsr()
    count = items.shape[0]
    indices = np.empty((count, neighbors), np.int32)
    weights = np.empty((count, neighbors), np.float32)
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        weights[start:stop], indices[start:stop] = nearest_block(
            items, normalized, start, stop, neighbors
        )
    offsets = np.arange(0, count * neighbors + 1, neighbors)
    return csr_matrix((weights.ravel(), indices.ravel(), offsets), shape=(count, count))


class ItemKNN:
    def __init__(self, data, neighbors=100, block_size=128):
        self.graph = neighbor_graph(data.train, neighbors, block_size)

    def score_batch(self, users, history):
        return torch.from_numpy((history @ self.graph).toarray())

    def predict(self, data, k=200):
        return rank(data, self.score_batch, k)

    def recommend(self, data, user_id, k):
        users = [user_position(data, user_id)]
        history = data.train[users]
        scores = self.score_batch(users, history)
        values, items = top_unseen(scores, history, k)
        return ranked_movies(data.movies, items[0].numpy(), values[0].numpy())

    def neighbors(self, data, movie_id, k):
        movie = pd.Index(data.movies.movie_id).get_loc(movie_id)
        row = self.graph.getrow(movie)
        order = np.argsort(-row.data)[:k]
        return ranked_movies(data.movies, row.indices[order], row.data[order])

    def explain(self, data, user_id, movie_id, k):
        user = user_position(data, user_id)
        seen = data.seen_indices(user)
        movie = pd.Index(data.movies.movie_id).get_loc(movie_id)
        scores = self.graph[seen, movie].toarray().ravel()
        order = np.argsort(-scores)[:k]
        return ranked_movies(data.movies, seen[order], scores[order])

    def storage_bytes(self):
        return sum(
            part.nbytes
            for part in (
                self.graph.data,
                self.graph.indices,
                self.graph.indptr,
            )
        )


class UserKNN:
    def __init__(self, data, neighbors=100, block_size=128):
        self.graph = neighbor_graph(data.train.T.tocsr(), neighbors, block_size)
        self.train = data.train

    def score_batch(self, users, history):
        return torch.from_numpy((self.graph[users] @ self.train).toarray())

    def predict(self, data, k=200):
        return rank(data, self.score_batch, k)


class EASE:
    def __init__(self, data, regularization=500):
        train = data.train.astype(np.float32)
        gram = torch.from_numpy((train.T @ train).toarray())
        gram.diagonal().add_(regularization)
        precision = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        self.weights = -precision / precision.diagonal()
        self.weights.fill_diagonal_(0)

    def score_batch(self, users, history):
        return torch.from_numpy(history.astype(np.float32).toarray()) @ self.weights

    def predict(self, data, k=200):
        return rank(data, self.score_batch, k)


def als_update(matrix, factors, alpha, regularization):
    gram = factors.T @ factors + regularization * torch.eye(factors.shape[1])
    updated = torch.empty((matrix.shape[0], factors.shape[1]))
    for start in range(0, matrix.shape[0], 128):
        stop = min(start + 128, matrix.shape[0])
        batch = matrix[start:stop]
        rows, columns = batch.nonzero()
        selected = factors[columns]
        systems = gram.expand(stop - start, -1, -1).clone()
        systems.index_add_(
            0,
            torch.from_numpy(rows).long(),
            alpha * selected.unsqueeze(2) * selected.unsqueeze(1),
        )
        rhs = torch.zeros((stop - start, factors.shape[1]))
        rhs.index_add_(0, torch.from_numpy(rows).long(), (1 + alpha) * selected)
        updated[start:stop] = torch.linalg.solve(systems, rhs.unsqueeze(-1)).squeeze(-1)
    return updated


class ImplicitALS:
    def __init__(
        self, data, dimension=32, epochs=5, alpha=20, regularization=0.1, seed=20261221
    ):
        generator = torch.Generator().manual_seed(seed)
        self.items = (
            torch.randn(data.train.shape[1], dimension, generator=generator) * 0.01
        )
        transposed = data.train.T.tocsr()
        for epoch in range(epochs):
            self.users = als_update(data.train, self.items, alpha, regularization)
            self.items = als_update(transposed, self.users, alpha, regularization)
        self.users = als_update(data.train, self.items, alpha, regularization)

    def score_batch(self, users, history):
        return self.users[users] @ self.items.T

    def predict(self, data, k=200):
        return rank(data, self.score_batch, k)
