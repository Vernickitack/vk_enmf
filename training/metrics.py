from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class Metrics:
    k: int
    hr: float
    ndcg: float
    mean_ap: float

    def __str__(self):
        return (
            f"K={self.k} HR={self.hr:.6f} NDCG={self.ndcg:.6f} MAP={self.mean_ap:.6f}"
        )


def target_ranks(recommendations, targets):
    matches = recommendations == targets[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, np.inf)


def rank_contributions(ranks, k):
    hits = ranks <= k
    return hits, hits / np.log2(1 + ranks), hits / ranks


def contributions(recommendations, targets, k):
    return rank_contributions(target_ranks(recommendations[:, :k], targets), k)


def ranking_curve(recommendations, targets, cutoffs):
    ranks = target_ranks(recommendations[:, : max(cutoffs)], targets)
    results = []
    for k in cutoffs:
        hits, ndcg, ap = rank_contributions(ranks, k)
        results.append(Metrics(k, hits.mean(), ndcg.mean(), ap.mean()))
    return results


def metrics(recommendations, targets, k):
    return ranking_curve(recommendations, targets, (k,))[0]


def top_unseen(scores, history, k):
    rows, items = history.nonzero()
    scores[
        torch.as_tensor(rows, device=scores.device),
        torch.as_tensor(items, device=scores.device),
    ] = -torch.inf
    return scores.topk(k, dim=1)


@torch.no_grad()
def rank(data, score_batch, k=200):
    recommendations = []
    for start in range(0, len(data.users), 256):
        users = np.arange(start, min(start + 256, len(data.users)))
        history = data.train[users]
        scores = score_batch(users, history)
        recommendations.append(top_unseen(scores, history, k).indices.cpu().numpy())
    return np.concatenate(recommendations)


def rank_model(data, model, k=200):
    model.eval()
    device = model.prediction_vector.device
    return rank(
        data,
        lambda users, history: model.scores(torch.as_tensor(users, device=device)),
        k,
    )


def validation_ndcg(model, data):
    return metrics(rank_model(data, model, 100), data.validation, 100).ndcg


def evaluate_ranking(data, recommendations, cutoffs=(50, 100, 200)):
    return (
        pd.DataFrame(ranking_curve(recommendations, data.validation, cutoffs))
        .set_index("k")
        .rename(columns={"hr": "Recall", "mean_ap": "MAP", "ndcg": "NDCG"})
    )


def cohort_quality(data, recommendations, k=100):
    hits, ndcg, ap = contributions(recommendations, data.validation, k)
    groups = pd.cut(
        data.user_lengths(),
        [0, 50, 200, np.inf],
        labels=["1–50", "51–200", "201+"],
    )
    frame = pd.DataFrame({"group": groups, "recall": hits, "ndcg": ndcg, "map": ap})
    return frame.groupby("group", observed=True).agg(
        users=("recall", "size"),
        recall=("recall", "mean"),
        ndcg=("ndcg", "mean"),
        mean_ap=("map", "mean"),
    )


def catalog_coverage(data, recommendations, k):
    unique = np.unique(recommendations[:, :k])
    return len(unique) / data.train.shape[1]


def paired_delta(data, left, right, k):
    first = contributions(left, data.validation, k)[1]
    second = contributions(right, data.validation, k)[1]
    delta = second - first
    return delta.mean(), delta.std(ddof=1) / np.sqrt(len(delta))


def item_cohort_quality(data, recommendations, k=100):
    hits, ndcg, ap = contributions(recommendations, data.validation, k)
    groups = pd.cut(
        data.validation_support(),
        [-1, 0, 20, 100, np.inf],
        labels=["0", "1–20", "21–100", "101+"],
    )
    frame = pd.DataFrame({"support": groups, "recall": hits, "ndcg": ndcg, "map": ap})
    return frame.groupby("support", observed=True).agg(
        users=("recall", "size"),
        recall=("recall", "mean"),
        ndcg=("ndcg", "mean"),
        mean_ap=("map", "mean"),
    )


def beyond_accuracy(data, recommendations, k=20):
    items = recommendations[:, :k]
    support = data.item_support()
    probability = (support + 1) / (support.sum() + len(support))
    genre = data.movies.genres.str.get_dummies(sep="|").to_numpy(dtype=np.float32)
    genre /= np.linalg.norm(genre, axis=1, keepdims=True).clip(min=1)
    diversity = []
    for start in range(0, len(items), 512):
        vectors = genre[items[start : start + 512]]
        cosine_sum = (vectors.sum(axis=1) ** 2).sum(axis=1) - (vectors**2).sum(
            axis=(1, 2)
        )
        diversity.extend(1 - cosine_sum / (k * (k - 1)))
    return pd.Series(
        [
            catalog_coverage(data, items, k),
            -np.log2(probability[items]).mean(),
            support[items].mean(),
            np.mean(diversity),
        ],
        index=["coverage", "novelty_bits", "mean_item_support", "genre_diversity"],
    )


@torch.no_grad()
def block_topk(model, users, history, k, block_size=1024):
    vectors = model.user_embedding(users) * model.prediction_vector
    values = torch.empty((len(users), 0), device=users.device)
    indices = torch.empty((len(users), 0), device=users.device, dtype=torch.long)
    for start in range(0, model.item_embedding.num_embeddings, block_size):
        stop = min(start + block_size, model.item_embedding.num_embeddings)
        scores = vectors @ model.item_embedding.weight[start:stop].T
        block_values, block_indices = top_unseen(
            scores, history[:, start:stop], min(k, stop - start)
        )
        merged_values = torch.cat((values, block_values), dim=1)
        merged_indices = torch.cat((indices, block_indices + start), dim=1)
        values, positions = merged_values.topk(min(k, merged_values.shape[1]), dim=1)
        indices = merged_indices.gather(1, positions)
    return values, indices
