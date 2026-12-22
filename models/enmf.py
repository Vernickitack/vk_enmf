from dataclasses import dataclass

import torch
from torch import nn


def weighted_square_loss(people, movies, weights, positive_rows, positive_items, c0):
    with torch.autocast(people.device.type, enabled=False):
        people, movies, weights = people.float(), movies.float(), weights.float()
        user_gram = people.T @ people
        item_gram = movies.T @ movies
        all_pairs = c0 * (torch.outer(weights, weights) * user_gram * item_gram).sum()
    observed = (people[positive_rows] * movies[positive_items] * weights).sum(dim=1)
    correction = ((1 - c0) * observed.square() - 2 * observed).sum()
    return all_pairs + correction


@dataclass(frozen=True)
class Config:
    dimension: int
    dropout: float
    c0: float


ORIGINAL = Config(64, 0.3, 0.5)
CANDIDATE = Config(128, 0.0, 0.25)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ENMFUserBased(nn.Module):
    axis = "user"

    def __init__(self, users, movies, config):
        super().__init__()
        self.user_embedding = nn.Embedding(users, config.dimension)
        self.item_embedding = nn.Embedding(movies, config.dimension)
        self.prediction_vector = nn.Parameter(torch.full((config.dimension,), 0.01))
        self.dropout = nn.Dropout(config.dropout)
        self.c0 = config.c0
        nn.init.trunc_normal_(self.user_embedding.weight, std=0.01)
        nn.init.trunc_normal_(self.item_embedding.weight, std=0.01)

    def scores(self, users):
        return (
            self.user_embedding(users) * self.prediction_vector
        ) @ self.item_embedding.weight.T

    def forward(self, users, positive_rows, positive_items):
        people = self.dropout(self.user_embedding(users))
        movies = self.item_embedding.weight
        weights = self.prediction_vector
        return weighted_square_loss(
            people, movies, weights, positive_rows, positive_items, self.c0
        )


def load_model(shape, filename, device=DEVICE):
    weights = torch.load(filename, map_location="cpu", weights_only=True)
    config = Config(weights["prediction_vector"].numel(), 0.0, 0.5)
    model = ENMFUserBased(*shape, config)
    model.load_state_dict(weights)
    return model.to(device).eval()


class ENMFItemBased(ENMFUserBased):
    axis = "item"

    def forward(self, items, positive_rows, positive_users):
        movies = self.dropout(self.item_embedding(items))
        people = self.user_embedding.weight
        return weighted_square_loss(
            movies,
            people,
            self.prediction_vector,
            positive_rows,
            positive_users,
            self.c0,
        )


def build_model(shape, config, axis, device):
    cls = ENMFUserBased if axis == "user" else ENMFItemBased
    return cls(*shape, config).to(device)


def dense_loss(anchors, targets, weights, rows, columns, c0):
    scores = (anchors * weights) @ targets.T
    labels = torch.zeros_like(scores)
    labels[rows, columns] = 1
    confidence = c0 + (1 - c0) * labels
    return (confidence * (scores - labels).square()).sum()
