from dataclasses import dataclass
from functools import partial
import ssl
import certifi
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from torch.utils.data import DataLoader


@dataclass
class MovieLens:
    train: csr_matrix
    validation: np.ndarray
    test: np.ndarray
    users: np.ndarray
    movies: pd.DataFrame

    @property
    def sparsity(self):
        users, items = self.train.shape
        return 1 - self.train.nnz / (users * items)

    def user_lengths(self):
        return np.diff(self.train.indptr)

    def item_support(self):
        return np.bincount(self.train.indices, minlength=self.train.shape[1])

    def seen_indices(self, user):
        start, end = self.train.indptr[user : user + 2]
        return self.train.indices[start:end]

    def history(self, user):
        return self.movies.iloc[self.seen_indices(user)]

    def validation_support(self):
        return self.item_support()[self.validation]


def read_ratings(filename, folder, encoding):
    with ZipFile(filename) as archive:
        ratings = pd.read_csv(
            archive.open(f"{folder}/ratings.dat"),
            sep=":",
            header=None,
            usecols=[0, 2, 6],
            names=["user", "movie", "time"],
            dtype="int32",
        )
        catalog = pd.read_csv(
            archive.open(f"{folder}/movies.dat"),
            sep="::",
            engine="python",
            encoding=encoding,
            names=["movie_id", "title", "genres"],
        ).set_index("movie_id")
    return ratings, catalog


def download(size):
    filename = f"ml-{size}.zip"
    url = "https://files.grouplens.org/datasets/movielens/" + filename
    context = ssl.create_default_context(cafile=certifi.where())

    with urlopen(url, context=context, timeout=120) as response:
        with open(filename, "wb") as file:
            file.write(response.read())


def read_movielens(size):
    if size == "1m":
        return read_ratings("ml-1m.zip", "ml-1m", "latin1")
    return read_ratings("ml-10m.zip", "ml-10M100K", "utf8")


def interactions(data, axis):
    return data.train if axis == "user" else data.train.T.tocsr()


def collate_interactions(indices, matrix, rank, world_size):
    anchors = np.array_split(np.asarray(indices), world_size)[rank]
    rows, columns = matrix[anchors].nonzero()
    return tuple(torch.as_tensor(x, dtype=torch.long) for x in (anchors, rows, columns))


def batches(matrix, order, batch_size, rank=0, world_size=1):
    return DataLoader(
        order,
        batch_size=batch_size,
        generator=torch.Generator(),
        collate_fn=partial(
            collate_interactions,
            matrix=matrix,
            rank=rank,
            world_size=world_size,
        ),
    )


def profile(data):
    lengths = data.user_lengths()
    support = data.item_support()
    return pd.DataFrame(
        [
            (
                len(lengths),
                len(support),
                data.train.nnz,
                data.sparsity,
                lengths.mean(),
                np.median(lengths),
                np.quantile(lengths, 0.95),
                (support == 0).sum(),
                (data.validation_support() == 0).sum(),
            )
        ],
        columns=[
            "users",
            "items",
            "train",
            "sparsity",
            "mean",
            "median",
            "p95",
            "cold_items",
            "cold_targets",
        ],
    )
