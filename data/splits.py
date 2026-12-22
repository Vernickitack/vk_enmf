import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from data.datasets import MovieLens, read_movielens


def encode_ids(user_ids, movie_ids):
    users, user_index, counts = np.unique(
        user_ids, return_inverse=True, return_counts=True
    )
    movies, movie_index = np.unique(movie_ids, return_inverse=True)
    return users, user_index, counts, movies, movie_index


def user_position(data, user_id):
    index = pd.Series(np.arange(len(data.users)), index=data.users)
    return index.loc[user_id] if np.isscalar(user_id) else index.loc[user_id].to_numpy()


def movie_rows(catalog, indices):
    return catalog.iloc[indices].reset_index(drop=True)


def ranked_movies(catalog, indices, values):
    rows = movie_rows(catalog, indices)
    rows.insert(0, "rank", np.arange(1, len(rows) + 1))
    rows["score"] = values
    return rows


def k_core(ratings, min_user, min_item):
    while True:
        previous = len(ratings)
        items = ratings.groupby("movie").user.transform("size")
        ratings = ratings[items >= min_item]
        users = ratings.groupby("user").movie.transform("size")
        ratings = ratings[users >= min_user]
        if len(ratings) == previous:
            return ratings


def split_indices(user_ids, timestamps, counts):
    order = np.lexsort((timestamps, user_ids))
    last = counts.cumsum() - 1
    return order[last - 1], order[last]


def tie_counts(ratings):
    ordered = ratings.sort_values(["user", "time"], kind="stable")
    tail = ordered.groupby("user").tail(3)
    times = tail.time.to_numpy().reshape(-1, 3)
    return (times[:, 0] == times[:, 1]).sum(), (times[:, 1] == times[:, 2]).sum()


def load_dataset(size, core=0):
    ratings, catalog = read_movielens(size)
    if core:
        ratings = k_core(ratings, core, core)
    elif size == "1m":
        ratings = ratings[ratings.groupby("movie").user.transform("size") >= 5]
        ratings = ratings[ratings.groupby("user").movie.transform("size") >= 3]
    return temporal_split(*ratings.values.T, catalog)


def support_groups(data):
    counts = data.user_lengths()
    bins = pd.cut(counts, [0, 50, 200, np.inf], labels=["1–50", "51–200", "201+"])
    table = pd.DataFrame(
        {
            "activity": bins,
            "events": counts,
            "support": data.validation_support(),
        }
    )
    return table.groupby("activity", observed=True).agg(
        users=("events", "size"),
        mean_events=("events", "mean"),
        median_support=("support", "median"),
    )


def temporal_split(user_ids, movie_ids, timestamps, catalog):
    users, user_index, counts, movies, movie_index = encode_ids(user_ids, movie_ids)
    valid, heldout = split_indices(user_ids, timestamps, counts)
    validation = movie_index[valid]
    training = np.ones(len(user_ids), dtype=bool)
    training[heldout] = False
    training[valid] = False
    train = csr_matrix(
        (
            np.ones(training.sum(), dtype=np.int8),
            (user_index[training], movie_index[training]),
        ),
        shape=(len(users), len(movies)),
    )
    return MovieLens(
        train,
        validation,
        movie_index[heldout],
        users,
        catalog.loc[movies].reset_index(),
    )
