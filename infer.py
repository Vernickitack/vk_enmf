import argparse

import pandas as pd
import torch

from data.datasets import download
from data.splits import load_dataset, ranked_movies, user_position
from models.baselines import EASE, ImplicitALS, ItemKNN, Popularity, UserKNN
from models.enmf import load_model
from training.metrics import (
    block_topk,
    catalog_coverage,
    cohort_quality,
    evaluate_ranking,
    rank_model,
    top_unseen,
)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("users", nargs="*", type=int)
    parser.add_argument("--size", choices=["1m", "10m"], default="10m")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--core", type=int, default=0)
    parser.add_argument("--weights", default="weights/candidate.pt")
    parser.add_argument(
        "--model",
        choices=["enmf", "popularity", "knn", "userknn", "ease", "als"],
        default="enmf",
    )
    parser.add_argument("--neighbors", type=int, default=100)
    parser.add_argument("--als-epochs", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--csv", default="")
    parser.add_argument(
        "--mode",
        choices=[
            "recommend",
            "validation",
            "activity",
            "history",
            "similar",
            "explain",
        ],
        default="recommend",
    )
    parser.add_argument("--movie", type=int)
    return parser.parse_args()


@torch.no_grad()
def recommend_users(data, model, user_ids, k, batch_size, block_size=0):
    model.eval()
    device = model.prediction_vector.device
    rows = []
    for start in range(0, len(user_ids), batch_size):
        external = user_ids[start : start + batch_size]
        users = user_position(data, external)
        users_tensor = torch.as_tensor(users, device=device)
        if block_size:
            values, indices = block_topk(
                model, users_tensor, data.train[users], k, block_size
            )
        else:
            values, indices = top_unseen(
                model.scores(users_tensor), data.train[users], k
            )
        for user_id, items, ratings in zip(
            external, indices.cpu().numpy(), values.cpu().numpy()
        ):
            movies = ranked_movies(data.movies, items, ratings)
            movies.insert(0, "user_id", user_id)
            rows.append(movies)
    return pd.concat(rows, ignore_index=True)


def evaluate(data, ranked, args):
    if args.mode == "activity":
        return cohort_quality(data, ranked, args.k).reset_index()
    results = evaluate_ranking(data, ranked)
    results["coverage"] = [catalog_coverage(data, ranked, k) for k in results.index]
    return results.reset_index()


def predict(data, args):
    if args.mode == "history":
        return data.history(user_position(data, args.users[0]))
    if args.mode in ("similar", "explain"):
        knn = ItemKNN(data, args.neighbors)
        if args.mode == "similar":
            return knn.neighbors(data, args.movie, args.k)
        return knn.explain(data, args.users[0], args.movie, args.k)
    if args.model == "enmf":
        model = load_model(data.train.shape, args.weights)
        if args.mode == "recommend":
            return recommend_users(
                data, model, args.users, args.k, args.batch_size, args.block_size
            )
        return evaluate(data, rank_model(data, model, max(200, args.k)), args)
    if args.model == "popularity":
        model = Popularity(data)
    elif args.model == "knn":
        model = ItemKNN(data, args.neighbors)
    elif args.model == "userknn":
        model = UserKNN(data, args.neighbors)
    elif args.model == "ease":
        model = EASE(data)
    else:
        model = ImplicitALS(data, epochs=args.als_epochs)
    if args.mode == "recommend":
        rows = []
        for user_id in args.users:
            users = [user_position(data, user_id)]
            history = data.train[users]
            values, items = top_unseen(
                model.score_batch(users, history), history, args.k
            )
            rows.append(
                ranked_movies(data.movies, items[0].numpy(), values[0].numpy()).assign(
                    user_id=user_id
                )
            )
        return pd.concat(rows, ignore_index=True)
    ranked = (
        model.predict(data, stable=args.size == "1m", k=max(200, args.k))
        if args.model == "popularity"
        else model.predict(data, k=max(200, args.k))
    )
    return evaluate(data, ranked, args)


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    if args.download:
        download(args.size)
    data = load_dataset(args.size, args.core)
    result = predict(data, args)
    if args.csv:
        result.to_csv(args.csv, index=False)
        print(f"rows={len(result)}")
    elif args.mode == "recommend":
        print(
            " · ".join(
                f"{row.user_id}/{row.rank} {row.title}" for row in result.itertuples()
            )
        )
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
