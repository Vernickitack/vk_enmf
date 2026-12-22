import argparse
import os

import torch
import torch.distributed as dist

from data.datasets import download, profile
from data.splits import load_dataset
from models.baselines import EASE, ImplicitALS, ItemKNN, Popularity, UserKNN
from models.enmf import CANDIDATE, ORIGINAL, Config
from training.metrics import evaluate_ranking
from training.trainer import Workers, fit, initialize_workers


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["1m", "10m"], default="10m")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--core", type=int, default=0)
    parser.add_argument(
        "--model",
        choices=["user", "item", "popularity", "knn", "userknn", "ease", "als"],
        default="user",
    )
    parser.add_argument("--neighbors", type=int, default=100)
    parser.add_argument("--als-epochs", type=int, default=5)
    parser.add_argument(
        "--variant",
        choices=["original", "candidate", "custom"],
        default="original",
    )
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--c0", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--tensorboard", default="")
    parser.add_argument("--output", default="trained.pt")
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def configuration(args):
    if args.variant == "original":
        return ORIGINAL
    if args.variant == "candidate":
        return CANDIDATE
    return Config(args.dimension, args.dropout, args.c0)


def baseline(args, data):
    if args.model == "popularity":
        return Popularity(data).predict(data, stable=args.size == "1m")
    if args.model == "knn":
        return ItemKNN(data, args.neighbors).predict(data)
    if args.model == "userknn":
        return UserKNN(data, args.neighbors).predict(data)
    if args.model == "ease":
        return EASE(data).predict(data)
    return ImplicitALS(data, epochs=args.als_epochs).predict(data)


def train_model(args, data, workers):
    _, history = fit(
        data,
        configuration(args),
        axis=args.model,
        epochs=args.epochs,
        seed=args.seed,
        batch_size=args.batch_size,
        workers=workers,
        amp=args.amp,
        output=args.output,
        tensorboard=args.tensorboard,
        patience=args.patience,
    )
    if workers.rank == 0:
        best = history.loc[history.ndcg.idxmax()]
        print(f"epoch={best.epoch:.0f} NDCG@100={best.ndcg:.6f} epochs={len(history)}")
        if len(history) > 1:
            print(f"median_train_s={history.train_s.iloc[1:].median():.4f}")


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    distributed = "RANK" in os.environ
    workers = initialize_workers() if distributed else Workers()
    if args.download:
        if workers.rank == 0:
            download(args.size)
        if distributed:
            dist.barrier()
    data = load_dataset(args.size, args.core)
    if args.profile:
        if workers.rank == 0:
            print(profile(data).to_string(index=False))
    elif args.model in ("popularity", "knn", "userknn", "ease", "als"):
        if workers.rank == 0:
            print(evaluate_ranking(data, baseline(args, data)).to_string())
    else:
        train_model(args, data, workers)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
