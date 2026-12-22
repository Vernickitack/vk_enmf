import os
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from data.datasets import batches, interactions
from models.enmf import DEVICE, build_model
from training.metrics import validation_ndcg


@dataclass(frozen=True)
class Workers:
    device: torch.device = DEVICE
    rank: int = 0
    world_size: int = 1

    def wrap(self, model, seed):
        if self.world_size == 1:
            return model
        worker = DistributedDataParallel(
            model,
            device_ids=[self.device.index] if self.device.type == "cuda" else None,
        )
        torch.manual_seed(seed + 1000 + self.rank)
        return worker

    def synchronize_epoch(self, elapsed, score):
        if self.world_size > 1:
            dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX)
            dist.broadcast(score, src=0)


def initialize_workers():
    device = DEVICE
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return Workers(device, int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))


@dataclass
class EarlyStopping:
    patience: int = 30
    min_delta: float = 1e-5
    best_score: float = -1
    best_epoch: int = 0
    reference: float = -1
    stale: int = 0

    def update(self, epoch, score):
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_epoch = score, epoch
        if score > self.reference + self.min_delta:
            self.reference, self.stale = score, 0
        else:
            self.stale += 1
        return improved

    @property
    def stopped(self):
        return self.stale >= self.patience


@dataclass
class Epoch:
    epoch: int
    train_s: float
    validation_s: float
    ndcg: float


def initialize(data, config, axis, seed, device):
    torch.manual_seed(seed)
    model = build_model(data.train.shape, config, axis, device)
    optimizer = torch.optim.Adagrad(
        model.parameters(), lr=0.05, initial_accumulator_value=1e-8
    )
    return model, optimizer


def train_epoch(worker, optimizer, matrix, order, workers, batch_size, amp, scaler):
    worker.train()
    device = workers.device
    for batch in batches(matrix, order, batch_size, workers.rank, workers.world_size):
        anchors, rows, columns = (part.to(device) for part in batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            loss = worker(anchors, rows, columns) * workers.world_size
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def fit(
    data,
    config,
    axis="user",
    epochs=1,
    seed=20261221,
    batch_size=512,
    workers=Workers(),
    amp=False,
    output="",
    tensorboard="",
    patience=30,
):
    device = workers.device
    model, optimizer = initialize(data, config, axis, seed, device)
    worker = workers.wrap(model, seed)
    matrix = interactions(data, axis)
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    if workers.rank == 0 and tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(tensorboard)
    shuffle = np.random.default_rng(seed)
    stopping = EarlyStopping(patience=patience)
    records = []
    score = torch.zeros(1, device=device)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        order = shuffle.permutation(matrix.shape[0])
        train_epoch(worker, optimizer, matrix, order, workers, batch_size, amp, scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
        trained = perf_counter()
        elapsed = torch.tensor(trained - start, device=device)
        if workers.rank == 0:
            score.fill_(validation_ndcg(model, data))
        workers.synchronize_epoch(elapsed, score)
        ndcg = score.item()
        improved = stopping.update(epoch, ndcg)
        if improved:
            best_weights = deepcopy(model.state_dict())
        if workers.rank == 0:
            records.append(Epoch(epoch, elapsed.item(), perf_counter() - trained, ndcg))
            if tensorboard:
                writer.add_scalar("validation/NDCG@100", ndcg, epoch)
                writer.add_scalar("time/train_s", elapsed.item(), epoch)
            if output and improved:
                torch.save(model.state_dict(), output)
        if stopping.stopped:
            break
    if workers.rank == 0 and tensorboard:
        writer.close()
    model.load_state_dict(best_weights)
    return model, pd.DataFrame(records)
