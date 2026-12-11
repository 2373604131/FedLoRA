"""Client-isolated SGD and checkpointed server aggregation."""
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .baselines import (adam_initial, aggregate_fair, client_log_prior, fedadam,
                        freeze_a, local_la_loss, weighted_factors)
from .fedgrab import ClientControllers
from .io import save_checkpoint, write_rows
from .model import frozen_block
from .protection import purified_backward, temperature_kl
from .randomness import learning_rate, seed_all


@torch.no_grad()
def teacher(model, stem):
    x = stem
    for block in model.visual.transformer.resblocks:
        x = frozen_block(x, block)
    x = model.visual.ln_post(x[:, 0]) @ model.visual.proj
    return F.normalize(x.float(), dim=-1) @ model.text_features.T * model.scale


def train(experiment):
    args, model = experiment.args, experiment.model
    folder = experiment.folder(args.method)
    signature = experiment.signature(args.method)
    latest = folder / "latest.pt"
    model.train_factors("joint")
    if args.method == "FFA-LoRA":
        freeze_a(model)
    controllers = ClientControllers(experiment.split, args.seed, model) if args.method == "Fed-GraB" else None
    state = experiment.initial
    server = adam_initial(state) if args.method == "FedAdam" else {}
    history = []
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f"{latest} exists. Use --resume to continue this run.")
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Checkpoint protocol or source changed; use a new output directory.")
        state, server, history = saved["state"], saved["server"], saved["history"]
        if saved["round"] != len(history):
            raise ValueError("Checkpoint history is incomplete.")
        if controllers:
            controllers.load_state_dict(saved["controllers"])
    params = model.client_parameters(0)
    logpriors = {}
    for round_id in range(len(history) + 1, args.stop_round + 1):
        selected = [k for k in experiment.split["participants"][round_id - 1]
                    if experiment.split["clients"][k]]
        sizes = np.asarray([len(experiment.split["clients"][k]) for k in selected], dtype=float)
        if not len(sizes):
            raise ValueError("No nonempty client was selected.")
        weights = (sizes / sizes.sum()).tolist()
        clients = []
        images_seen, steps, loss_sum, conflicts = 0, 0, 0., 0
        experiment.synchronize()
        start = time.perf_counter()
        for client in selected:
            seed = args.seed + 1000 * round_id + client
            seed_all(seed)
            model.broadcast(state)
            model.train()
            ids = experiment.split["clients"][client]
            if args.method == "Fed-LIFT" and client not in logpriors:
                logpriors[client] = client_log_prior(
                    [experiment.data.targets[i] for i in ids], len(experiment.classes), experiment.device)
            loader = DataLoader(Subset(experiment.data, ids), batch_size=32, shuffle=True,
                                num_workers=args.workers, pin_memory=experiment.device.type == "cuda",
                                drop_last=False, generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.SGD(params, lr=learning_rate(round_id), momentum=.9, weight_decay=5e-4)
            for images, labels in loader:
                images, labels = images.to(experiment.device), labels.to(experiment.device)
                stem = model.prefix(images)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(stem)
                if controllers:
                    task = controllers.loss(client, logits, labels)
                elif args.method == "Fed-LIFT":
                    task = local_la_loss(logits, labels, logpriors[client])
                else:
                    task = F.cross_entropy(logits, labels)
                if not torch.isfinite(task):
                    raise FloatingPointError(f"Nonfinite loss at round {round_id}, client {client}.")
                if args.method == "FedPuReL_GM":
                    conflicts += purified_backward(task, temperature_kl(logits, teacher(model, stem)).mean(), params)
                else:
                    task.backward()
                optimizer.step()
                images_seen += len(labels)
                steps += 1
                loss_sum += float(task.detach()) * len(labels)
            clients.append(model.snapshot(cpu=True))
        experiment.synchronize()
        local_seconds = time.perf_counter() - start
        start = time.perf_counter()
        if args.method == "FedAdam":
            state, server = fedadam(state, clients, weights, server)
        elif args.method == "LoRA-FAIR":
            state, _ = aggregate_fair(clients, weights, seed=args.seed + 2000000 + round_id, device=str(experiment.device))
        else:
            state = weighted_factors(clients, weights, experiment.initial if args.method == "FFA-LoRA" else None)
        experiment.synchronize()
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Server aggregation produced nonfinite factors.")
        server_seconds = time.perf_counter() - start
        row = dict(round=round_id, lr=learning_rate(round_id), clients=len(selected), images=images_seen,
                   steps=steps, loss=loss_sum / images_seen, conflicts=conflicts,
                   local_seconds=local_seconds, server_seconds=server_seconds)
        history.append(row)
        saved = dict(round=round_id, state=state, server=server, history=history, signature=signature)
        if controllers:
            saved["controllers"] = controllers.state_dict()
        if round_id in (1, 25, 50, 100):
            save_checkpoint(folder / f"round_{round_id:03d}.pt", saved)
        save_checkpoint(latest, saved)
        write_rows(folder / "training.csv", history)
        print(f"{args.method}: round {round_id}/100, loss={row['loss']:.6f}", flush=True)
    return latest
