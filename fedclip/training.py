"""Client-isolated SGD and checkpointed server aggregation."""
import time
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .baselines import (adam_initial, aggregate_fair, client_log_prior, fedadam,
                        freeze_a, local_la_loss, weighted_factors)
from .fedgrab import ClientControllers
from . import fedyoyo
from .io import save_checkpoint, write_rows
from .model import frozen_block
from .protection import purified_backward, temperature_kl
from .randomness import learning_rate, seed_all
from .training_controls import ExactBudgetBatches, disable_deep_v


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
    if getattr(args, "disable_deep_v", False):
        disable_deep_v(model)
    central = getattr(args, "mode", "federated") == "central"
    controllers = ClientControllers(experiment.split, args.seed, model) if args.method == "Fed-GraB" else None
    if controllers:
        prior_bytes = len(experiment.split["clients"]) * len(experiment.classes) * 8
        write_rows(folder / "prior_communication.csv", [dict(direction=direction, numeric_bytes=prior_bytes,
                   accounting="one FP64 class-histogram upload and prior broadcast per client; simulated")
                   for direction in ("upload", "download")])
    state = experiment.initial
    server = adam_initial(state) if args.method == "FedAdam" else {}
    yoyo = args.method == "FedYoYo"
    if yoyo:
        server["effective"] = torch.zeros(len(experiment.classes))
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
        before = state
        clients = []
        images_seen, steps, loss_sum, conflicts = 0, 0, 0., 0
        experiment.synchronize()
        start = time.perf_counter()
        if yoyo:
            server["effective"], prior = fedyoyo.round_prior(experiment, state, selected, round_id, server["effective"])
        for client in ([None] if central else selected):
            seed = args.seed + 1000 * round_id + (0 if client is None else client)
            seed_all(seed)
            model.broadcast(state)
            model.train()
            ids = ([i for k in selected for i in experiment.split["clients"][k]] if central
                   else experiment.split["clients"][client])
            if args.method == "Fed-LIFT" and client not in logpriors:
                logpriors[client] = client_log_prior(
                    [experiment.data.targets[i] for i in ids], len(experiment.classes), experiment.device)
            if central:
                batch_sizes = [min(32, n - offset) for n in map(int, sizes) for offset in range(0, n, 32)]
                loader = DataLoader(experiment.data, batch_sampler=ExactBudgetBatches(ids, batch_sizes, seed),
                                    num_workers=args.workers, pin_memory=experiment.device.type == "cuda",
                                    generator=torch.Generator().manual_seed(seed))
            else:
                if yoyo:
                    data = fedyoyo.TwoViews(experiment.data, ids, seed, args.dataset, args.fedyoyo_dir)
                    local_prior = prior.clone()
                    frequency = torch.tensor(experiment.split["client_class_counts"][client],
                                             dtype=torch.float32, device=experiment.device)
                    frequency /= frequency.sum()
                else:
                    data = Subset(experiment.data, ids)
                loader = DataLoader(data, batch_size=32, shuffle=True,
                                    num_workers=args.workers, pin_memory=experiment.device.type == "cuda",
                                    drop_last=False, generator=torch.Generator().manual_seed(seed))
            optimizer = torch.optim.SGD(params, lr=learning_rate(round_id), momentum=.9, weight_decay=5e-4)
            for batch in loader:
                if yoyo:
                    weak, strong, labels = batch
                    images = torch.cat([weak, strong])
                else:
                    images, labels = batch
                images, labels = images.to(experiment.device), labels.to(experiment.device)
                stem = model.prefix(images)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(stem)
                if yoyo:
                    task, local_prior = fedyoyo.local_objective(logits, labels, local_prior, frequency, round_id)
                elif controllers:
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
        if central:
            state = clients[0]
        elif args.method == "FedAdam":
            state, server = fedadam(state, clients, weights, server)
        elif args.method == "LoRA-FAIR":
            state, _ = aggregate_fair(clients, weights, seed=args.seed + 2000000 + round_id, device=str(experiment.device))
        else:
            state = weighted_factors(clients, weights, experiment.initial if args.method == "FFA-LoRA" else None)
        experiment.synchronize()
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Server aggregation produced nonfinite factors.")
        if getattr(args, "disable_deep_v", False) and any(torch.count_nonzero(state[f"{layer}.v.B"]) for layer in range(8, 12)):
            raise ValueError("A disabled V adapter changed.")
        if images_seen != int(sizes.sum()) or steps != sum(math.ceil(n / 32) for n in sizes):
            raise ValueError("Training changed the declared sample/minibatch budget.")
        server_seconds = time.perf_counter() - start
        state_bytes = sum(v.numel() * v.element_size() for v in state.values())
        factor_bytes = (sum(v.numel() * v.element_size() for k, v in state.items() if k.endswith(".B"))
                        if args.method == "FFA-LoRA" else state_bytes)
        row = dict(round=round_id, lr=learning_rate(round_id), clients=len(selected), images=images_seen,
                   steps=steps, loss=loss_sum / images_seen, conflicts=conflicts,
                   local_seconds=local_seconds, server_seconds=server_seconds,
                   trainable_parameters=sum(p.numel() for p in params),
                   upload_bytes=0 if central else factor_bytes * len(selected),
                   download_bytes=0 if central else factor_bytes * len(selected),
                   full_state_bytes_per_client=state_bytes,
                   prior_bytes_per_direction=len(selected) * len(experiment.classes) * 4 if yoyo else 0,
                   feature_images=2 * images_seen if yoyo else 0,
                   training_view_images=images_seen * (2 if yoyo else 1))
        history.append(row)
        saved = dict(round=round_id, state=state, server=server, history=history, signature=signature)
        if controllers:
            saved["controllers"] = controllers.state_dict()
        if round_id in (1, 25, 50, 100):
            save_checkpoint(folder / f"round_{round_id:03d}.pt", dict(saved, before=before,
                            clients={} if central else dict(zip(selected, clients)),
                            selected=selected, weights=weights))
        save_checkpoint(latest, saved)
        write_rows(folder / "training.csv", history)
        print(f"{args.method}: round {round_id}/100, loss={row['loss']:.6f}", flush=True)
    return latest
