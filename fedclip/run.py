"""Reproduction entry point. Heavy dependencies are imported after argument parsing."""
import argparse


def parser():
    p = argparse.ArgumentParser(description="Federated CLIP/LoRA with MC + AG + SR calibration")
    p.add_argument("action", choices=("prepare", "train", "calibrate", "evaluate", "ablation", "matched-budget",
                                      "lambda", "interventions", "depth", "pareto", "reference-budget", "suppression"))
    p.add_argument("--dataset", choices=("cifar100", "places", "imagenet"), default="cifar100")
    p.add_argument("--method", choices=("FedAvg", "FFA-LoRA", "LoRA-FAIR", "Fed-GraB", "FedYoYo", "FedPuReL_GM", "Fed-LIFT", "FedAdam"), default="FedAvg")
    p.add_argument("--data", default="data/cifar100", help="Image root (set explicitly for list-based datasets)")
    p.add_argument("--output", default="runs/cifar100-dir05-seed42", help="Shared assets and per-method output directory")
    p.add_argument("--model-cache", default="cache/models")
    p.add_argument("--train-list", help="Places-LT or ImageNet-LT training list")
    p.add_argument("--test-list", help="Test list, read only after coefficients are frozen")
    p.add_argument("--class-map", help="ImageNet-LT label to CLIP name mapping")
    p.add_argument("--fedyoyo-dir", default="cache/fedyoyo", help="Directory containing pinned autoaug.py")
    p.add_argument("--download", action="store_true", help="Fetch CIFAR-100 and the pinned FedYoYo policy when needed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, help="Separate seed for the LT subset and client membership; defaults to --seed")
    p.add_argument("--imbalance", type=int, choices=(1, 20, 50, 100, 200, 500), default=100)
    p.add_argument("--mode", choices=("federated", "central"), default="federated")
    p.add_argument("--disable-deep-v", action="store_true", help="Diagnostic training control: bypass V-LoRA in layers 9-12")
    p.add_argument("--concentration", type=float, default=.5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--stop-round", type=int, default=100, help="Stop early at a round boundary; the protocol remains 100 rounds")
    p.add_argument("--resume", action="store_true", help="Continue this method's own checkpoint")
    p.add_argument("--study-variant", choices=("primary", "extended"), default="primary",
                   help="Pareto primary uses the declared panel grid; extended sweeps both LiNeS directions")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 1 <= args.stop_round <= 100 or args.concentration <= 0 or args.workers < 0 or args.threads < 1:
        p.error("Require 1 <= stop-round <= 100, concentration > 0, workers >= 0, threads >= 1.")
    if args.mode == "central" and args.method not in ("FedAvg", "FedPuReL_GM"):
        p.error("The central control supports FedAvg and FedPuReL_GM only.")
    if args.disable_deep_v and args.method != "FedAvg":
        p.error("The declared training-deletion control uses FedAvg.")
    if args.action == "suppression" and (args.dataset != "cifar100" or args.method not in ("FedAvg", "FedYoYo")
                                        or args.disable_deep_v or args.mode != "federated"):
        p.error("Score suppression uses federated CIFAR FedAvg or FedYoYo with all V adapters.")
    if args.action == "train" and args.method == "FedYoYo":
        from .assets import yoyo_policy
        yoyo_policy(args.fedyoyo_dir, download=args.download)
    if args.action in ("ablation", "matched-budget"):
        allowed = {"cifar100": (42, 43, 44)}
        if args.action == "ablation":
            allowed["places"] = (42,)
        if (args.seed not in allowed.get(args.dataset, ()) or args.method != "FedAvg" or args.imbalance != 100
                or args.concentration != .5 or args.disable_deep_v or args.mode != "federated"
                or (args.data_seed if args.data_seed is not None else args.seed) != 42):
            p.error("Use the declared FedAvg ablation recipe with a fixed data seed of 42.")
    from .runtime import Experiment
    experiment = Experiment(args, prepare=args.action == "prepare")
    if args.action == "prepare":
        print(f"Prepared {len(experiment.split['train_indices'])} training images and 20 clients in {experiment.root}")
    elif args.action == "train":
        from .training import train
        print(train(experiment))
    elif args.action == "calibrate":
        from .calibration import calibrate
        calibrate(experiment)
    elif args.action == "evaluate":
        from .evaluation import evaluate
        for row in evaluate(experiment):
            print(row)
    else:
        from .studies import execute
        execute(experiment, args.action)


if __name__ == "__main__":
    main()
