"""Reproduction entry point. Heavy dependencies are imported after argument parsing."""
import argparse


def parser():
    p = argparse.ArgumentParser(description="Federated CLIP/LoRA and module-level G1-P reproduction")
    p.add_argument("action", choices=("prepare", "train", "calibrate", "evaluate", "ablation", "lambda", "interventions", "depth", "pareto", "reference-budget"))
    p.add_argument("--dataset", choices=("cifar100", "places"), default="cifar100")
    p.add_argument("--method", choices=("FedAvg", "FFA-LoRA", "LoRA-FAIR", "Fed-GraB", "FedPuReL_GM", "Fed-LIFT", "FedAdam"), default="FedAvg")
    p.add_argument("--data", default="data/cifar100", help="Dataset root (set explicitly for Places-LT)")
    p.add_argument("--output", default="runs/cifar100-dir05-seed42", help="Shared assets and per-method output directory")
    p.add_argument("--model-cache", default="cache/models")
    p.add_argument("--train-list", help="Places_LT_train.txt")
    p.add_argument("--test-list", help="Places_LT_test.txt; read only during evaluation, after coefficients are frozen")
    p.add_argument("--download", action="store_true", help="Allow torchvision to download CIFAR-100")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, help="Separate seed for the LT subset and client membership; defaults to --seed")
    p.add_argument("--imbalance", type=int, choices=(1, 50, 100, 200, 500), default=100)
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
    if args.action == "ablation" and (args.dataset != "cifar100" or args.method != "FedAvg"
            or args.imbalance != 100 or args.concentration != .5 or args.disable_deep_v or args.mode != "federated"
            or (args.data_seed if args.data_seed is not None else args.seed) != 42 or args.seed not in (42, 43, 44)):
        p.error("The six-row ablation requires CIFAR-100 IF100, Dir0.5, FedAvg, data seed42 and training seed42/43/44.")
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
