"""Expand checked-in experiment recipes into portable reproduction commands."""
import argparse
import itertools
import json
import shlex
import subprocess
import sys
from pathlib import Path


def commands(recipe, args):
    if recipe.get("version") != 1:
        raise ValueError("Unsupported recipe version")
    result, seen = [], set()
    for dataset, seed, concentration, imbalance, mode, disabled in itertools.product(
            recipe["datasets"], recipe["seeds"], recipe["concentrations"], recipe["imbalances"],
            recipe.get("modes", ["federated"]), recipe.get("disable_deep_v", [False])):
        data_seed = recipe["data_seed"]
        tag = f"{dataset}-if{imbalance if dataset == 'cifar100' else 'official'}-dir{concentration:g}-data{data_seed}-seed{seed}-{mode}"
        if disabled:
            tag += "-no-deep-v"
        root = Path(args.output) / tag
        shared = ["--dataset", dataset, "--seed", str(seed), "--data-seed", str(data_seed),
                  "--concentration", str(concentration), "--imbalance", str(imbalance),
                  "--mode", mode, "--output", str(root), "--device", args.device,
                  "--workers", str(args.workers), "--model-cache", args.model_cache]
        if disabled:
            shared.append("--disable-deep-v")
        if dataset == "places":
            shared.extend(["--data", args.places_data, "--train-list", args.places_train_list,
                           "--test-list", args.places_test_list])
        else:
            shared.extend(["--data", args.data])
            if args.download:
                shared.append("--download")
        methods = recipe.get("methods_by_dataset", {}).get(dataset, recipe["methods"])
        studies = [] if disabled and recipe.get("skip_studies_when_disabled") else recipe.get("studies", [])
        for method in methods:
            for action in ("prepare", "train", "calibrate", "evaluate", *studies):
                if args.stage != "all" and action != args.stage:
                    continue
                cmd = [sys.executable, "-m", "fedclip.run", action, *shared]
                if action != "prepare":
                    cmd.extend(["--method", method])
                if action == "train":
                    cmd.append("--resume")
                if tuple(cmd) not in seen:
                    result.append(cmd)
                    seen.add(tuple(cmd))
    return result


def main():
    p = argparse.ArgumentParser(description="Print or execute a declared experiment recipe")
    p.add_argument("recipe", type=Path)
    p.add_argument("--output", default="runs/reproduction")
    p.add_argument("--data", default="data/cifar100")
    p.add_argument("--places-data", default="data/places")
    p.add_argument("--places-train-list", default="data/places/Places_LT_train.txt")
    p.add_argument("--places-test-list", default="data/places/Places_LT_test.txt")
    p.add_argument("--model-cache", default="cache/models")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--download", action="store_true")
    p.add_argument("--stage", default="all", choices=("all", "prepare", "train", "calibrate", "evaluate",
                                                     "ablation", "lambda", "interventions", "depth", "pareto", "reference-budget"))
    p.add_argument("--execute", action="store_true", help="Execute the plan (default: print only)")
    args = p.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    plan = commands(recipe, args)
    if not plan:
        p.error("The selected stage is not present in this recipe.")
    print(f"{recipe['name']}: {len(plan)} commands", flush=True)
    for cmd in plan:
        print(subprocess.list2cmdline(cmd) if sys.platform == "win32" else shlex.join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
