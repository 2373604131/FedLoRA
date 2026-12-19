"""Aggregate newly generated experiment CSVs without importing archived results."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluation import COMPONENTS, read_evaluation
from .federated_moments import DRAWS
from .io import read_rows, sha256, write_json, write_rows
from .runtime import MAIN_METHODS

GROUPS = ("All", "Head", "Middle", "Tail")
ABLATIONS = ("GM", "UNI", "LYR", "MAG", "SHF", "Ours")


def component_statistics(rows):
    """Table 3. Average paired reference draws first, then weight training seeds equally."""
    cases = defaultdict(list)
    for row in rows:
        cases[row["dataset"], int(row["seed"]), row["variant"]].append(row)
    per_seed, summary, paired = [], [], []
    for dataset in sorted({row["dataset"] for row in rows}):
        seeds = (42, 43, 44) if dataset == "cifar100" else (42,)
        variants = ("GM", *COMPONENTS)
        if {k[1:] for k in cases if k[0] == dataset} != {(s, v) for s in seeds for v in variants}:
            raise ValueError(f"Missing or unexpected component runs for {dataset}. Expected seeds {seeds}.")
        means = {}
        for seed in seeds:
            for variant in variants:
                values = cases[dataset, seed, variant]
                expected = [""] if variant == "GM" else list(map(str, DRAWS))
                if sorted(str(v["draw"]) for v in values) != expected:
                    raise ValueError(f"Incomplete or duplicated draws for {dataset}, {seed}, {variant}.")
                row = dict(dataset=dataset, seed=seed, variant=variant, reference_draws=0 if variant == "GM" else len(values))
                for group in GROUPS:
                    x = np.asarray([float(v[group]) for v in values])
                    row[group] = float(x.mean())
                    row[group + "_draw_std"] = float(x.std(ddof=1)) if len(x) > 1 else None
                per_seed.append(row)
                means[seed, variant] = row
        for variant in variants:
            row = dict(dataset=dataset, variant=variant, training_seeds=len(seeds))
            for group in GROUPS:
                x = np.asarray([means[s, variant][group] for s in seeds])
                row[group + "_mean"] = float(x.mean())
                row[group + "_std"] = float(x.std(ddof=1)) if len(x) > 1 else None
            summary.append(row)
        for left, right in (("B1", "A1"), ("B2", "A2"), ("B2", "B1"), ("B3", "B2"), ("B3", "GM")):
            row = dict(dataset=dataset, difference=f"{left} minus {right}", training_seeds=len(seeds))
            for group in GROUPS:
                delta = [means[s, left][group] - means[s, right][group] for s in seeds]
                row[group + "_mean_pp"] = float(np.mean(delta))
                row[group + "_std_pp"] = float(np.std(delta, ddof=1)) if len(delta) > 1 else None
            paired.append(row)
    return per_seed, summary, paired


def paper_tables(tables):
    """Select only the baseline protocol. Never pool stress runs or other seeds."""
    seen = set()
    for row in tables.get("main_results", []):
        if (row["mode"] != "federated" or row["disable_deep_v"] or row["seed"] != 42
                or row["data_seed"] != 42 or row["concentration"] != .5 or row["imbalance"] not in (None, 100)):
            continue
        method, rule = row["backbone"], row["deployment"]
        key = row["dataset"], method, rule
        if key in seen:
            raise ValueError(f"Duplicate main experiment: {key}")
        seen.add(key)
        if ((method in MAIN_METHODS and rule in ("Unedited-GM", "G1-P+"))
                or (method == "FedAvg" and rule == "Zero-Shot")):
            tables["table1"].append(row)
        if method in ("FedAvg", "FedAdam") and rule in ("Unedited-GM", "WiSE-FT", "LiNeS", "MonoSoup", "G1-P+"):
            tables["table2_extended"].append(row)
            if method == "FedAvg":
                tables["table2"].append(row)
    for row in tables.get("draw_metrics", []):
        if (row["dataset"] == "cifar100" and row["seed"] == row["data_seed"] == 42
                and row["mode"] == "federated" and not row["disable_deep_v"]
                and row["backbone"] in ("FedAvg", "LoRA-FAIR", "FedPuReL_GM")
                and row["deployment"] in ("Unedited-GM", "G1-P+", "G1-P", "No-SR", "ClientLocal")
                and row["draw"] in ("", "0")):
            if row["imbalance"] == 100:
                tables["heterogeneity"].append(row)
            if row["concentration"] == .5:
                tables["imbalance"].append(row)


def ablation_statistics(rows):
    rows = [r for r in rows if r.get("method") in ABLATIONS]
    by_case = defaultdict(list)
    for row in rows:
        by_case[int(row["seed"]), row["method"]].append(row)
    expected = {(s, m) for s in (42, 43, 44) for m in ABLATIONS}
    if set(by_case) != expected:
        raise ValueError("A complete ablation requires all six methods at training seeds 42, 43, 44.")
    per_seed = []
    for (seed, method), values in sorted(by_case.items()):
        count = 20 if method == "SHF" else 1
        if len(values) != count or len({r["condition"] for r in values}) != count:
            raise ValueError(f"Incomplete or duplicated {method} at seed {seed}.")
        if method == "SHF" and {int(r["permutation"]) for r in values} != set(range(20)):
            raise ValueError("SHF requires all 20 predetermined permutations.")
        row = dict(seed=seed, method=method, models=count)
        for group in GROUPS:
            x = np.array([float(r[group]) for r in values])
            row[group] = float(x.mean())
            row[group + "_within_permutation_std"] = float(x.std(ddof=1)) if count == 20 else None
        per_seed.append(row)
    ours = {r["seed"]: r for r in per_seed if r["method"] == "Ours"}
    summary, paired = [], []
    for method in ABLATIONS:
        values = [r for r in per_seed if r["method"] == method]
        row = dict(method=method, training_seeds=3, permutations_per_seed=20 if method == "SHF" else 0)
        diff = dict(method=method, reference="Ours", direction="control minus Ours", training_seeds=3)
        for group in GROUPS:
            x = np.array([r[group] for r in values])
            d = np.array([r[group] - ours[r["seed"]][group] for r in values])
            row[group + "_mean"], row[group + "_std"] = float(x.mean()), float(x.std(ddof=1))
            diff[group + "_mean_pp"], diff[group + "_std_pp"] = float(d.mean()), float(d.std(ddof=1))
        summary.append(row)
        if method != "Ours":
            paired.append(diff)
    return per_seed, summary, paired


def collect(root):
    tables = defaultdict(list)
    seen_runs = 0
    for split in sorted(Path(root).rglob("split.json")):
        run = split.parent
        protocol_path = run / "protocol.json"
        if not protocol_path.exists():
            continue
        cfg = json.loads(protocol_path.read_text(encoding="utf-8"))
        if "protocol" not in cfg or "dataset" not in cfg:
            continue
        if cfg["protocol"].get("calibration") != "MC + AG + SR":
            continue
        seen_runs += 1
        meta = {key: cfg.get(key) for key in ("dataset", "seed", "data_seed", "imbalance", "concentration", "mode", "disable_deep_v")}
        for folder in sorted(run.iterdir()):
            if not folder.is_dir() or not (folder / "round_100.pt").exists():
                continue
            case = dict(meta, backbone=folder.name, run=run.relative_to(root).as_posix())
            if (folder / "evaluation/complete.json").exists():
                scores, details = read_evaluation(folder)
                for name, rows in (("main_results", scores), ("draw_metrics", details)):
                    tables[name].extend(dict(case, **{k: v for k, v in r.items() if k not in case}) for r in rows)
                for name in ("prediction_bins", "tail_endpoints", "deep_v_direction"):
                    path = folder / "evaluation" / f"{name}.csv"
                    if path.exists():
                        tables[name].extend(dict(case, **r) for r in read_rows(path))
            for study in ("ablation", "matched-budget", "lambda", "interventions", "depth", "pareto",
                          "reference-budget", "suppression"):
                base = folder / "studies" / study
                receipt_path = base / "complete.json"
                if not receipt_path.exists():
                    continue
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if not receipt.get("complete") or receipt["protocol_sha256"] != sha256(base / "protocol.json"):
                    raise ValueError(f"Invalid study completion record: {base}")
                if receipt["conditions"] != [r["condition"] for r in read_rows(base / "results.csv")]:
                    raise ValueError(f"Incomplete study results: {base}")
                for name in ("results", "module_interventions", "score_associations", "prediction_states",
                             "gain_decomposition", "reference_budget", "calibration_cost",
                             "rms_matching", "tail_margin_changes"):
                    path = base / f"{name}.csv"
                    if path.exists():
                        key = ("reference_budget_conditions" if study == "reference-budget" else study) if name == "results" else name
                        tables[key].extend(dict(case, study=study, **{k: v for k, v in r.items() if k not in case}) for r in read_rows(path))
            weight_path = folder / "calibration/weights.csv"
            if weight_path.exists():
                tables["module_weights"].extend(dict(case, **r) for r in read_rows(weight_path))
            training_path = folder / "training.csv"
            if training_path.exists():
                training = read_rows(training_path)
                timing_path = folder / "calibration/timing.csv"
                communication_path = folder / "calibration/communication.csv"
                timings = read_rows(timing_path) if timing_path.exists() else []
                communication = read_rows(communication_path) if communication_path.exists() else []
                prior_path = folder / "prior_communication.csv"
                prior = read_rows(prior_path) if prior_path.exists() else []
                per_round_prior = sum(int(r.get("prior_bytes_per_direction", 0)) for r in training)
                # One deployment uses one draw. Record repeated experiments separately.
                single = [r for r in communication if r["draw"] == "0"]
                tables["calibration_by_draw"].extend(dict(case, **r) for r in timings)
                tables["costs"].append(dict(case, completed_rounds=len(training),
                    training_seconds=sum(float(r["local_seconds"]) + float(r["server_seconds"]) for r in training),
                    calibration_median_seconds=float(np.median([float(r["calibration_seconds"]) for r in timings])) if timings else None,
                    training_upload_bytes=sum(int(r["upload_bytes"]) for r in training),
                    training_download_bytes=sum(int(r["download_bytes"]) for r in training),
                    calibration_numeric_upload_bytes=sum(int(r["numeric_uplink"]) for r in single) if single else None,
                    calibration_numeric_download_bytes=sum(int(r["phase1_download"]) for r in single) if single else None,
                    prior_upload_bytes=per_round_prior + sum(int(r["numeric_bytes"]) for r in prior if r["direction"] == "upload"),
                    prior_download_bytes=per_round_prior + sum(int(r["numeric_bytes"]) for r in prior if r["direction"] == "download"),
                    simulated_communication=True))
    paper_tables(tables)
    return tables, seen_runs


def main(argv=None):
    p = argparse.ArgumentParser(description="Aggregate experiment outputs and paired ablation statistics")
    p.add_argument("--input", type=Path, default=Path("runs/reproduction"))
    p.add_argument("--output", type=Path, default=Path("runs/summary"))
    args = p.parse_args(argv)
    tables, count = collect(args.input)
    if not tables:
        p.error("No completed experiment outputs found.")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, handler, prefix in (("ablation", component_statistics, "table3"),
                                  ("matched-budget", ablation_statistics, "matched_budget")):
        if name not in tables:
            continue
        per_seed, summary, paired = handler(tables[name])
        tables[prefix + "_per_seed"] = per_seed
        tables[prefix] = summary
        tables[prefix + "_paired"] = paired
    for name, rows in tables.items():
        if rows:
            write_rows(args.output / f"{name}.csv", rows)
    write_json(args.output / "summary.json", dict(runs=count, tables={k: len(v) for k, v in tables.items()}))
    print(f"Collected {count} run directories into {args.output}")


if __name__ == "__main__":
    main()
