"""Aggregate newly generated experiment CSVs without importing archived results."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_rows, sha256, write_json, write_rows

GROUPS = ("All", "Head", "Middle", "Tail")
ABLATIONS = ("GM", "UNI", "LYR", "MAG", "SHF", "Ours")


def number(value):
    return None if value is None or value == "" else float(value)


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
        seen_runs += 1
        meta = {key: cfg.get(key) for key in ("dataset", "seed", "data_seed", "imbalance", "concentration", "mode", "disable_deep_v")}
        for folder in sorted(run.iterdir()):
            if not folder.is_dir() or not (folder / "round_100.pt").exists():
                continue
            case = dict(meta, backbone=folder.name, run=run.relative_to(root).as_posix())
            path = folder / "evaluation/metrics.csv"
            if path.exists():
                tables["main_results"].extend(dict(case, **{k: v for k, v in r.items() if k not in case}) for r in read_rows(path))
            for study in ("ablation", "lambda", "interventions", "depth", "pareto", "reference-budget"):
                base = folder / "studies" / study
                receipt_path = base / "complete.json"
                if not receipt_path.exists():
                    continue
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if not receipt.get("complete") or receipt["protocol_sha256"] != sha256(base / "protocol.json"):
                    raise ValueError(f"Invalid study completion record: {base}")
                if receipt["conditions"] != [r["condition"] for r in read_rows(base / "results.csv")]:
                    raise ValueError(f"Incomplete study results: {base}")
                for name in ("results", "module_interventions", "score_associations", "prediction_states", "gain_decomposition", "reference_budget", "calibration_cost"):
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
                tables["costs"].append(dict(case, completed_rounds=len(training),
                    training_seconds=sum(float(r["local_seconds"]) + float(r["server_seconds"]) for r in training),
                    calibration_seconds=sum(float(r["seconds"]) for r in timings) if timings else None,
                    training_upload_bytes=sum(int(r["upload_bytes"]) for r in training),
                    training_download_bytes=sum(int(r["download_bytes"]) for r in training),
                    calibration_numeric_upload_bytes=sum(int(r["numeric_bytes"]) for r in communication) if communication else None,
                    prior_upload_bytes=sum(int(r["numeric_bytes"]) for r in prior if r["direction"] == "upload"),
                    prior_download_bytes=sum(int(r["numeric_bytes"]) for r in prior if r["direction"] == "download"),
                    simulated_communication=True))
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
    for name, rows in tables.items():
        write_rows(args.output / f"{name}.csv", rows)
    if "ablation" in tables:
        try:
            per_seed, summary, paired = ablation_statistics(tables["ablation"])
        except ValueError as exc:
            write_json(args.output / "ablation_status.json", dict(complete=False, reason=str(exc)))
            raise SystemExit(str(exc))
        else:
            for name, rows in (("ablation_per_seed", per_seed), ("ablation_summary", summary), ("ablation_paired", paired)):
                write_rows(args.output / f"{name}.csv", rows)
            write_json(args.output / "ablation_status.json", dict(complete=True, training_seeds=3))
    write_json(args.output / "summary.json", dict(runs=count, tables={k: len(v) for k, v in tables.items()}))
    print(f"Collected {count} run directories into {args.output}")


if __name__ == "__main__":
    main()
