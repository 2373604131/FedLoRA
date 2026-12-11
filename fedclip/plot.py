"""Export figures from freshly generated summary CSVs; no embedded results."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_rows, write_json

COLORS = ("#245d80", "#d3653b", "#469182", "#86629b", "#b28b32", "#666666")


def grouped(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row.get(k, "") for k in keys)].append(row)
    return result


def load(root, name):
    path = root / f"{name}.csv"
    return read_rows(path) if path.exists() else []


def slug(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def main(argv=None):
    p = argparse.ArgumentParser(description="Plot available experiment summaries")
    p.add_argument("--input", type=Path, default=Path("runs/summary"))
    p.add_argument("--output", type=Path, default=Path("figures"))
    args = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.prop_cycle": matplotlib.cycler(color=COLORS)})
    args.output.mkdir(parents=True, exist_ok=True)
    exported = []

    def save(fig, name):
        fig.tight_layout()
        for extension in ("pdf", "svg", "png"):
            path = args.output / f"{slug(name)}.{extension}"
            fig.savefig(path, dpi=220, bbox_inches="tight")
            exported.append(path.name)
        plt.close(fig)

    rows = load(args.input, "ablation_summary")
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
        x = np.arange(len(rows))
        for ax, group in zip(axes, ("All", "Tail")):
            ax.bar(x, [float(r[group + "_mean"]) for r in rows], yerr=[float(r[group + "_std"]) for r in rows],
                   color=[COLORS[1] if r["method"] == "Ours" else COLORS[0] for r in rows], capsize=3, width=.65)
            ax.set_xticks(x, [r["method"] for r in rows])
            ax.set_ylabel(f"{group} macro accuracy (%)")
            ax.set_ylim(bottom=0)
            ax.set_title("Mean ± SD across training seeds")
        save(fig, "ablation")

    rows = [r for r in load(args.input, "lambda") if r.get("lambda", "") != ""]
    for key, cases in grouped(rows, ("run", "backbone")).items():
        cases.sort(key=lambda r: float(r["lambda"]))
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        for group in ("All", "Head", "Middle", "Tail"):
            ax.plot([float(r["lambda"]) for r in cases], [float(r[group]) for r in cases], "o-", label=group, markersize=4)
        ax.set(xlabel="λ", ylabel="Macro accuracy (%)", title=f"{cases[0]['dataset']} · {key[1]}")
        ax.legend(frameon=False, ncol=2)
        save(fig, "lambda_" + "_".join(key))

    all_main = load(args.input, "main_results")
    main_rows = [r for r in all_main if r["dataset"] == "cifar100" and
                 r.get("mode") == "federated" and r.get("disable_deep_v") in ("False", "false") and
                 r["deployment"] in ("Unedited-GM", "G1-P") and str(r["seed"]) == "42"]
    by_if = grouped(main_rows, ("concentration", "backbone", "deployment"))
    if any(len({r["imbalance"] for r in cases}) > 1 for cases in by_if.values()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for (concentration, backbone, rule), cases in by_if.items():
            cases.sort(key=lambda r: int(r["imbalance"]))
            if len(cases) < 2:
                continue
            for ax, group in zip(axes, ("All", "Tail")):
                ax.plot([int(r["imbalance"]) for r in cases], [float(r[group]) for r in cases],
                        marker="o", linestyle="-" if rule == "G1-P" else "--", markersize=4,
                        label=f"{backbone} / {rule} / Dir {concentration}")
                ax.set(xlabel="Nominal imbalance factor", ylabel=f"{group} macro accuracy (%)", xscale="log")
                ax.set_xticks([1, 50, 100, 200, 500], ["1", "50", "100", "200", "500"])
        axes[1].legend(frameon=False, fontsize=7, loc="best")
        save(fig, "imbalance")

    for key, cases in grouped(load(args.input, "depth"), ("run", "backbone")).items():
        boundary = [r for r in cases if re.fullmatch(r"Drop\d+-12V", r["condition"])]
        boundary.sort(key=lambda r: int(r["condition"][4:].split("-")[0]))
        if not boundary:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, group in zip(axes, ("All", "Tail")):
            ax.plot([int(r["condition"][4:].split("-")[0]) for r in boundary],
                    [float(r[group + "_delta_pp"]) for r in boundary], "o-", markersize=4)
            ax.axhline(0, color="#777777", lw=.8)
            ax.set(xlabel="First removed V block (through block 12)", ylabel=f"Δ{group} from GM (pp)")
            ax.set_xticks([1, 3, 6, 9, 12])
        save(fig, "depth_boundaries_" + "_".join(key))

    control_keys = ("dataset", "imbalance", "concentration", "data_seed", "seed", "backbone")
    controls = [r for r in all_main if r["deployment"] in ("Unedited-GM", "G1-P")]
    for key, cases in grouped(controls, control_keys).items():
        settings = sorted({(r["mode"], r["disable_deep_v"]) for r in cases})
        if len(settings) < 2:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, group in zip(axes, ("All", "Tail")):
            for j, deployment in enumerate(("Unedited-GM", "G1-P")):
                values = [next((float(r[group]) for r in cases if (r["mode"], r["disable_deep_v"]) == setting
                                and r["deployment"] == deployment), np.nan) for setting in settings]
                ax.bar(np.arange(len(settings)) + (j - .5) * .36, values, width=.36, label=deployment)
            ax.set_xticks(range(len(settings)), [mode + ("\nV9–12 disabled" if disabled.lower() == "true" else "\nFull adapters")
                                                 for mode, disabled in settings])
            ax.set_ylabel(f"{group} macro accuracy (%)")
        axes[1].legend(frameon=False, fontsize=8)
        save(fig, "training_controls_" + "_".join(key))

    rows = [r for r in load(args.input, "pareto") if r.get("family")]
    for key, cases in grouped(rows, ("run", "backbone")).items():
        fig, ax = plt.subplots(figsize=(5, 4))
        for (family,), curve in grouped(cases, ("family",)).items():
            curve.sort(key=lambda r: float(r["beta"]))
            ax.plot([float(r["Head"]) for r in curve], [float(r["Tail"]) for r in curve], "o-", label=family, markersize=3)
        ax.set(xlabel="Head macro accuracy (%)", ylabel="Tail macro accuracy (%)",
               title=f"{cases[0]['dataset']} · {key[1]}")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "head_tail_" + "_".join(key))

    for key, cases in grouped(load(args.input, "module_interventions"), ("run", "backbone")).items():
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for projection, marker, color in zip("QKV", ("o", "s", "^"), COLORS):
            points = [r for r in cases if r["projection"] == projection]
            ax.scatter([float(r["common_ratio"]) for r in points], [float(r["Tail_delta_pp"]) for r in points],
                       marker=marker, color=color, label=projection, s=35)
        for point in cases:
            if point["site"] == "12V":
                ax.annotate("12V", (float(point["common_ratio"]), float(point["Tail_delta_pp"])), xytext=(4, 4), textcoords="offset points")
        ax.axhline(0, color="#777777", lw=.8)
        ax.set(xlabel="Shared-response ratio η", ylabel="ΔTail after removing one module (pp)",
               title=f"{cases[0]['dataset']} · seed {cases[0]['seed']}")
        ax.legend(frameon=False)
        save(fig, "module_diagnostics_" + "_".join(key))

    gains = load(args.input, "gain_decomposition")
    for key, cases in grouped(gains, ("run", "backbone", "study")).items():
        points = [next((r for r in cases if r["group"] == group and r["condition"] == condition), None)
                  for group in ("Head", "Middle", "Tail") for condition in ("UNI", "Ours")]
        if any(r is None for r in points):
            continue
        fig, ax = plt.subplots(figsize=(7, 3.8))
        x = np.arange(6)
        positive, negative = np.zeros(6), np.zeros(6)
        for field, label, color, sign in (("recovered_pp", "Recovered", COLORS[0], 1), ("new_correct_pp", "New correct", COLORS[2], 1),
                                          ("lost_zero_shot_pp", "Lost zero-shot", COLORS[1], -1), ("lost_finetuning_pp", "Lost fine-tuning", COLORS[3], -1)):
            values = np.array([float(r[field]) for r in points])
            bottom = positive if sign > 0 else negative
            ax.bar(x, values, bottom=bottom.copy(), label=label, color=color, width=.65)
            bottom += values
        ax.scatter(x, [float(r["net_delta_pp"]) for r in points], color="black", s=16, label="Net change", zorder=4)
        ax.axhline(0, color="#777777", lw=.7)
        ax.set_xticks(x, [f"{g}\n{c}" for g in ("Head", "Middle", "Tail") for c in ("UNI", "Ours")])
        ax.set_ylabel("Change from GM (percentage points)")
        ax.legend(frameon=False, fontsize=8, ncol=3)
        save(fig, "gain_decomposition_" + "_".join(key))

    for key, cases in grouped(load(args.input, "module_weights"), ("run", "backbone")).items():
        if len(cases) != 36:
            continue
        lookup = {r["site"]: float(r["weight"]) for r in cases}
        matrix = np.array([[lookup[f"{l:02d}{p}"] for p in "QKV"] for l in range(1, 13)])
        fig, ax = plt.subplots(figsize=(3.3, 4.2))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(3), list("QKV"))
        ax.set_yticks(range(12), range(1, 13))
        ax.set(xlabel="Projection", ylabel="Visual block", title=key[1])
        fig.colorbar(im, ax=ax, label="G1-P retention")
        save(fig, "weights_" + "_".join(key))

    for key, cases in grouped(load(args.input, "reference_budget"), ("run", "backbone")).items():
        cases.sort(key=lambda r: int(r["cap"]))
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
        for ax, group in zip(axes, ("All", "Tail")):
            ax.errorbar([int(r["cap"]) for r in cases], [float(r[group + "_mean"]) for r in cases],
                        yerr=[float(r[group + "_std"]) for r in cases], marker="o", capsize=3)
            ax.set(xlabel="Reference cap per client", ylabel=f"{group} macro accuracy (%)", xscale="log")
            ax.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
        save(fig, "reference_budget_" + "_".join(key))

    if not exported:
        p.error("No supported summary tables were found.")
    write_json(args.output / "figure_manifest.json", dict(files=exported, source=str(args.input)))
    print(f"Exported {len(exported)} files to {args.output}")


if __name__ == "__main__":
    main()
