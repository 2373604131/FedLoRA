"""Export figures from freshly generated summary CSVs; no embedded results."""
import argparse
import json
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
    manifest = root / "summary.json"
    if manifest.exists() and not json.loads(manifest.read_text(encoding="utf-8"))["tables"].get(name):
        return []
    path = root / f"{name}.csv"
    return read_rows(path) if path.exists() else []


def slug(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def deep_v_panels(plt, directions, margins):
    """Mean direction and observed error change, plus matched score suppression."""
    from .runtime import MAIN_METHODS

    pairs = grouped(directions, ("backbone", "dataset"))
    methods = [m for m in MAIN_METHODS if any(k[0] == m for k in pairs)]
    datasets = [d for d in ("cifar100", "places", "imagenet") if any((m, d) in pairs for m in methods)]
    dataset_labels = {"cifar100": "CIFAR", "places": "Places", "imagenet": "ImageNet"}
    method_labels = {"Fed-GraB": "Fed-GraB*", "FedPuReL_GM": "FedPuReL GM"}
    curves = grouped(margins, ("backbone",))
    panels = 2 + bool(curves)
    fig = plt.figure(figsize=(3.7 * panels, 4.2))
    grid = fig.add_gridspec(max(1, len(curves)), panels, width_ratios=[1, 1] + ([1.7] if curves else []))
    for col, (field, label, scale) in enumerate([
            ("signed_head_tail", "Head–tail shift (×10⁻³)", 1000),
            ("tail_to_head_delta_pp", "Δ tail-to-head error (pp)", 1)]):
        ax = fig.add_subplot(grid[:, col])
        matrix = np.full((len(methods), len(datasets)), np.nan)
        for i, m in enumerate(methods):
            for j, d in enumerate(datasets):
                rows = pairs[m, d]
                if rows:
                    matrix[i, j] = scale * np.mean([float(r[field]) for r in rows])
        bound = max(1e-12, np.nanmax(np.abs(matrix)))
        ax.imshow(matrix, vmin=-bound, vmax=bound, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(len(datasets)), [dataset_labels[d] for d in datasets])
        ax.set_yticks(range(len(methods)), [method_labels.get(m, m) for m in methods] if col == 0 else [])
        ax.set_title(label)
        for (i, j), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                        color="white" if abs(value) > .61 * bound else "#132332", fontsize=9)
    x = np.linspace(-45, 45, 680)
    density_axes = []
    for i, ((method,), rows) in enumerate(sorted(curves.items())):
        ax = fig.add_subplot(grid[i, -1])
        density_axes.append(ax)
        ax.axvline(0, lw=.8, color="#666666", linestyle=":")
        for tag, color, style in (("Shared", COLORS[1], "-"), ("Varying", COLORS[0], "--")):
            delta = 1000 * np.array([float(r[tag]) for r in rows])
            # Fixed-bandwidth Gaussian density on the plotted margin scale.
            z = (x[:, None] - delta[None, :]) / 1.05
            density = np.exp(-.5 * z ** 2).mean(axis=1) / (1.05 * np.sqrt(2 * np.pi))
            ax.plot(x, density, style, color=color, label=f"{tag} · {100 * np.mean(delta > 0):.1f}% improved")
            ax.fill_between(x, density, color=color, alpha=.12)
        ax.set(title=method, xlim=(-45, 45), yticks=[])
        ax.legend(frameon=False, fontsize=7)
    if curves:
        top = max(panel.get_ylim()[1] for panel in density_axes)
        for panel in density_axes:
            panel.set_ylim(0, top)
        ax.set_xlabel("Change in tail margin (×10⁻³)")
    return fig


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

    for (dataset,), rows in grouped(load(args.input, "table3"), ("dataset",)).items():
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
        x = np.arange(len(rows))
        for ax, group in zip(axes, ("All", "Tail")):
            sd = [float(r[group + "_std"]) for r in rows] if int(rows[0]["training_seeds"]) > 1 else None
            ax.bar(x, [float(r[group + "_mean"]) for r in rows], yerr=sd, capsize=3, width=.65,
                   color=[COLORS[1] if r["variant"] == "B3" else COLORS[0] for r in rows])
            ax.set_xticks(x, [r["variant"] for r in rows])
            ax.set_ylabel(f"{group} macro accuracy (%)")
            ax.set_title(f"{dataset} · " + ("Mean ± training SD" if sd else "One training seed"))
        save(fig, "components_" + dataset)

    rows = load(args.input, "matched_budget")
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
        save(fig, "matched_budget")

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
    main_rows = [r for r in load(args.input, "imbalance") if r["deployment"] in ("Unedited-GM", "G1-P+")]
    by_if = grouped(main_rows, ("concentration", "backbone", "deployment"))
    if any(len({r["imbalance"] for r in cases}) > 1 for cases in by_if.values()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for (concentration, backbone, rule), cases in by_if.items():
            cases.sort(key=lambda r: int(r["imbalance"]))
            if len(cases) < 2:
                continue
            for ax, group in zip(axes, ("All", "Tail")):
                ax.plot([int(r["imbalance"]) for r in cases], [float(r[group]) for r in cases],
                        marker="o", linestyle="-" if rule == "G1-P+" else "--", markersize=4,
                        label=f"{backbone} / {rule} / Dir {concentration}")
                ax.set(xlabel="Nominal imbalance factor", ylabel=f"{group} macro accuracy (%)", xscale="log")
                ax.set_xticks([1, 20, 50, 100, 200, 500], ["1", "20", "50", "100", "200", "500"])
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
    controls = [r for r in all_main if r["deployment"] in ("Unedited-GM", "G1-P+")]
    for key, cases in grouped(controls, control_keys).items():
        settings = sorted({(r["mode"], r["disable_deep_v"]) for r in cases})
        if len(settings) < 2:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, group in zip(axes, ("All", "Tail")):
            for j, deployment in enumerate(("Unedited-GM", "G1-P+")):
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
        cases = [r for r in cases if r["draw"] == "0"]
        if len(cases) != 36:
            continue
        lookup = {r["site"]: float(r["weight"]) for r in cases}
        matrix = np.array([[lookup[f"{l:02d}{p}"] for p in "QKV"] for l in range(1, 13)])
        fig, ax = plt.subplots(figsize=(3.3, 4.2))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(3), list("QKV"))
        ax.set_yticks(range(12), range(1, 13))
        ax.set(xlabel="Projection", ylabel="Visual block", title=key[1])
        fig.colorbar(im, ax=ax, label="G1-P+ retention (draw 0)")
        save(fig, "weights_" + "_".join(key))

    for key, cases in grouped(load(args.input, "reference_budget"), ("run", "backbone")).items():
        cases.sort(key=lambda r: int(r["cap"]))
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
        for ax, group in zip(axes, ("All", "Tail")):
            ax.errorbar([int(r["cap"]) for r in cases], [float(r[group + "_mean"]) for r in cases],
                        yerr=[float(r[group + "_std"]) for r in cases], marker="o", capsize=3)
            ax.set(xlabel="Reference cap per client", ylabel=f"{group} macro accuracy (%)", xscale="log")
            ax.set_xticks([int(r["cap"]) for r in cases], [r["cap"] for r in cases])
        save(fig, "reference_budget_" + "_".join(key))

    def canonical(row):
        return (row["seed"] == row["data_seed"] == "42" and row["concentration"] == "0.5"
                and row["imbalance"] in ("100", "") and row["mode"] == "federated"
                and row["disable_deep_v"].lower() == "false")

    bins = [r for r in load(args.input, "prediction_bins") if canonical(r)
            and r["dataset"] == "cifar100" and r["backbone"] == "FedAvg"]
    if bins:
        names = ["Zero-Shot", "Unedited-GM", "WiSE-FT", "LiNeS", "G1-P+"]
        values = grouped(bins, ("deployment", "bin"))
        matrix = np.array([[np.mean([float(r["ratio"]) for r in values[name, str(i)]])
                            for i in range(1, 11)] for name in names])
        bound = max(.01, float(np.abs(np.log2(np.maximum(matrix, .01))).max()))
        fig, ax = plt.subplots(figsize=(7, 3))
        im = ax.imshow(np.log2(np.maximum(matrix, .01)), cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        ax.set_yticks(range(len(names)), names)
        ax.set_xticks(range(10), range(1, 11))
        ax.set_xlabel("CIFAR-100-LT classes by decreasing training frequency (10 per bin)")
        fig.colorbar(im, ax=ax, label="log₂(predicted / true)")
        save(fig, "prediction_bias")

    endpoints = [r for r in load(args.input, "tail_endpoints") if canonical(r)
                 and r["backbone"] == "FedAvg" and r["zero_correct"] == r["gm_correct"] == "False"
                 and r["accuracy"]]
    if endpoints:
        datasets = sorted({r["dataset"] for r in endpoints})
        fig, ax = plt.subplots(figsize=(6.4, 3.5))
        for j, name in enumerate(("WiSE-FT", "LiNeS", "MonoSoup", "G1-P+")):
            rates = [np.mean([float(r["accuracy"]) for r in endpoints
                              if r["dataset"] == ds and r["deployment"] == name]) for ds in datasets]
            ax.bar(np.arange(len(datasets)) + (j - 1.5) * .19, rates, width=.18, label=name)
        ax.set_xticks(range(len(datasets)), datasets)
        ax.set_ylabel("Corrected tail images (%)")
        ax.set_title("Tail images missed by both zero-shot CLIP and FedAvg")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        save(fig, "tail_recovery")

    directions = [r for r in load(args.input, "deep_v_direction") if canonical(r)]
    margins = [r for r in load(args.input, "tail_margin_changes") if canonical(r)]
    if any(r["backbone"] == "FedAvg" for r in directions):
        save(deep_v_panels(plt, directions, margins), "deep_v_response")

    if not exported:
        p.error("No supported summary tables were found.")
    write_json(args.output / "figure_manifest.json", dict(files=exported, source=str(args.input)))
    print(f"Exported {len(exported)} files to {args.output}")


if __name__ == "__main__":
    main()
