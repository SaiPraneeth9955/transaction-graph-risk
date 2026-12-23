import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(run, output):
    artifact = json.loads((run / "metrics.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    seed = artifact["seeds"][0]
    models = [model for model in artifact["models"] if model["seed"] == seed]
    selected = next(row for row in models if row["key"] == artifact["selected_model"])
    colors = ["#555896", "#7379ab", "#33356e", "#a16c32", "#827357", "#967983", "#677487"]

    fig, axis = plt.subplots(figsize=(8.7, 4.2), layout="constrained")
    names = [m["name"] for m in models]
    values = [m["test"]["ap"] for m in models]
    bars = axis.barh(names, values, color=colors)
    axis.bar_label(bars, fmt="%.3f", padding=5)
    axis.set(xlim=(0, 1), xlabel="Average precision", title=f"Held-out model comparison · seed {seed}")
    axis.invert_yaxis()
    fig.savefig(output / "model-comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for model, color in zip(models[1:5], colors[1:5]):
        bins = model["reliability"]
        axes[0].plot([point["mean_score"] for point in bins], [point["observed"] for point in bins],
                     marker="o", markersize=3, color=color, label=model["name"])
    axes[0].plot([0, 1], [0, 1], "--", color="#697389", linewidth=1)
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean calibrated score",
                ylabel="Observed illicit share", title="Reliability · 10 fixed-width bins")
    axes[0].legend(fontsize=8)
    rows = selected["chronology"]
    axes[1].plot([int(step) for step in rows], [row["ap"] for row in rows.values()],
                 color="#434486", marker="o", label="Average precision")
    axes[1].plot([int(step) for step in rows], [row["recall"] for row in rows.values()],
                 color="#a16c32", marker="s", label="Recall at fixed threshold")
    axes[1].axvline(43, color="#697389", linestyle=":", label="Step 43")
    axes[1].set(xlabel="Held-out timestep", ylim=(0, 1.03), title="Temporal replay · selected model")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "calibration-and-drift.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.7, 4.2), layout="constrained")
    for model, color in zip(models[3:], colors[3:]):
        curve = model["learning_curve"]
        axis.plot([point["epoch"] for point in curve], [point["validation_ap"] for point in curve],
                  color=color, label=model["name"])
    axis.set(xlabel="Epoch", ylabel="Validation average precision", title=f"Neural learning curves · seed {seed}")
    axis.legend(fontsize=8)
    fig.savefig(output / "learning-curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=Path, default=Path("runs/elliptic"))
    cli.add_argument("--output", type=Path, default=Path("evidence/plots"))
    args = cli.parse_args()
    main(args.run, args.output)
