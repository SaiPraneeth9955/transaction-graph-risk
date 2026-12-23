import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    stream = Path("runs/elliptic/stream")
    out = Path("evidence/plots")
    out.mkdir(parents=True, exist_ok=True)
    allocation = json.loads((stream / "allocation.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(11,4), layout="constrained")
    for run in allocation:
        rows = run["curve"]
        for axis, key in zip(axes, ["train_reward", "validation_reward"]):
            axis.plot([r["epoch"] for r in rows], [r[key] for r in rows], marker=".",
                      label=f'Seed {run["seed"]}')
            axis.set(xlabel="Epoch", ylabel="Cumulative reward",
                     title=key.replace("_"," ").capitalize())
            axis.legend()
    figure.savefig(out / "review-learning.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
