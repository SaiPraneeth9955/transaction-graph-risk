"""Offline sequential review allocation with snapshot-scoped budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from risk.data import ARCHIVE, load

SEEDS = (17, 29, 43)
CUTS = np.array([.002, .01, .05, .15, .4, .65, .805, .95, .99])


class ReviewEpisode:
    def __init__(self, scores, labels, budget):
        if len(scores) != len(labels) or not 0 <= budget <= len(scores):
            raise ValueError("Invalid episode")
        self._labels = labels
        self.n, self.budget = len(scores), budget
        self.left, self.index = budget, 0
        self.bins = np.searchsorted(CUTS, scores)
        self.queue = int(np.mean(scores >= .1) >= .05) if self.n else 0
        ordered = np.argsort(-scores, kind="stable")
        self.rank = np.empty(self.n, dtype=int)
        self.rank[ordered] = np.arange(self.n)

    def state(self):
        if self.index == self.n:
            return None
        remaining = self.n-self.index
        return (int(self.bins[self.index]), int(self.rank[self.index] < self.budget),
                min(3, 4*self.index//self.n),
                min(3, int(self.left / remaining / .025)), self.queue)

    def step(self, action):
        if self.state() is None or action not in (0, 1) or (action and not self.left):
            raise ValueError("Invalid review action")
        label = int(self._labels[self.index]) if action else None
        self.left -= action
        self.index += 1
        return (0 if label is None else 5 if label == 1 else -1 if label == 0 else -.25), label


def evaluate(days, rng, strategy, q=None, epsilon=0, learn=False, threshold=.805):
    reward = tp = fp = unknown = total = cap = 0
    for scores, labels in days:
        budget = int(.05*len(scores))
        total += int(np.sum(labels == 1))
        cap += budget
        episode = ReviewEpisode(scores, labels, budget)
        # Mark a uniform sample before traversing the visible snapshot.
        random = set(rng.choice(len(scores), budget, replace=False)) if strategy == "random" else set()
        while (state := episode.state()) is not None:
            i = episode.index
            action = 0
            if episode.left:
                if strategy == "q":
                    action = int(rng.integers(2)) if learn and rng.random() < epsilon else int(np.argmax(q[state]))
                elif strategy == "greedy":
                    action = int(episode.rank[i] < budget)
                elif strategy == "threshold":
                    action = int(scores[i] >= threshold)
                else:
                    action = int(i in random)
            value, label = episode.step(action)
            if learn:
                following = episode.state()
                future = 0 if following is None else max(q[following]) if episode.left else q[following][0]
                q[state][action] += .08*(value + .99*future - q[state][action])
            reward += value
            tp += label == 1
            fp += label == 0
            unknown += label == -1
    return {"reward": reward, "true_positives": tp, "false_positives": fp, "unknown_reviews": unknown,
            "budget": cap, "recall": tp/total if total else 0, "utilization": (tp+fp+unknown)/cap if cap else 0}


def main():
    import sqlite3
    from contextlib import closing

    from scipy.special import expit, logit
    from sklearn.linear_model import SGDClassifier
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/elliptic"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    data = load(args.archive)
    with closing(sqlite3.connect(args.run / "stream/workload-2.sqlite")) as db:
        records = dict(db.execute("SELECT tx, score FROM predictions"))
    metrics = json.loads((args.run / "metrics.json").read_text())
    frozen = next(m for m in metrics["models"] if m["key"] == metrics["selected_model"])
    cal = frozen["calibration"]
    threshold = expit((logit(frozen["threshold"])-cal["intercept"])/cal["slope"])
    proxy = SGDClassifier(loss="log_loss", alpha=.01, learning_rate="constant", eta0=.002, random_state=17)
    train_days, validation_days, test_days = [], [], []
    with threadpool_limits(limits=4):
        for step in range(1, 50):
            mask = data.time == step
            labels = data.labels[mask]
            if step <= 28:
                # Fixed transforms and predict before updating on the closed snapshot.
                local = np.nan_to_num(data.local[mask], nan=0, posinf=0, neginf=0)
                x = np.clip(np.sign(local)*np.log1p(np.abs(local)), -10, 10)
                if step > 1:
                    train_days.append((proxy.predict_proba(x)[:, 1], labels))
                labeled = labels >= 0
                if labeled.any():
                    proxy.partial_fit(x[labeled], labels[labeled], classes=[0, 1])
            else:
                p = np.array([records[i] for i in data.ids[mask]])
                raw = expit((logit(np.clip(p, 1e-9, 1-1e-9))-cal["intercept"])/cal["slope"])
                (validation_days if step <= 34 else test_days).append((raw, labels))
    results = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        q = np.zeros((10,2,4,4,2,2))
        best = None
        curve = []
        for epoch in range(12):
            train = evaluate(train_days, rng, "q", q, max(.05,.35-.025*epoch), True)
            val = evaluate(validation_days, rng, "q", q)
            curve.append({"epoch":epoch+1, "train_reward":train["reward"], "validation_reward":val["reward"]})
            if best is None or val["reward"] > best[0]:
                best = (val["reward"],epoch+1,q.copy())
        np.save(args.run / "stream" / f"q-{seed}.npy", best[2])
        comparisons = {p: evaluate(test_days, np.random.default_rng(seed), p, best[2], threshold=threshold)
                       for p in ["q","random","threshold","greedy"]}
        results.append({"seed":seed,"epoch":best[1],"curve":curve,"test":comparisons})
        print(seed, comparisons, flush=True)
    (args.run / "stream" / "allocation.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
