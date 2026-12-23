import argparse
import copy
import hashlib
import json
import math
import platform
import sqlite3
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import psutil
import torch
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from torch import nn

from risk.data import ARCHIVE, TRAIN_END, VALID_END, adjacency, load, manifest, transforms

SEEDS = (17, 29, 43)
WIDTH = 48
MODEL_NAMES = {
    "logistic": "Logistic regression", "boost": "Boosted trees", "boost_graph": "Boosted trees + graph",
    "mlp": "MLP", "sage": "GraphSAGE", "mlp_unweighted": "MLP without weighting",
    "sage_no_edges": "GraphSAGE without edges",
}


class RiskNet(nn.Module):
    def __init__(self, features, graph=False):
        super().__init__()
        self.graph = graph
        self.input = nn.Linear(features * (2 if graph else 1), WIDTH)
        self.output = nn.Linear(WIDTH * (2 if graph else 1), 1)
        self.dropout = nn.Dropout(0.15)

    def forward(self, x, topology=None):
        if self.graph:
            neighbors, sparse = topology
            x = torch.cat((x, neighbors), dim=1)
        hidden = self.dropout(self.input(x).relu())
        if self.graph:
            hidden = torch.cat((hidden, sparse @ hidden), dim=1)
        return self.output(hidden).flatten()


def tensors(x, graph=None):
    if graph is None:
        return (torch.from_numpy(x),)
    sparse = torch.sparse_csr_tensor(graph.indptr.astype(np.int64), graph.indices.astype(np.int64),
                                     graph.data, size=graph.shape)
    return torch.from_numpy(x), (torch.from_numpy(graph @ x), sparse)


def probabilities(model, arguments, index=None):
    model.eval()
    with torch.no_grad():
        logits = model(*arguments)
        if index is not None:
            logits = logits[index]
        return logits.sigmoid().numpy()


def neural(name, seed, x, graph, dataset, train, valid, epochs):
    torch.manual_seed(seed)
    use_graph = name.startswith("sage")
    use_weights = name != "mlp_unweighted"
    model = RiskNet(x.shape[1], use_graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0005)
    labels = torch.from_numpy(dataset.labels[train].astype(np.float32))
    weight = float((labels == 0).sum() / (labels == 1).sum()) if use_weights else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    if use_graph:
        if name == "sage_no_edges":
            graph = graph.copy()
            graph.data[:] = 0
            graph.eliminate_zeros()
        train_size = int((dataset.time <= TRAIN_END).sum())
        val_size = int((dataset.time <= VALID_END).sum())
        fit_input = tensors(x[:train_size], graph[:train_size, :train_size])
        val_input = tensors(x[:val_size], graph[:val_size, :val_size])
        train_index, val_index = train, valid
    else:
        fit_input, val_input = tensors(x[train]), tensors(x[valid])
        train_index, val_index = slice(None), slice(None)
    best, best_ap, best_epoch = None, -1, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(*fit_input)[train_index], labels)
        loss.backward()
        optimizer.step()
        ap = average_precision_score(dataset.labels[valid], probabilities(model, val_input, val_index))
        history.append({"epoch": epoch, "loss": loss.item(), "validation_ap": ap})
        if ap > best_ap + 1e-5:
            best, best_ap, best_epoch = copy.deepcopy(model.state_dict()), ap, epoch
        if epoch - best_epoch >= 12:
            break
    model.load_state_dict(best)
    settings = {"optimizer": "AdamW", "learning_rate": 0.004, "weight_decay": 0.0005,
                "hidden_width": WIDTH, "dropout": 0.15, "positive_weight": weight,
                "selected_epoch": best_epoch, "max_epochs": epochs, "patience": 12,
                "parameter_count": sum(p.numel() for p in model.parameters())}
    return model, graph if use_graph else None, history, settings


def scores(y, p, threshold):
    binary = p >= threshold
    both_classes = len(np.unique(y)) == 2
    order = np.argsort(-p, kind="stable")
    budgets = {}
    for share in (0.01, 0.05, 0.10):
        selected = order[:math.ceil(share * len(y))]
        budgets[str(share)] = float(y[selected].sum() / y.sum()) if y.sum() else None
    return {
        "ap": float(average_precision_score(y, p)) if both_classes else None,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
        "precision": float(precision_score(y, binary, zero_division=0)),
        "recall": float(recall_score(y, binary, zero_division=0)),
        "f1": float(f1_score(y, binary, zero_division=0)),
        "brier": float(brier_score_loss(y, p)), "review_rate": float(binary.mean()),
        "confusion": confusion_matrix(y, binary, labels=[0, 1]).tolist(),
        "recall_at_budget": budgets, "n": len(y), "positives": int(y.sum()),
    }


def calibration(raw, labels):
    def design(p):
        return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)

    calibrator = LogisticRegression().fit(design(raw), labels)
    slope, intercept = float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0])
    calibrated = apply_calibration(raw, slope, intercept)
    precision, recall, cuts = precision_recall_curve(labels, calibrated)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(cuts[np.flatnonzero(f1 == f1.max())[-1]])
    return slope, intercept, threshold


def apply_calibration(p, slope, intercept):
    return expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) * slope + intercept)


def reliability(y, p):
    bins = np.minimum((p * 10).astype(int), 9)
    return [{"mean_score": float(p[bins == i].mean()), "observed": float(y[bins == i].mean()),
             "count": int((bins == i).sum())} for i in np.unique(bins)]


def block_interval(labels, probabilities_, times, boundaries, seed=2026):
    groups = [np.flatnonzero((times >= lo) & (times <= hi)) for lo, hi in boundaries]
    rng = np.random.default_rng(seed)
    values = []
    for sample in rng.integers(len(groups), size=(300, len(groups))):
        indices = np.concatenate([groups[i] for i in sample])
        if len(np.unique(labels[indices])) == 2:
            values.append(average_precision_score(labels[indices], probabilities_[indices]))
    return np.quantile(values, [0.025, 0.975]).tolist() if values else None


def persist_database(output, dataset, p, key, threshold, model_version, degree):
    stage = output / "graph.pending"
    live = output / "graph.sqlite"
    stage.unlink(missing_ok=True)
    with closing(sqlite3.connect(stage)) as db, db:
        db.executescript("""
            CREATE TABLE transaction_node (
              tx INTEGER PRIMARY KEY, step INTEGER NOT NULL, score REAL,
              review INTEGER, incoming INTEGER NOT NULL, model_version TEXT, provenance TEXT NOT NULL
            );
            CREATE TABLE money_flow (
              source INTEGER NOT NULL, target INTEGER NOT NULL, PRIMARY KEY(source, target)
            ) WITHOUT ROWID;
            CREATE INDEX flow_target ON money_flow(target, source);
            CREATE INDEX review_queue ON transaction_node(review, score DESC, tx);
            CREATE INDEX node_step ON transaction_node(step);
            CREATE TABLE model_run (
              version TEXT PRIMARY KEY, experiment TEXT NOT NULL, threshold REAL NOT NULL
            );
        """)
        db.executemany("INSERT INTO transaction_node VALUES (?,?,?,?,?,?,?)", (
            (int(tx), int(step), float(value) if step > VALID_END else None,
             int(value >= threshold) if step > VALID_END else None, int(incoming),
             model_version if step > VALID_END else None, "Elliptic / transaction features")
            for tx, step, value, incoming in zip(dataset.ids, dataset.time, p, degree)
        ))
        db.executemany("INSERT INTO money_flow VALUES (?,?)", (
            (int(dataset.ids[src]), int(dataset.ids[dst])) for src, dst in dataset.edges
            if dataset.time[src] <= dataset.time[dst]
        ))
        db.execute("INSERT INTO model_run VALUES (?,?,?)", (model_version, key, threshold))
    stage.replace(live)


def hardware_memory():
    info = psutil.Process().memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def run(archive, output, epochs, seeds):
    torch.set_num_threads(4)
    dataset = load(archive)
    summary = manifest(dataset)
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    (output / "split.json").write_text(json.dumps(summary, indent=2))
    train = dataset.labeled(1, TRAIN_END)
    valid = dataset.labeled(TRAIN_END + 1, VALID_END)
    test = dataset.labeled(VALID_END + 1, 49)
    x, means, stdev = transforms(dataset)
    graph, degree = adjacency(dataset)
    # Incoming mean of standardized local features plus incoming edge count.
    extended = np.column_stack((x, graph @ x, np.log1p(degree).astype(np.float32)))
    np.savez(output / "preprocessing.npz", means=means, stdev=stdev)
    weights = compute_sample_weight("balanced", dataset.labels[train])
    experiments = [(name, seeds[0]) for name in ("logistic", "boost", "boost_graph")]
    experiments += [(name, seed) for name in ("mlp", "sage") for seed in seeds]
    experiments += [(name, seeds[0]) for name in ("mlp_unweighted", "sage_no_edges")]
    results, replay_candidates = [], []
    for name, seed in experiments:
        started = perf_counter()
        key = f"{name}-{seed}"
        history = []
        if name in {"logistic", "boost", "boost_graph"}:
            features = extended if name == "boost_graph" else x
            model = (LogisticRegression(max_iter=600, random_state=seed) if name == "logistic" else
                     HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=24,
                                                    learning_rate=0.10, early_stopping=False,
                                                    random_state=seed))
            model.fit(features[train], dataset.labels[train], sample_weight=weights)
            fit_seconds = perf_counter() - started
            settings = model.get_params()
            checkpoint = output / "checkpoints" / f"{key}.joblib"
            joblib.dump(model, checkpoint)
            reloaded = joblib.load(checkpoint)
            predict = reloaded.predict_proba
            inference = lambda: predict(features)[:, 1]  # noqa: E731
            np.testing.assert_allclose(predict(features[valid]), model.predict_proba(features[valid]))
        else:
            model, model_graph, history, settings = neural(
                name, seed, x, graph, dataset, train, valid, epochs
            )
            fit_seconds = perf_counter() - started
            checkpoint = output / "checkpoints" / f"{key}.pt"
            torch.save(model.state_dict(), checkpoint)
            reloaded = RiskNet(x.shape[1], model.graph)
            reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
            inference_input = tensors(x, model_graph)
            np.testing.assert_allclose(probabilities(model, inference_input),
                                       probabilities(reloaded, inference_input))
            inference = lambda: probabilities(reloaded, inference_input)  # noqa: E731
        latencies = []
        for _ in range(3):
            tick = perf_counter()
            raw = inference()
            latencies.append((perf_counter() - tick) * 1000)
        slope, intercept, threshold = calibration(raw[valid], dataset.labels[valid])
        p = apply_calibration(raw, slope, intercept)
        y, test_p = dataset.labels[test], p[test]
        validation = scores(dataset.labels[valid], p[valid], threshold)
        row = {
            "key": key, "model": name, "name": MODEL_NAMES[name], "seed": seed,
            "fit_seconds": fit_seconds, "batch_ms_median": float(np.median(latencies)),
            "batch_nodes": len(p), "process_peak_ram_bytes": hardware_memory(),
            "validation": validation, "test": scores(y, test_p, threshold),
            "test_brier_uncalibrated": float(brier_score_loss(y, raw[test])),
            "test_ap_block_interval": block_interval(y, test_p, dataset.time[test],
                                                      [(i, i + 2) for i in range(35, 50, 3)]),
            "threshold": threshold, "calibration": {"slope": slope, "intercept": intercept},
            "reliability": reliability(y, test_p), "learning_curve": history, "settings": settings,
            "chronology": {str(step): scores(dataset.labels[idx], p[idx], threshold)
                           for step in range(35, 50) if len(idx := dataset.labeled(step, step))},
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        results.append(row)
        if name in {"logistic", "boost", "boost_graph", "mlp", "sage"} and seed == seeds[0]:
            replay_candidates.append((row, p.copy()))
        print(f"{key:19s} validation AP={validation['ap']:.4f} fit={fit_seconds:.2f}s", flush=True)
    winner, p = max(replay_candidates, key=lambda candidate: candidate[0]["validation"]["ap"])
    model_version = f'{winner["key"]}:{winner["checkpoint_sha256"]}'
    persist_database(output, dataset, p, winner["key"], winner["threshold"], model_version, degree)
    # Detailed labels are kept in an offline evaluation artifact, never served as case evidence.
    mistakes = {}
    for label, flag, kind, reverse in ((0, True, "false_positives", True),
                                       (1, False, "false_negatives", False)):
        indices = test[(dataset.labels[test] == label) & ((p[test] >= winner["threshold"]) == flag)]
        ordered = sorted(indices, key=lambda i: p[i], reverse=reverse)[:8]
        mistakes[kind] = [{"tx": int(dataset.ids[i]), "step": int(dataset.time[i]),
                           "score": float(p[i]), "retrospective_label": label} for i in ordered]
    (output / "errors.json").write_text(json.dumps(mistakes, indent=2))
    artifact = {
        "dataset": "Elliptic Bitcoin transactions", "split": summary, "seeds": list(seeds),
        "selected_model": winner["key"], "model_version": model_version, "epochs": epochs,
        "runtime": {"python": platform.python_version(), "platform": platform.system(),
                    "processor": platform.processor(), "device": "CPU", "threads": 4,
                    "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                                         "torch", "psutil")}},
        "models": results,
    }
    stage = output / "metrics.pending"
    stage.write_text(json.dumps(artifact, indent=2, allow_nan=False))
    stage.replace(output / "metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("runs/elliptic"))
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.archive, args.output, args.epochs, args.seeds)
