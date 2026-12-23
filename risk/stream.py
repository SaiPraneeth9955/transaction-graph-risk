"""Chronological, close-of-timestep replay with a durable scoring sink."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from queue import Queue
from threading import Thread
from time import perf_counter, sleep

import joblib
import numpy as np
import psutil
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from risk.data import ARCHIVE, adjacency, load


class Scorer:
    def __init__(self, run):
        metrics = json.loads((run / "metrics.json").read_text())
        self.version = metrics["model_version"]
        row = next(m for m in metrics["models"] if m["key"] == metrics["selected_model"])
        if row["model"] != "boost_graph":
            raise ValueError("Replay requires the verified graph-enhanced tree model")
        self.row = row
        checkpoint = run / "checkpoints" / (row["key"] + ".joblib")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
            raise ValueError("Checkpoint digest mismatch")
        self.model = joblib.load(checkpoint)
        with np.load(run / "preprocessing.npz") as data:
            self.mean, self.std = data["means"], data["stdev"]

    def score(self, features):
        p = self.model.predict_proba(features)[:, 1]
        c = self.row["calibration"]
        return expit(c["slope"] * logit(np.clip(p, 1e-6, 1-1e-6)) + c["intercept"])


def snapshots(data, scorer):
    graph, degree = adjacency(data)
    src, dst = data.edges.T
    if np.any(data.time[src] != data.time[dst]):
        raise ValueError("Snapshot replay only supports within-step edges")
    for step in np.unique(data.time):
        lo, hi = np.searchsorted(data.time, [step, step+1])
        x = data.local[lo:hi]
        x = np.clip((np.where(np.isfinite(x), x, scorer.mean) - scorer.mean) / scorer.std, -25, 25)
        features = np.column_stack((x, graph[lo:hi, lo:hi] @ x,
                                    np.log1p(degree[lo:hi]).astype(np.float32)))
        yield int(step), data.ids[lo:hi], features


def store(db, scorer, step, ids, features):
    if (not 1 <= step <= 49 or features.shape != (len(ids), 187)
            or not np.isfinite(features).all() or np.any(ids <= 0)):
        raise ValueError("Invalid inference batch")
    scores = scorer.score(features)
    before = db.total_changes
    with db:
        db.executemany("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?)",
                       ((scorer.version, int(tx), step, float(score)) for tx, score in zip(ids, scores)))
    return db.total_changes - before, scores


def replay(source, scorer, path, batch=256, capacity=4, rate=0):
    if min(batch, capacity) < 1 or rate < 0:
        raise ValueError("Invalid replay limits")
    queue = Queue(capacity)
    errors, backlog, waiting = [], [], []
    process = psutil.Process()
    started = perf_counter()

    def produce():
        try:
            for step, ids, features in source:
                for offset in range(0, len(ids), batch):
                    if rate:
                        delay = rate_clock[0] - perf_counter()
                        if delay > 0:
                            sleep(delay)
                    tx = ids[offset:offset+batch]
                    tick = perf_counter()
                    queue.put((step, tx, features[offset:offset+batch], tick))
                    waiting.append(perf_counter()-tick)
                    backlog.append(queue.qsize())
                    rate_clock[0] = tick + len(tx)/rate if rate else tick
        except Exception as exc:
            errors.append(type(exc).__name__)
        finally:
            queue.put(None)

    rate_clock = [started]
    latency, counts = [], {}
    seen = committed = 0
    peak = process.memory_info().rss
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS predictions(version TEXT, tx INTEGER, step INTEGER, "
                   "score REAL, PRIMARY KEY(version,tx)) WITHOUT ROWID")
        worker = Thread(target=produce)
        worker.start()
        while (item := queue.get()) is not None:
            step, ids, features, offered = item
            try:
                inserted, p = store(db, scorer, step, ids, features)
                committed += inserted
                seen += len(ids)
                elapsed = 1000*(perf_counter()-offered)
                latency.append((elapsed, len(ids)))
                # Fixed bins for score and standardized local feature 0.
                hist = counts.setdefault(step, np.zeros((2, 10), dtype=np.int64))
                hist[0] += np.histogram(p, bins=np.linspace(0, 1, 11))[0]
                hist[1] += np.histogram(features[:, 0], bins=[-26,-4,-3,-2,-1,0,1,2,3,4,26])[0]
            except (ValueError, sqlite3.Error, RuntimeError) as exc:
                errors.append(type(exc).__name__)
            peak = max(peak, process.memory_info().rss)
        worker.join()

    expanded = np.repeat([x[0] for x in latency], [x[1] for x in latency]) if latency else []
    seconds = perf_counter()-started
    reference = sum((v for k, v in counts.items() if k <= 28), np.zeros((2, 10)))

    def psi(hist):
        a, b = reference + .5, hist + .5
        a, b = a/a.sum(axis=1, keepdims=True), b/b.sum(axis=1, keepdims=True)
        return ((b-a)*np.log(b/a)).sum(axis=1).tolist()

    return {"version": scorer.version, "attempted_success": seen, "persisted": committed,
            "duplicate": seen-committed, "failure_count": len(errors), "error_types": errors,
            "batch_size": batch, "capacity_batches": capacity, "rate_target": rate,
            "seconds": seconds, "throughput": seen/seconds, "peak_rss_bytes": peak,
            "latency_ms_p50_p95_p99": np.percentile(expanded, [50,95,99]).tolist() if seen else [],
            "backlog_max_batches": max(backlog, default=0), "enqueue_seconds": sum(waiting),
            "monitoring": {k: {"counts": v.tolist(), "psi_score_feature0": psi(v)}
                           for k,v in counts.items()} if reference.sum() else {}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/elliptic"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    out = args.run / "stream"
    out.mkdir(exist_ok=True)
    data, scorer = load(args.archive), Scorer(args.run)
    cases = [(32, 2, 0, 4), (128, 4, 4000, 8), (256, 4, 0, 49), (256, 4, 3500, 49)]
    report = []
    with threadpool_limits(limits=4):
        for idx,(batch, capacity, rate, end) in enumerate(cases):
            source = (row for row in snapshots(data, scorer) if row[0] <= end)
            result = replay(source, scorer, out / f"workload-{idx}.sqlite", batch, capacity, rate)
            report.append(result)
            print(idx, {k:v for k,v in result.items() if k != "monitoring"}, flush=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
