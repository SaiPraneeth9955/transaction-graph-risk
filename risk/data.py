import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

URL = "https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set"
SHA256 = "70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717"
ARCHIVE = Path("data/elliptic.zip")
TRAIN_END = 28
VALID_END = 34
LOCAL_NUMERIC = 93


@dataclass
class Transactions:
    ids: np.ndarray
    time: np.ndarray
    local: np.ndarray
    labels: np.ndarray
    edges: np.ndarray

    def labeled(self, start, end):
        return np.flatnonzero((self.time >= start) & (self.time <= end) & (self.labels >= 0))


def acquire(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path)
        return
    stage = path.with_suffix(".partial")
    with urllib.request.urlopen(URL, timeout=120) as source, stage.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    verify(stage)
    stage.replace(path)


def verify(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Elliptic archive checksum mismatch: {digest}")


def load(path):
    verify(path)
    with zipfile.ZipFile(path) as archive:
        prefix = "elliptic_bitcoin_dataset/elliptic_txs_"
        with archive.open(prefix + "features.csv") as source:
            frame = pd.read_csv(source, header=None, dtype={i: np.float32 for i in range(2, 95)},
                                usecols=list(range(95)))
        with archive.open(prefix + "classes.csv") as source:
            classes = pd.read_csv(source, dtype={"class": str})
        with archive.open(prefix + "edgelist.csv") as source:
            edge_frame = pd.read_csv(source)
    return assemble(frame, classes, edge_frame)


def assemble(frame, classes, edge_frame):
    if list(classes.columns) != ["txId", "class"] or list(edge_frame.columns) != ["txId1", "txId2"]:
        raise ValueError("Unexpected classes or edge schema")
    if frame.shape[1] != 2 + LOCAL_NUMERIC:
        raise ValueError("Unexpected local feature width")
    if frame[0].duplicated().any() or classes.txId.duplicated().any():
        raise ValueError("Transaction IDs must be unique")
    if set(frame[0]) != set(classes.txId) or not classes["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Label IDs or values do not match the transaction schema")
    if not frame[1].isin(range(1, 50)).all():
        raise ValueError("Unexpected timestep values")
    frame = frame.sort_values([1, 0])
    ids = frame[0].to_numpy(dtype=np.int64)
    time = frame[1].to_numpy(dtype=np.int16)
    codes = classes.set_index("txId")["class"].reindex(ids).map({"1": 1, "2": 0, "unknown": -1})
    index = pd.Index(ids)
    edges = np.column_stack([index.get_indexer(edge_frame[column]) for column in edge_frame])
    if (edges < 0).any() or edge_frame.duplicated().any():
        raise ValueError("Graph edges must be unique and resolve to transactions")
    return Transactions(ids, time, frame.iloc[:, 2:].to_numpy(dtype=np.float32),
                        codes.to_numpy(dtype=np.int8), edges)


def adjacency(dataset):
    # Row = receiver, column = sender. Later senders can never contribute.
    src, dst = dataset.edges.T
    visible = dataset.time[src] <= dataset.time[dst]
    src, dst = src[visible], dst[visible]
    degree = np.bincount(dst, minlength=len(dataset.ids))
    weights = (1 / degree[dst]).astype(np.float32)
    return csr_matrix((weights, (dst, src)), shape=(len(degree), len(degree))), degree


def transforms(dataset):
    local = dataset.local.copy()
    local[~np.isfinite(local)] = np.nan
    fit = local[dataset.time <= TRAIN_END]
    means = np.nanmean(fit, axis=0)
    stdev = np.nanstd(fit, axis=0)
    means = np.nan_to_num(means)
    stdev = np.where(np.isfinite(stdev) & (stdev > 1e-6), stdev, 1)
    local = np.where(np.isnan(local), means, local)
    return np.clip((local - means) / stdev, -25, 25), means, stdev


def manifest(dataset):
    def stats(mask):
        return {"nodes": int(mask.sum()), "licit": int((mask & (dataset.labels == 0)).sum()),
                "illicit": int((mask & (dataset.labels == 1)).sum()),
                "unknown": int((mask & (dataset.labels == -1)).sum()),
                "ids_sha256": hashlib.sha256(dataset.ids[mask].astype("<i8").tobytes()).hexdigest()}

    src, dst = dataset.edges.T
    return {
        "source": URL, "source_sha256": SHA256,
        "train": stats(dataset.time <= TRAIN_END),
        "validation": stats((dataset.time > TRAIN_END) & (dataset.time <= VALID_END)),
        "test": stats(dataset.time > VALID_END),
        "timesteps": {str(step): stats(dataset.time == step) for step in range(1, 50)},
        "edges": len(src), "same_timestep_edges": int((dataset.time[src] == dataset.time[dst]).sum()),
        "discarded_future_sender_edges": int((dataset.time[src] > dataset.time[dst]).sum()),
        "missing_or_nonfinite_local_values": int((~np.isfinite(dataset.local)).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    acquire(args.archive)
    print(json.dumps(manifest(load(args.archive)), indent=2))
