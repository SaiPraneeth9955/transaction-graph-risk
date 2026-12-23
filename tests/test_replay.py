import sqlite3
from contextlib import closing

import numpy as np
import pytest

from risk.allocation import ReviewEpisode, evaluate
from risk.stream import replay


class FixtureScorer:
    version = "fixture"

    def score(self, features):
        return features[:, 0]


def test_budget_and_hidden_labels():
    first = ReviewEpisode(np.array([.4,.7]), [0,1], 1)
    other = ReviewEpisode(np.array([.4,.7]), [1,0], 1)
    assert first.state() == other.state()
    assert first.step(0) == other.step(0) == (0,None)
    assert first.step(1) == (5,1)
    assert first.state() is None
    with pytest.raises(ValueError):
        first.step(1)


def test_equal_budget_baselines():
    p = np.linspace(0,1,100)
    labeled = (p > .94).astype(int)
    result = evaluate([(p,labeled)], np.random.default_rng(17), "greedy")
    assert result["budget"] == result["true_positives"] == 5
    assert result["reward"] == 25


def test_restart_idempotency_and_invalid_batch(tmp_path):
    path = tmp_path / "replay.sqlite"
    first = (1,np.array([1,2]),np.full((2,187),.5))
    invalid = (2,np.array([3]),np.full((1,187),np.nan))
    second = (2,np.array([4]),np.full((1,187),.7))
    scorer = FixtureScorer()
    initial = replay(iter([first]), scorer, path, capacity=1)
    resumed = replay(iter([first,invalid,second]), scorer, path, capacity=1)
    assert initial["persisted"] == 2
    assert resumed["duplicate"] == 2 and resumed["persisted"] == 1
    assert resumed["failure_count"] == 1 and resumed["backlog_max_batches"] <= 1
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT tx FROM predictions ORDER BY tx").fetchall() == [(1,),(2,),(4,)]
