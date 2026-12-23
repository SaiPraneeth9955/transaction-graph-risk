# Sequential allocation and streaming inference

This extension preserves the original Elliptic classification experiment and uses its verified
graph-enhanced boosted-tree checkpoint. The original holdout was already examined before this
extension. Every new comparison on steps 35–49 is retrospective.

## Sequential review allocation

Each timestep is an episode. The entire current snapshot is visible at its close. Candidates are
visited in stable transaction order. The state includes the candidate's score bin, whether it ranks
within the current snapshot's budget, progress through the queue, remaining budget divided by remaining
candidates, and whether at least 5% of the current queue scores at least 0.1. Actions are skip or review.
Review consumes one unit of a hard cap of floor(5% × snapshot transactions). Unused units expire when
the episode ends. The agent receives label information only for reviewed rows. Rewards are +5 for
known illicit, −1 for known licit, −0.25 for unknown and zero for a skip. The unknown reward is an
assumed review cost and the class remains unknown.

The scorer for policy training uses one-pass logistic SGD on fixed transformed local features to make
prequential scores for steps 2–28. Step 1 warms the proxy. Each snapshot is scored before the proxy's
update on that snapshot's known labels. Validation and retrospective evaluation use the original tree's
uncalibrated score recovered by undoing its monotone calibration map. The threshold baseline converts
the original validation-selected calibrated threshold to that same score space. Training with a
prequential proxy and evaluating with a frozen tree creates a score-distribution mismatch. The rank
and queue features can still transfer, but there is no evidence that the learned policy generalized.

Tabular Q-learning applies Q(s,a) ← Q(s,a) + α[r + γ max Q(s′,a′) − Q(s,a)], with α = 0.08
and γ = 0.99. Next actions respect budget constraints. The terminal value is zero. Epsilon-greedy
exploration begins at 0.35 and decays by 0.025 per epoch to 0.075 over 12 epochs. During evaluation
the policy exploits the learned table, with ties favoring skip. The epoch is chosen by cumulative
reward on steps 29–34, with earliest-epoch tie breaking. Seeds are 17, 29 and 43.

| Retrospective policy | Mean reward | Known-illicit recall | Utilization | Mean false positives |
| --- | ---: | ---: | ---: | ---: |
| Q-learning | −154.0 | 0.49% | 16.50% | 57.3 |
| Uniform random | −1,149.5 | 5.05% | 100% | 792.3 |
| Fixed threshold | 1,915.75 | 48.11% | 90.26% | 79 |
| Greedy snapshot ranking | 2,502.75 | 59.93% | 100% | 83 |

All four policies share a cap of 3,369 reviews across 67,504 test transactions. The denominator for
recall is 1,083 known illicit cases. These budgets include unknown examples and differ from the
original labeled-only review-budget metric. Seed 43 skipped every candidate. On the other two
seeds Q-learning recovered eight known positives each. Negative rewards for review and proxy-to-tree
score transfer are plausible contributors. The experiment does not isolate them. Greedy ranking
uses only the closed snapshot and is the strongest observed baseline. The experiment does not
simulate real review delays, uncertainty in label acquisition, or future effects of intervention.

![Training and validation reward over episodes for three seeds](../evidence/plots/review-learning.png)

[Per-seed results and learning curves](../evidence/allocation.json)

## Streaming inference

The official archive is validated and converted into sorted snapshots. The producer emits rows in
timestep order, reconstructs incoming graph features from only the complete visible snapshot, and
puts contiguous batches into a bounded queue. This version rejects data with cross-snapshot edges.
The consumer validates batch shape, IDs and finite features, runs the saved tree and calibrator,
and commits each batch to a WAL SQLite database. The composite model-version and transaction key
makes repeated inserts idempotent. Recovery replays the input from the beginning and ignores
duplicates. An uncommitted batch can be retried. A fixture checks restart, duplicates, and an
invalid batch followed by a valid batch. An independent join found **exact score parity for all
67,504 persisted test predictions** against the original graph database.

| Workload | Rows | Rows/s | p50 / p95 / p99 ms | Peak RSS MiB | Max observed backlog | Errors |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Batch 32, burst | 24,738 | 8,048 | 14.3 / 17.0 / 22.6 | 245 | 2 batches | 0 |
| Batch 128, paced 4,000/s | 46,374 | 3,889 | 4.6 / 5.7 / 11.7 | 247 | 1 batch | 0 |
| Batch 256, full burst | 203,769 | 13,898 | 35.4 / 398.0 / 717.3 | 249 | 4 batches | 0 |
| Batch 256, paced 3,500/s | 203,769 | 3,480 | 5.7 / 13.3 / 32.5 | 250 | 1 batch | 0 |

Each latency sample runs from batch offer through durable commit, including producer blocking.
Rows inherit their batch's latency. The paced full replay sustained about 58.6 seconds. Throughput
includes graph snapshot preparation and SQLite commits. Archive loading is outside the timed workload.
Sampled RSS includes the preloaded dataset. The in-flight queue is bounded, while the offline source
and stored events scale with replay size. Measurements are one run per configuration on a Windows
laptop, with four inference threads and no external broker, remote serving, or distributed failover.
This is a local pipeline benchmark, not a production service-level measurement.

Monitoring compares fixed histograms of calibrated scores and standardized local feature 0 against
the pooled training steps. Population Stability Index sums (p−q) log(p/q) with a half-count per bin
to avoid division by zero. This is a descriptive shift statistic, without an alarm threshold or
independent-observation significance assumption. Score shift alone cannot distinguish prevalence,
feature or concept change. [Workload measurements and per-step histograms](../evidence/stream.json)

## Reproduce

Run the original acquisition and training commands first, or use the original verified checkpoint and
preprocessing artifacts. For fresh workload counts use a fresh local run directory containing the
original experiment artifacts and no preexisting stream databases. The following commands retain
all new evidence locally beneath the run directory and export the learning plot.

```powershell
python -m risk.stream
python -m risk.allocation
python -m scripts.replay_plots
python -m pytest -q
```

The Research workspace reads the measured replay JSON from the local run directory. It shows policy
comparisons, latency percentiles, resource measurements and per-step distribution monitoring.
Chrome verification exercised the existing investigation workflow and checked the new research
sections at desktop and mobile widths. The existing nine-test CPU suite passed, and axe reported
zero violations in the audited views. [Desktop](../evidence/replay-desktop.png) ·
[Mobile](../evidence/replay-mobile.png) · [Research demo excerpt](../evidence/replay-demo.mp4) ·
[Browser evidence](../evidence/replay-browser.json)
