# PayPal internship evidence

| Internship criterion | Project evidence |
| --- | --- |
| Python, SQL, structured data | Checksummed Elliptic archive, validated data alignment, directed sparse graph, SQLite replay queries and typed FastAPI contracts |
| Graph ML and knowledge graph | PyTorch GraphSAGE, edge removal control, graph-enhanced trees, transaction and flow retrieval, source provenance |
| LLM application and tool use | Bounded typed retrieval workflow, Ollama Qwen3 4B fact selection, validated citation keys and graceful fallback |
| Applied research and evaluation | Eleven runs, chronological holdout, three paired neural seeds, weighting and topology ablations, calibration and drift analysis |
| Reliability, latency and safety | Six local model answers, retrieval latency and token accounting, temporal cutoff checks, unsupported-output rejection and human review |
| Reinforcement learning | Offline Bellman updates, budget-constrained sequential decisions, three seeds, and retrospective comparison against random, threshold and greedy allocation |
| Real-time ML engineering | Local chronological streaming replay, bounded backpressure, versioned durable inference, restart tests, p50/p95/p99 measurements and distribution monitoring |
| Communication and delivery | Research report, model and dataset cards, browser-tested analyst workstation, screenshots and short demo |

The implementation uses one constrained local model and a deterministic retrieval workflow. Multi-agent orchestration, fine-tuning, semantic retrieval, and commercial model comparisons were outside the executed benchmark.

## Résumé bullets

- Implemented a budget-constrained Q-learning review simulator and three comparison policies across three seeds. Greedy ranking recovered 59.9% of known illicit cases versus 0.49% for Q-learning in retrospective replay.
- Replayed 203,769 transactions through bounded queues and versioned, idempotent SQLite scoring at 3,480 transactions/s with 32.5 ms p99 enqueue-to-commit latency on a laptop.

- Built a Python, PyTorch, and SQLite risk research pipeline for 203,769 Bitcoin transactions and 234,355 directed money-flow edges, with chronological validation and leakage checks.
- Ran 11 model configurations and ablations. Graph-enhanced boosted trees achieved 0.747 held-out AP and 0.920 ROC AUC on 16,670 labeled transactions.
- Benchmarked a local Qwen3 4B investigation workflow. Neighborhood retrieval increased Recall@5 from 0.740 to 1.000 on 16 frozen questions, and citations resolved for all 24 facts in six model responses.
- Built a FastAPI investigation workstation with directed graph navigation, calibrated risk scores, source-linked evidence, and a research view for model and temporal comparisons.
