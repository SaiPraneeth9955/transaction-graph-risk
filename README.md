# Transaction Graph Risk

A local research workstation for ranking and investigating illicit-transaction risk on the Elliptic Bitcoin graph. Select a transaction, follow directed money flow, compare calibrated scores, and ask a local Qwen model to select cited evidence for manual review.

**Measured on 16,670 labeled held-out transactions:** graph-enhanced boosted trees achieved **0.747 average precision, 0.920 ROC AUC, and 0.739 F1**. They recovered **64.2%** of known illicit transactions at a **5%** labeled review budget. At step 43, average precision fell to **0.039** and threshold recall fell to **zero**. This is historical research replay for human investigation.

![Research workspace with model comparison, calibration and temporal performance](evidence/research-desktop.png)

[Mobile screenshot](evidence/research-mobile.png) · [Research excerpt from the recorded demo](evidence/research-demo.mp4) · [Full research report](docs/research.md)

## Dataset and methodology

The [replay extension](docs/replay-extension.md) adds sequential review allocation and bounded
streaming inference to the Research workspace. On the previously examined test period, greedy
ranking recalled 59.9% of known illicit cases versus 0.49% for Q-learning. Full paced streaming
replayed all 203,769 transactions at 3,480 rows/s with 32.5 ms p99 enqueue-to-commit latency.
Both results come from local historical simulation.

The [official Elliptic release](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) contains 203,769 transactions and 234,355 directed money-flow edges. The checksum-verified acquisition command downloads the release from its publisher. The repository distributes aggregate findings and research-view media. The full recording contains transaction-level evidence and remains local alongside the archive and checkpoints. [Dataset card and license](docs/dataset-card.md)

Train on timesteps 1–28, select and calibrate on 29–34, and evaluate on 35–49. Models exclude timestep and publisher-supplied neighborhood aggregates from their inputs. The graph adds incoming neighbor features visible at timestep close. Unknown labels contribute context only. Same-timestep order and point-in-time availability of all original features cannot be verified.

| Model, seed 17 | Held-out AP | Held-out F1 |
| --- | ---: | ---: |
| Logistic regression | 0.205 | 0.322 |
| Boosted trees | 0.739 | 0.706 |
| Boosted trees + graph | 0.747 | 0.739 |
| MLP | 0.478 | 0.388 |
| GraphSAGE | 0.557 | 0.501 |

Step 43 exposes a failure under temporal shift. The experiment cannot establish its cause. The [release audit](docs/release-audit.md) records the tested split and information-flow assumptions.

## Quick start

Use Python 3.12 and a CPU installation of PyTorch. No API key, Docker, or cloud service is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m risk.data
python -m risk.train
python -m uvicorn risk.api:configured_app --factory --host 127.0.0.1 --port 8765
```

Open [the local investigation desk](http://127.0.0.1:8765/) and select a queue record. Change graph depth to view a bounded neighborhood. The relationship list supports keyboard selection. In the evidence assistant, choose a task and follow the record links. In Research, compare test metrics, calibration, and temporal performance.

For the local model workflow, start Ollama and ensure `qwen3:4b` is installed. The app can still show source evidence if Ollama is offline. [Ollama](https://ollama.com/library/qwen3:4b)

## Reproduce the evidence

```powershell
python -m scripts.benchmark --llm-cases 6
python -m scripts.audit
python -m scripts.plots
python -m pytest -q
ruff check risk scripts tests
python -m compileall -q risk scripts tests
cmd /c "node --input-type=module --check < web/app.js"
```

`runs/elliptic/` contains local checkpoints, a split manifest, per-run metrics, false-positive and false-negative examples, a local replay database, and frozen retrieval cases. The checked-in [metrics](evidence/metrics.json), [retrieval measurements](evidence/retrieval-metrics.json), and [plots](evidence/plots) are derived summaries. The repository excludes source rows, the SQLite database, case IDs, trained checkpoints and private interview notes.

## Architecture

```mermaid
flowchart LR
    A["Elliptic ZIP + SHA-256"] --> B["Validate, align and time-sort CSVs"]
    B --> C["Train-only preprocessing + causal adjacency"]
    C --> D["scikit-learn and PyTorch training"]
    D --> E["Validation checkpoint, calibrator and review threshold"]
    E --> F["Frozen labeled holdout metrics"]
    E --> G["Read-only SQLite historical replay"]
    G --> H["FastAPI bounded evidence queries"]
    H --> I["Investigation desk"]
    H --> J["Local Qwen evidence selection"]
    J --> K["Schema and citation validation"]
    K --> I
    F --> L["Research workspace"]
```

- [Research report](docs/research.md) covers the experiment, ablations, drift, errors, and retrieval results.
- [Dataset card](docs/dataset-card.md) and [model card](docs/model-card.md) document data lineage, replay assumptions, and limitations.
- [Engineering verification](docs/verification.md) records acceptance checks and remaining gaps.
- [PayPal internship alignment and résumé bullets](docs/paypal.md) maps the role to verified work.
