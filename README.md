# Transaction Graph Risk

A local research workstation for ranking and investigating illicit-transaction risk on the Elliptic Bitcoin graph. Select a transaction, follow directed money flow, compare calibrated scores, and ask a local Qwen model to select cited evidence for manual review.

**Measured on 16,670 labeled held-out transactions:** graph-enhanced boosted trees achieved **0.747 average precision, 0.920 ROC AUC, and 0.739 F1**. They recovered **64.2%** of known illicit transactions at a **5%** labeled review budget. At step 43, average precision fell to **0.039** and threshold recall fell to **zero**. This is historical research replay for human investigation.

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
