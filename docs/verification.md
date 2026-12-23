# Engineering verification

## Evidence map

| Requirement | Check and evidence |
| --- | --- |
| Real data and ingestion | Kaggle ZIP digest, Arrow-free Pandas ingestion, strict class and edge validation, 203,769 nodes, 234,355 edges, and stable split hashes in [metrics.json](../evidence/metrics.json) |
| Temporal leakage controls | Unit test perturbs future features and checks unchanged historical logits. The raw-data audit verifies edge visibility and checks the replay table schema for label exclusion. |
| Models and evaluation | Eleven fits completed. Every checkpoint was loaded and compared with its in-memory model. Validation checkpoint, calibrator, threshold, holdout confusion, metrics and curves are preserved. |
| Independent numerical check | `python -m scripts.audit` recomputes selected-model AP, Brier, and the confusion matrix from SQLite predictions joined to original CSV labels. It verifies all 16 frozen retrieval cases against original edge CSV records. |
| End-to-end data and API | Fixture tests cover schema rejection, unknown labels, time cutoffs, train-only scaling, checkpoint reload, metric values, graph lookup, statistics, citations and controlled arguments. The live browser exercised the queue, lookup, two-hop graph, keyboard relationship selection, Qwen response, citation, and research view. |
| Safety | Invalid IDs and unrecognized output fields fail validation. Model inference uses a closed intent list, a fixed local URL, a one-request slot and timeout. Only server-generated evidence goes to the model. The browser renders text via DOM APIs and serves a same-origin CSP. |
| Reproducibility | Native Python 3.12.14 environment, four CPU threads, direct pins, local saved preprocessing and checkpoints, dated browser and metric evidence, and a fixture-based GitHub Actions workflow. |

## Verification commands

```powershell
python -m pytest -q
ruff check risk scripts tests
python -m compileall -q risk scripts tests
cmd /c "node --input-type=module --check < web/app.js"
node --check scripts/browser.mjs
python -m scripts.audit
```

The frontend serves standards-based JavaScript and CSS directly and has no bundler step. [Browser harness](../scripts/browser.mjs) uses the installed Playwright 1.65.2 and axe integration from a caller-specified tooling directory. Set `RISK_FRONTEND_TOOLING`, then run `node scripts/browser.mjs` in the project environment. For optional demo recording, set `RISK_RECORD_DEMO=1` and set `RISK_FFMPEG` to the installed FFmpeg executable. Outputs are under the ignored `runs/browser/` directory.

## Scope and limitations

The server binds to loopback and protects evidence POSTs from cross-origin use. It has no user accounts, access control for multi-user deployment, transaction settlement integration, or real-time event ingestion. Prompt injection tests cover invalid typed inputs and hostile or unsupported model payloads. The live benchmark measures only constrained fact selection. No GPU load test or system-wide security audit was performed.

Browser acceptance covers Chrome visual inspection at 1440 and 390 CSS pixels, native keyboard navigation, a text equivalent for graph relationship selection, reduced motion, and axe on investigation and research. Screen-reader speech, other browser engines, and device lab coverage remain untested. The local CPU profile and page-ready measurements are smoke evidence with no generalized performance claim.

The initial accessibility scan found an invalid accessible-name attribute on the graph container. The revision uses a named group and keeps the SVG hidden from the accessibility tree, with native relationship controls as its equivalent. The workstation uses immediate state changes and no animation. Source-record screenshots and the local demo are intentionally kept outside Git.

The final Chrome 159 run reported **zero axe violations** across desktop investigation, mobile investigation, and desktop research. Keyboard activation restored the selected queue row's focus, relationship selection updated the inspector, the citation returned HTTP 200, and the 390-pixel document fit the viewport. Six fixture tests passed. Python compilation, Ruff, and both JavaScript syntax checks passed. GitHub Actions is configured for the fixture suite and was verified locally.

Five unthrottled desktop navigations in the same browser context showed load events at **44–67 ms** and an inspectable record at **173–902 ms**, including automation polling. The first navigation was slower. The `bytes` field measures only the document transfer and subsequent navigations reused its cache. The local recording is a **20.2 s, 1440 × 900 H.264 MP4** showing queue filtering, two-hop investigation, actual local Qwen evidence, and the research comparison. [Browser measurements](../evidence/browser-report.json)
