# Transaction classification and graph-grounded investigation

## Questions and prior work

The study asks whether explicit incoming money-flow structure improves ranking over local features, whether learning a neighborhood representation helps over an MLP, whether weighting improves minority detection, and whether a validated operating point transfers across test timesteps. Average precision (AP, the step-integral precision–recall summary) is the primary ranking outcome.

Weber et al. compared LR, RF, MLP and GCN with a 34/15-step temporal split. Their all-feature Random Forest beat their GCN variants in illicit-class F1, and they reported a performance collapse after a dark-market shutdown around step 43. This is a bounded adaptation. It retains the final 15 steps, reserves steps 29–34 for validation, replaces RF with histogram boosting and GCN with incoming-only mean GraphSAGE, excludes the publisher's supplied neighborhood aggregates, and drops timestep as a classifier input. The tasks are comparable in spirit, with different models, data use and operating-point selection. [Elliptic study, §§2–4](https://arxiv.org/html/1908.02591)

GraphSAGE learns an inductive aggregation function. This implementation uses two self-plus-incoming mean layers and an all-neighbor sparse computation within each permitted snapshot. Elliptic2 instead treats connected subgraphs as prediction targets. PayPal's blog motivates connected evidence for account-takeover investigations in a different domain. [Hamilton et al.](https://arxiv.org/abs/1706.02216) · [Bellei et al.](https://arxiv.org/html/2404.19109) · [PayPal engineering](https://developer.paypal.com/community/blog/graph-usage-in-combating-ato-fraud-risk/)

## Protocol

Fit preprocessing using timesteps 1–28, including unlabeled feature rows. Use labeled training rows for supervised objectives. Compute receiver-degree-normalized incoming adjacency after dropping any sender later than its receiver. The training graph is sliced to steps 1–28 and validation to steps 1–34. Full replay inference uses the same causal edges. Across both message passes, features can reach a node only through chains of nondecreasing timesteps. Same-timestep visibility is a batch assumption. Labels never enter the adjacency, features or replay store.

Train single-seed tabular baselines with balanced sample weights. Train MLP and GraphSAGE on seeds 17, 29 and 43, using AdamW (0.004 learning rate, 0.0005 decay), width 48, dropout 0.15, at most 70 epochs, and validation AP selection with patience 12. The graph-shape control keeps the GraphSAGE parameterization and zeros every neighbor channel. The weighting ablation removes the training positive weight from the MLP at seed 17. Both controls receive the same validation calibration and threshold protocol.

Fit an independent sigmoid calibrator and highest-F1 cutoff for each run on the same labeled validation window. Using one validation window for early stopping, calibration, and thresholding can overfit that period. The test period remains held out. Compare ranking and operating metrics only on labeled cases. The top-budget recall uses a stable tie-break on timestep and anonymized ID. Its denominator is the known positives in the labeled evaluation population.

## Results

| Run | Validation AP | Test AP | Test F1 | Brier | CPU fit s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression 17 | .718 | .205 | .322 | .136 | .59 |
| Boosted trees 17 | .979 | .739 | .706 | .034 | .78 |
| Boosted trees + graph 17 | .982 | .747 | .739 | .036 | 1.41 |
| MLP 17 | .798 | .478 | .388 | .065 | 4.36 |
| MLP 29 | .775 | .456 | .313 | .071 | 1.35 |
| MLP 43 | .542 | .439 | .475 | .069 | .26 |
| GraphSAGE 17 | .825 | .557 | .501 | .058 | 13.15 |
| GraphSAGE 29 | .818 | .528 | .468 | .060 | 13.40 |
| GraphSAGE 43 | .843 | .572 | .526 | .053 | 13.54 |
| Unweighted MLP 17 | .694 | .705 | .730 | .051 | 1.56 |
| GraphSAGE without edges 17 | .779 | .485 | .305 | .068 | 13.06 |

Graph additions increased tree AP by **0.0074** and F1 by **0.0327**, with a **0.0021** increase in Brier loss relative to local-only trees. Weighted GraphSAGE exceeded the weighted MLP at each paired seed. At seed 17, removing edges lowered GraphSAGE AP by **0.073**. Mean test AP across three seeds was **0.552** for weighted GraphSAGE and **0.458** for weighted MLP. The unweighted MLP gave up 0.104 validation AP but gained 0.228 test AP at seed 17. This single control is evidence of a reversal across windows, with weight sensitivity and temporal distribution changes as possible contributors. MLP seed 43 selected epoch 1. Several other runs selected the 70-epoch cap, so a longer budget could alter results.

The selected model's approximate 95% AP interval from 300 resamples of five contiguous three-step blocks was **[.437, .864]**. The small number of blocks and dependence between successive periods limit its interpretation. Tree and ablation effect sizes are descriptive. There is no confirmatory paired effect test. AP dropped from **.866** on step 42 to **.039** on step 43, while illicit prevalence dropped from 11.1% to 1.8%. The dataset paper supplies historical context for the same discontinuity. This experiment does not isolate its cause.

At the 80.5% threshold, the test errors included a labeled-licit record at step 44 scored **99.74%** and a labeled-illicit record at step 48 scored **0.035%**. Local `runs/elliptic/errors.json` retains their IDs and additional examples for offline error review. They illustrate rank and calibration failure in both directions. Anonymized features cannot establish the reason for either error.

The selected trees scored 203,769 nodes in **2.71 s** median (three hot model calls). Weighted MLP inference took **18–19 ms**, and GraphSAGE **73–78 ms** on prebuilt tensor inputs. Graph and feature construction are excluded. Cumulative process peak reached **1.19 GiB**; it is shared across runs and unsuitable for isolating each model's memory. The training runs used CPU, with no training-VRAM claim.

![Held-out AP comparison](../evidence/plots/model-comparison.png)

![Calibration and temporal performance](../evidence/plots/calibration-and-drift.png)

## Retrieval and local model

The SQLite graph stores transaction vertices, directed money-flow edges, provenance, and a versioned prediction relationship. A bounded graph expansion runs after anchor lookup. The Ollama model receives typed fact templates and chooses fact keys. The app validates keys and renders canonical claims and links. This is neighborhood-based graph-grounded retrieval. Edge et al. use a larger pipeline of LLM-built entity graphs, community hierarchy, and global summarization. [GraphRAG paper](https://arxiv.org/html/2404.16130)

Sixteen frozen questions across eight timesteps covered incoming sources and explicit paired IDs, with source-edge checks against the release. Exact-ID lexical retrieval achieved **0.740 Recall@5** and neighborhood expansion achieved **1.000**. Each explicit pair was retrievable by both approaches. The gap comes from incoming questions whose source IDs are absent from the query. This small deterministic benchmark favors simple local topology and cannot establish open-ended QA quality.

Qwen3 4B produced six of six schema-valid answers. All **24 of 24** returned facts had resolvable citations and all six answers included their reference flow edge. This measures constrained output grounding and reference coverage. Median time was **1.91 s** with one approximately **10.0 s** first request; subsequent calls took **1.35–2.03 s**. Observed prompts used **209–347** tokens and outputs **33–52** tokens. Inference was local, with no API charge. Wall power was unmeasured. No semantic retrieval or LLM-provider comparison was executed.

## Interpretation

The strongest model is a tabular tree learner with transparent neighborhood features. The graph adds modest overall ranking value and does not resolve the temporal shift. Selective labels, complete-bin visibility, and the narrower setting of Bitcoin transactions restrict practical generalization. Portfolio claims cover a working offline research replay and a measured investigation workflow.
