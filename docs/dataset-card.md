# Dataset card

## Source and terms

Elliptic Bitcoin transactions, as published by Elliptic in collaboration with the MIT–IBM Watson AI Lab. The pipeline downloads the original Kaggle ZIP, verifies the fixed SHA-256, reads three CSV members in place, and rejects inconsistent node IDs, class codes, duplicate edges, or invalid timesteps. [Official dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) · [Weber et al.](https://arxiv.org/abs/1908.02591)

Kaggle's metadata API lists version 1 under CC BY-NC-ND 4.0. The project keeps the archive, processed rows, replay database, case-level examples, and recordings of transaction IDs local. [Kaggle release metadata](https://www.kaggle.com/api/v1/datasets/view/ellipticco/elliptic-data-set) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

SHA-256 `70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717`.

## Unit, labels and split

Each row is an anonymized Bitcoin transaction. A directed edge records a money flow from an upstream transaction to its downstream receiver. Published class `1` maps to illicit (positive), `2` to licit (negative), and `unknown` to an excluded target. Unknown nodes can supply features and graph context when visible. Evaluation and calibration cover the labeled subset.

| Split | Steps | Nodes | Licit | Illicit | Unknown |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 1–28 | 116,529 | 22,665 | 2,542 | 91,322 |
| Validation | 29–34 | 19,736 | 3,767 | 920 | 15,049 |
| Held-out test | 35–49 | 67,504 | 15,587 | 1,083 | 50,834 |
| Total | 1–49 | 203,769 | 42,019 | 4,545 | 157,205 |

The paper's 94 local features include timestep. This study uses 93 numeric local columns, reserves timestep for splitting and visibility, and excludes the supplied 72 neighborhood aggregates. Some published local features already describe inputs and outputs. The graph comparison measures the incremental value of explicit edges over those features. No missing or nonfinite local values were observed. The loader supports training-mean imputation and standardizes with training-period means and scales.

All 234,355 original edges connect nodes within a timestep. Replay assumes the complete timestep's input graph is available at close. The release cannot establish intra-timestep arrival order or historical availability for every supplied local feature. Results therefore apply to snapshot classification. No demographic attributes are present, and the data cannot establish fairness or customer-level financial outcomes.
