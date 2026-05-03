# SENTRA: A Self-Supervised Masked-Channel Attention Representation for Multimodal Physiological Sensor Data

SENTRA is a self-supervised framework for learning **cross-channel interaction structure** from windowed multivariate time series. Instead of reconstructing raw signals, SENTRA masks one channel at a time and predicts a **fixed teacher latent** for the masked channel from the remaining visible channels. The result is a model that is useful both as a representation learner and as a source of **interpretable sensor interaction graphs**.

SENTRA was designed with multimodal physiological data in mind, but the grouped-sensor abstraction also fits other structured time-series settings such as wearables, ICU monitoring, EEG, industrial telemetry, smart environments, and other multi-sensor systems.

> **Important:** the current reference implementation is primarily a **self-supervised masked-latent prediction pipeline**. Labels are optional for training and are mainly used for **window-level metadata, stratified analysis, and graph visualization**.

![Framework overview](assets/SENTRA-min.png)

Naming note. This implementation follows the BYOL/Data2Vec convention and uses teacher and student throughout the code and configs. The accompanying paper refers to these as the target branch (= teacher) and online branch (= student). The two namings are interchangeable; the code retains the BYOL-style names for continuity with prior implementations.

---

# Installation

Use the anonymous supplementary code bundle:

```bash
unzip SENTRA-1.0-main.zip
cd SENTRA-1.0-main
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the package:

```bash
pip install -e .[optuna]
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -e .[optuna]
```
---

# Abstract

Multichannel time-series data often have meaningful internal structure: channels belong to sensor groups, body regions, modalities, devices, or subsystems, and the relationships among those channels change over time. Standard time-series models can learn good predictive representations, but they do not always expose an interpretable view of how channels influence one another.

SENTRA addresses this by learning to predict the latent representation of a **masked channel** from the remaining visible channels using a **group-aware temporal encoder** and an **interaction-only global attention block**. A frozen, group-specific teacher projector defines the target latent space. This creates a stable masked-channel objective that emphasizes cross-channel dependency learning rather than raw waveform reconstruction.

The framework supports heterogeneous sampling rates, subject-level splits, cached preprocessing, and now both **single-run** and **multi-session / multi-run** subjects. During preprocessing, each session is harmonized independently, windows are created **within session boundaries only**, and sessions are concatenated afterward for downstream training. At evaluation time, SENTRA exports attention-derived interaction graphs together with aligned labels and metadata for post hoc interpretation.

---

## What SENTRA is good at

SENTRA is most natural when your dataset has all of the following:

- **multiple synchronized channels** per subject or recording,
- a **meaningful grouping** of those channels,
- recordings that benefit from **windowed analysis**,
- enough subjects for **subject-level generalization**, and
- interest in **interaction structure**, not just point prediction.

Examples:

- wearables: PPG, EDA, temperature, accelerometry,
- PSG / sleep: EEG, EOG, EMG, ECG, respiration, oximetry,
- EEG / seizure studies: regional or hemispheric channel groups,
- ICU or bedside monitoring: cardiovascular, respiratory, motion, lab-derived streams,
- industrial sensing: temperature, vibration, current, pressure, flow,
- smart environments: room-wise or subsystem-wise multivariate sensors.

---

## Key features

- **Masked-channel latent prediction** rather than raw-signal reconstruction.
- **Frozen teacher projector** for a stable target latent space.
- **Group-specific temporal stems** plus a **shared TCN** encoder.
- **Interaction-only global attention** with diagonal masking.
- **Interpretable channel and group graphs** exported as `.npz` bundles.
- **Session-aware preprocessing** for multi-run / multi-session subjects.
- **Subject-wise + global normalization**, with optional session-wise normalization.
- **Flexible input specification** through generated configs or explicit YAML.
- **Optuna integration** for hyperparameter search.
- **Visualization helpers** for heatmaps, edge trajectories, subset dynamics, error traces, and animation.

---

## Comparison to related approaches

This is a **conceptual** comparison, not an empirical leaderboard. Many related methods target forecasting or downstream classification rather than graph discovery, so they are useful **baselines or neighboring approaches**, not always direct apples-to-apples substitutes.

| Family | Representative approaches | Typical target | Where they are strong | How SENTRA differs |
|---|---|---|---|---|
| Contrastive time-series SSL | [TS2Vec], [TS-TCC] | Contrastive agreement across views / contexts | Strong generic representations; good for classification transfer | SENTRA does **not** rely on augment-to-match contrastive pairs. It predicts a **masked channel latent** from visible channels and makes cross-channel structure a first-class output. |
| Masked time-series modeling | [Ti-MAE], [SimMTM] | Reconstruct masked points / tokens / patches | Effective self-supervised pretraining without labels | SENTRA masks **channels**, not just time points, and predicts **teacher latents** rather than reconstructing raw values. |
| Channel-independent transformers | [PatchTST] | Forecasting or pretraining on per-channel patches | Strong multivariate forecasting baseline; efficient long context modeling | SENTRA explicitly models **cross-channel interactions** and exports **interaction graphs**, whereas channel-independence reduces entanglement by design. |
| Learned graph forecasting models | [MTGNN] | Forecast future values using learned variable graphs | Strong for multivariate forecasting with learned dependency graphs | SENTRA focuses on **masked-channel latent prediction** and post hoc interpretability for grouped sensor systems, not only forecasting. |

### Practical takeaway

If you want a strong time-series backbone for general classification or forecasting, methods like TS2Vec, Ti-MAE, SimMTM, PatchTST, and MTGNN are natural comparison points. SENTRA is most differentiated when you care about **group-aware structure**, **masked-sensor reasoning**, and **exportable interaction graphs**.

---

## Repository structure

```text
project-root/
├── pyproject.toml
├── README.md
├── figure.png
└── src/
    └── sentra/
        ├── __init__.py
        ├── cli.py
        ├── config.py
        ├── dataset.py
        ├── graphs.py
        ├── io_utils.py
        ├── model.py
        ├── pipeline.py
        ├── preprocess.py
        ├── records.py
        ├── search.py
        ├── splits.py
        ├── teacher.py
        ├── train.py
        ├── utils.py
        └── visuals.py
```

What each file does:

- io_utils.py — config parsing, dataset builders, YAML loading.
- preprocess.py — resampling, repair, normalization, session-aware window generation, caching.
- model.py — masked latent model, teacher projector, interaction-only graph block.
- train.py — full-task training, validation, refit, evaluation losses.
- pipeline.py — end-to-end orchestration and output export.
- graphs.py — graph extraction and .npz export.
- visuals.py — visualization helpers for saved graph bundles.
- teacher.py — deterministic teacher artifact creation / export.
- search.py — Optuna search over a small, explicit hyperparameter set.
- cli.py — command-line entry points.

---

## What the model expects as input

SENTRA expects **windowable multichannel recordings** stored as **one 1D `.npy` file per channel** and, optionally, **one 1D `.npy` file per label**.

### Core assumptions

- Each signal file is **1D** after `np.squeeze`.
- Each channel belongs to **exactly one sensor/group**.
- Channels within a session may have **different native sampling rates**.
- Labels are optional.
- If labels are present, they should align with the same underlying recording.
- Raw formats such as EDF / CSV / proprietary logs must be converted to `.npy` first.

### What preprocessing does

Given a subject/session and a target config, preprocessing will:

- load per-channel `.npy` files,
- optionally repair short non-finite runs,
- resample channels to `data.target_hz`,
- trim each session to the **minimum common length** after resampling,
- normalize **subject-wise**,
- compute **global train-set normalization**,
- create fixed windows using `window_sec` and `stride_sec`,
- and cache the harmonized arrays.

### Multi-session support

If a subject has multiple runs or sessions, SENTRA now treats them as **separate preprocessing units**:

- windows are created **inside each session only**,
- windows **never cross session boundaries**,
- sessions are concatenated only **after** session-local window indexing is complete.

## Recommended data layouts

### 1) Single-run per subject

```text
my_dataset/
├── S001/
│   ├── BVP.npy
│   ├── EDA.npy
│   ├── TEMP.npy
│   ├── ACCx.npy
│   ├── ACCy.npy
│   ├── ACCz.npy
│   └── activity.npy
├── S002/
│   └── ...
└── S003/
    └── ...
```

### 2) Multi-session / multi-run per subject

```text
my_dataset/
├── PN00/
│   ├── run_1/
│   │   ├── Fp1.npy
│   │   ├── F3.npy
│   │   ├── ...
│   │   └── label.npy
│   ├── run_2/
│   │   ├── Fp1.npy
│   │   ├── F3.npy
│   │   ├── ...
│   │   └── label.npy
│   └── ...
├── PN01/
│   └── ...
└── PN02/
    └── ...
```

## Sensor hierarchy: groups and channels

A central design choice in SENTRA is `sensor_structure`.

```yaml
sensor_structure:
  PPG: [BVP]
  EDA: [EDA]
  TEMP: [TEMP]
  ACC: [ACCx, ACCy, ACCz]
```

This hierarchy is flexible:

- in wearables, groups often correspond to devices or modalities,
- in EEG, groups can correspond to regions or hemispheres,
- in PSG, groups can correspond to modalities like EEG/EOG/EMG/RESP,
- in industrial systems, groups can correspond to subsystems.

The only hard rule is that every channel must belong to exactly one group.

## Labels and aggregation

Labels are optional. If you provide them, preprocessing aligns them to the window grid.

Discrete labels such as sleep stage are usually configured with:

```yaml
aggregation: mode
```

Continuous labels often use:

```yaml
aggregation: mean
```
For everything else, the current reference implementation falls back to the last sample in the window.

---

## Configuration options

SENTRA supports two ways to specify the dataset:

1. **Generated config** via `build_dataset_config(...)` or CLI.
2. **Explicit YAML** with a `subjects:` list.

### Top-level config fields

```yaml
seed: 42
output_dir: ./sentra_outputs
experiment_name: demo_run
teacher_checkpoint: null

teacher:
  artifact_subdir: teachers
  artifact_name: global_teacher_artifact.pt

sensor_structure:
  PPG: [BVP]
  EDA: [EDA]
  TEMP: [TEMP]
  ACC: [ACCx, ACCy, ACCz]

data:
  window_sec: 30.0
  stride_sec: 30.0
  target_hz: 1.0
  train_frac: 0.7
  val_frac: 0.15
  test_frac: 0.15
  split_seed: 42
  cache_dir: ./preprocessed_cache
  cache_policy: update          # update | read_only | rebuild
  lowpass_ma_k: 1
  sessionwise_norm: false
  session_norm_eps: 1e-6
  subject_norm_eps: 1e-6
  final_norm_eps: 1e-6
  repair_nonfinite: true
  max_nonfinite_fraction: 0.01
  max_nonfinite_run_sec: 5.0

training:
  device: auto
  batch_train: 32
  batch_eval: 64
  num_workers: 0
  lr: 1e-3
  weight_decay: 1e-4
  epochs: 20
  patience: 5
  grad_clip: 1.0
  loss_cos_lambda: 1.0

model:
  stem_dim: 32
  emb_dim: 128
  tcn_hidden: 64
  tcn_levels: 4
  target_dim: 64
  graph_heads: 1
  dropout: 0.1
  freeze_teacher_projector: true
  id_bias_scale: 0.10

split:
  train_subject_ids: null
  val_subject_ids: null
  test_subject_ids: null

optuna:
  enabled: false
  n_trials: 10
```

## Config builder: recommended workflow

### Python API: build a config for a single-run dataset

```python
from pathlib import Path
import yaml

from sentra.io_utils import build_dataset_config

build_dataset_config(
    data_dir=Path("./WESAD_SENTRA_input"),
    output_yaml=Path("./wesad_config.yaml"),
    output_dir="./runs/wesad",
    channels=[
        {"sensor": "PPG",  "name": "BVP",   "hz": 64.0, "file": "BVP.npy"},
        {"sensor": "EDA",  "name": "EDA",   "hz": 4.0,  "file": "EDA.npy"},
        {"sensor": "TEMP", "name": "TEMP",  "hz": 4.0,  "file": "TEMP.npy"},
        {"sensor": "ACC",  "name": "ACCx",  "hz": 32.0, "file": "ACCx.npy"},
        {"sensor": "ACC",  "name": "ACCy",  "hz": 32.0, "file": "ACCy.npy"},
        {"sensor": "ACC",  "name": "ACCz",  "hz": 32.0, "file": "ACCz.npy"},
    ],
    labels=[
        {"name": "activity", "hz": 4.0, "aggregation": "mode", "file": "activity.npy"},
    ],
    dataset_mode="single",
)

with open("./wesad_config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

cfg["data"]["cache_dir"] = "./cache/wesad"
cfg["data"]["cache_policy"] = "update"

with open("./wesad_config.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
```
---

# Python API

This section shows how to use SENTRA programmatically for:

* normal train/val/test split runs
* nested LOSO runs
* Optuna-enabled runs
* post hoc graph visualization from saved `.npz` files

---

## Basic imports

```python
from copy import deepcopy
from pathlib import Path

from sentra import load_run_spec, run_pipeline
from sentra.utils import json_dump
```

---

## Load a config and subject records

```python
cfg, subjects = load_run_spec("examples/run_config.yaml")

print("num subjects:", len(subjects))
print("output_dir:", cfg.output_dir)
print("experiment_name:", cfg.experiment_name)
```

`load_run_spec(...)` returns:

* `cfg`: parsed pipeline configuration
* `subjects`: subject records built either from

  * compact folder-based YAML input, or
  * explicit per-subject YAML input

---

## Run a normal split experiment

A normal run uses one subject-level split.

If `cfg.split.train_subject_ids`, `cfg.split.val_subject_ids`, and `cfg.split.test_subject_ids` are all `null`, the pipeline uses the fractions in:

```yaml
data:
  train_frac:
  val_frac:
  test_frac:
```

Example:

```python
cfg, subjects = load_run_spec("examples/run_config.yaml")
outputs = run_pipeline(subjects, cfg)

print("run finished")
print("summary:", outputs.summary_json_path)
print("graph npz:", outputs.attention_npz_path)
```
---

## Run a normal experiment with explicit subject split

If you want full control over which subjects belong to train, validation, and test:

```python
cfg, subjects = load_run_spec("examples/run_config.yaml")

cfg_explicit = deepcopy(cfg)
cfg_explicit.output_dir = "./sentra_explicit_split_run"

cfg_explicit.split.train_subject_ids = [2,3,4,5,6,7,8,9,10]
cfg_explicit.split.val_subject_ids   = [11,13,14]
cfg_explicit.split.test_subject_ids  = [15,16,17]

outputs = run_pipeline(subjects, cfg_explicit)

print("summary:", outputs.summary_json_path)
print("graph npz:", outputs.attention_npz_path)
```

---

## Run a normal experiment with Optuna enabled

Enable Optuna in the config before calling `run_pipeline(...)`.

```python
cfg, subjects = load_run_spec("examples/run_config.yaml")

cfg_optuna = deepcopy(cfg)
cfg_optuna.output_dir = "./sentra_optuna_run"
cfg_optuna.optuna.enabled = True
cfg_optuna.optuna.n_trials = 20

outputs = run_pipeline(subjects, cfg_optuna)

print("summary:", outputs.summary_json_path)
print("best optuna config:", outputs.optuna_best_cfg_path)
```

Recommended search parameters:

* lr
* weight_decay
* loss_cos_lambda
* batch_train
* graph_heads

---

## Run nested LOSO programmatically

Nested LOSO:

* outer loop: leave one subject out for testing
* inner split: split remaining subjects into train/val

Example:

```python
import random

cfg, subjects = load_run_spec("examples/run_config.yaml")

all_subject_ids = [s.subject_id for s in subjects]

output_root = Path("./outputs_nested_loso")
output_root.mkdir(parents=True, exist_ok=True)

results = []

for fold_idx, test_subject_id in enumerate(all_subject_ids):

    remaining_ids = [sid for sid in all_subject_ids if sid != test_subject_id]

    rng = random.Random(42 + fold_idx)
    shuffled = remaining_ids[:]
    rng.shuffle(shuffled)

    val_frac = 0.2
    n_val = max(1, int(round(len(shuffled) * val_frac))) if len(shuffled) > 1 else 0

    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]

    cfg_fold = deepcopy(cfg)

    cfg_fold.output_dir = str(output_root / f"fold_{fold_idx}_{test_subject_id:02d}")
    cfg_fold.split.train_subject_ids = train_ids
    cfg_fold.split.val_subject_ids = val_ids
    cfg_fold.split.test_subject_ids = [test_subject_id]

    outputs = run_pipeline(subjects, cfg_fold)

    results.append(
        {
            "fold_idx": fold_idx,
            "test_subject_id": test_subject_id,
            "output_dir": outputs.output_dir,
            "summary_json_path": outputs.summary_json_path,
            "attention_npz_path": outputs.attention_npz_path,
        }
    )

json_dump(results, output_root / "loso_summary.json")
```

---
## Visualiation Tools

### Load a saved graph bundle for visualization

After training, load the `.npz` graph bundle:

```python
from sentra.visuals import load_graph_bundle

bundle = load_graph_bundle("./sentra_run/test_attention_graph.npz")

print("channel_names:", bundle["channel_names"])
print("group_names:", bundle["group_names"])
print("label_names:", bundle["label_names"])
```

---

### Plot a group/channel heatmap for several subjects/one subject

Pooled Channel version:

```python
from sentra.visuals import plot_heatmap

plot_heatmap(
    bundle,
    title = "Pooled channel dependency heatmap ",
    level = "channel"
)
```

![1](assets/1.png)



Pooled Group version:

```python
plot_heatmap(
    bundle,
    title = "Pooled group dependency heatmap ",
    level = "group"
)
```

![2](assets/2.png)

Subject-specific Group version:

```python
plot_heatmap(
    bundle,
    subject_id = 6,
    title = "Subject 6 group dependency heatmap ",
    level = "group"
)
```
![3](assets/3.png)

Subject-specific Channel version:

```python
plot_heatmap(
    bundle,
    subject_id = 6,
    title = "Subject 6 channel dependency heatmap ",
    level = "channel"
)
```
![4](assets/4.png)

### Plot a channel edge over time for one subject

```python
from sentra.visuals import plot_edge_over_time_channel

plot_edge_over_time_channel(
    bundle,
    subject_id=57,
    from_name="SAO2",
    to_name="ECG",
)
```

![6](assets/6.png)

---

### Plot a group edge over time for one subject

```python
from sentra.visuals import plot_edge_over_time_group

plot_edge_over_time_group(
    bundle,
    subject_id=5,
    from_group="EMG",
    to_group="EOG",
)
```
![7](assets/7.png)
---

### Plot a dynamic edge map for one subject

```python
from sentra.visuals import plot_dynamic_edge_map

plot_dynamic_edge_map(
    bundle,
    subject_id=37,
    level="group",
    top_k=12,
)
```
![8](assets/8.png)

---

### Plot subset dynamic edge map for one subject

```python
from sentra.visuals import plot_dynamic_edge_map_subset

plot_dynamic_edge_map_subset(
    bundle,
    subject_id=37,
    subset_names=["O2-M1","CZ-T4","T3-CZ","Fp1-O2","C4-M1","F4-M1"],
    top_k=12,
)
```
![9](assets/9.png)
---

### Plot latent prediction error for artifact/anomaly/risk detection

```python
from sentra.visuals import plot_target_error_over_time

plot_target_error_over_time(
    bundle,
    subject_id=6,
    target_name="ECG",
    metric="mse",
)
```
![10](assets/10.png)
---

### Create network animation

```python
from sentra.visuals import animate_group_network_over_time

animate_group_network_over_time(
    bundle,
    subject_id=2,
    top_k=12,
    every=1,
    out_mp4="group_network_subject_2.mp4",
)
```

---

## References for related approaches

- [TS2Vec — Towards Universal Representation of Time Series](https://arxiv.org/abs/2106.10466)
- [TS-TCC — Time-Series Representation Learning via Temporal and Contextual Contrasting](https://arxiv.org/abs/2106.14112)
- [Ti-MAE — Self-Supervised Masked Time Series Autoencoders](https://openreview.net/forum?id=9AuIMiZhkL2)
- [SimMTM — A Simple Pre-Training Framework for Masked Time-Series Modeling](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5f9bfdfe3685e4ccdbc0e7fb29cccf2a-Abstract-Conference.html)
- [PatchTST — A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://openreview.net/forum?id=Jbdc0vTOcol)
- [MTGNN — Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks](https://www.kdd.org/kdd2020/accepted-papers/view/connecting-the-dots-multivariate-time-series-forecasting-with-graph-neural-.html)

## License

See `LICENSE`.

