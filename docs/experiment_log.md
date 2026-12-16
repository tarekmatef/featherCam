# Experiment Log

A chronological record of architecture sweeps, ablation studies, and training decisions for the FeatherCam final report.

---

## 2026-12-16 — Stage 1 Architecture Grid: Cardinality vs. Stage Depth

### Setup
- **W&B Group**: `stage1-arch-grid-lr1e-3` (20 runs total)
- **Model family**: `custom_cnn` (ResNeXt-style grouped convolutions)
- **Fixed settings**: `lr = 1e-3`, base width `w2`, 10 epochs/steps
- **Swept variables**:
  - **Stage depth / block layout**: 6-stage (`b3x4x6x8x4x3`), 5-stage (`b2x3x4x6x3`), 4-stage (`b2x3x4x3`) *(plus `b2x3x4x6x4x3` and `b2x2x2x2` in the same group)*
  - **Cardinality**: `c4`, `c8`, `c16`, `c32`

### Summary (at Step 10)

| Depth / Layout | Best Cardinality | Peak Val Acc | Best Val Loss | Best Train Acc / Loss | Notes |
|---|---|---:|---:|---:|---|
| 6-stage (`b3x4x6x8x4x3`) | `c8` / `c16` | ~3.5% | ~4.80 | ~6.8% / ~4.40 (`c8`) | Too slow to optimize at 10 epochs; `c32` lags |
| 5-stage (`b2x3x4x6x3`) | `c32` > `c16` | ~5.7% | ~4.65 | ~9.0% / ~4.10 (`c32`) | Clean monotonic ordering (`c32 > c16 > c8 ≈ c4`), smoothest val curve, smallest train–val gap |
| 4-stage (`b2x3x4x3`) | `c16` | ~5.2% | ~4.75 | ~10.5% / ~3.92 (`c16`) | Fastest train convergence, larger train–val gap; `c32` unstable on train, `c16` had a step-8 val/loss spike |

### Plots

#### 6-Stage (`b3x4x6x8x4x3`, `w2`)
![6-stage cardinality sweep](experiments/stage1-arch-grid-lr1e-3/6stage_b3x4x6x8x4x3_cardinality.jpg)

#### 5-Stage (`b2x3x4x6x3`, `w2`)
![5-stage cardinality sweep](experiments/stage1-arch-grid-lr1e-3/5stage_b2x3x4x6x3_cardinality.jpg)

#### 4-Stage (`b2x3x4x3`, `w2`)
![4-stage cardinality sweep](experiments/stage1-arch-grid-lr1e-3/4stage_b2x3x4x3_cardinality.jpg)

### Key Findings
1. **Low cardinality (`c4`, `c8`) consistently underperforms** in both 4-stage and 5-stage configs; in 5-stage, `c4` and `c8` val loss already starts flattening around steps 6–10 (~4.95–5.0).
2. **`c16` is the most consistent across depths** (top-2 in 6-stage, #2 in 5-stage, clear #1 in 4-stage).
3. **`c32` is depth- and LR-sensitive**: it dominates cleanly in 5-stage (`b2x3x4x6x3`) with monotonically dropping val loss down to ~4.65, but lags in 6-stage and is noisy/slower on training accuracy in 4-stage (dipping at step 10).
4. **4-stage vs. 5-stage trade-off**: 4-stage optimizes fastest (train loss <4.0, train acc >10% for `c16`), whereas 5-stage (`c32`) achieves slightly better val loss (~4.65 vs ~4.75) and val acc (~5.7% vs ~5.2%) with a tighter train–val gap.
5. **Early LR/BN instability**: Val loss spikes (e.g., 4-stage `c16` at step 8 to ~5.35 while train loss stays smooth) suggest `lr=1e-3` without warmup may be slightly hot early in training.
6. **Caveat**: At 10 epochs (~5–6% val acc from initial loss ~5.3 ≈ ln(200)), these curves reflect early optimization speed as much as final generalization; longer runs are required to confirm final ranking.

### Decisions & Next Steps
- **Prune**: Drop both 6-stage configs (`b3x4x6x8x4x3`, `b2x3x4x6x4x3`), the shallow 4-stage (`b2x2x2x2`), and low cardinalities (`c4`, `c8`).
- **Advance (Stage 2 — 4 runs, ~120–200 total epochs)**: Compare **deeper 4-stage (`b2x3x4x3`) vs. 5-stage (`b2x3x4x6x3`)** across **`c16` and `c32`** for **30–50 epochs** (target ~35–40 epochs) with `early_stopping.enabled: false` so all 4 runs complete the full horizon.
- **Keep optimization fixed**: Hold constant AdamW `lr=1e-3` for Stage 2 to avoid introducing extra scheduler hyperparameters that could confound the architecture comparison; defer LR scheduling/tuning to Stage 3 once the winning architecture is selected.

---

## 2026-12-16 — Stage 2 Architecture Comparison: 4-Stage vs. 5-Stage (40 Epochs)

### Setup
- **W&B Project / Group**: `feathercam-cnn` / `stage2-arch-depth-vs-card-lr1e-3` (4 runs)
- **Model family**: `FeatherNext` (`custom_cnn`)
- **Fixed settings**: AdamW `lr = 1e-3`, `weight_decay = 1e-2`, `batch_size = 32`, `base_width = 2`, `base_channels = 64`, 40 epochs, `early_stopping.enabled = false`
- **Swept variables**:
  - **Stage depth**: 4-stage (`b2x3x4x3`, `28×28×512`) vs. 5-stage (`b2x3x4x6x3`, `14×14×1024`)
  - **Cardinality**: `c16` vs. `c32`

### Summary (40 Epochs)

| Model Config | Params | Best Val Loss | Peak Val Acc | Train Acc @ 40 | Notes |
|---|---:|---:|---:|---:|---|
| **`b2x3x4x6x3-c32-w2`** | **11.75M** | **~4.00** (ep 29–33) | **~20.8%** | ~65% | Best val loss & val acc; confidence overfitting after ~ep 33 |
| `b2x3x4x6x3-c16-w2` | 6.34M | ~4.10 | ~19.5% | ~59% | Strong runner-up with tighter train–val gap |
| `b2x3x4x3-c32-w2` | 2.65M | ~4.25 | ~18.5% | ~63% | Same train loss as 5-stage `c32`, worse val floor |
| `b2x3x4x3-c16-w2` | 1.47M | ~4.30 | ~17.5% | ~57% | Weakest val floor and peak acc |

### Plots
![Stage 2 40-epoch comparison](experiments/stage2-arch-depth-vs-card-lr1e-3/stage2_40ep_comparison.png)

### Key Findings
1. **5-stage strictly outperforms 4-stage across both cardinalities**: At matched training loss (~1.1–1.2), 5-stage `c32` reaches ~4.00 val loss and ~20.8% val acc vs. ~4.25 / ~18.5% for 4-stage `c32`, confirming a genuine inductive-bias advantage from the larger `14×14` receptive field.
2. **All 4 models enter the overfitting regime by ~epoch 30–35**: `train/acc` reaches 57–65% while `val/loss` bottoms out at 4.00–4.30, confirming generalization/regularization (not capacity) is the primary bottleneck on CUB-200 (~4.8k training images).
3. **`b2x3x4x6x3-c32-w2` achieves the highest validation ceiling**: Lowest val loss (~4.00) and highest val acc (~20.8%), with confidence overfitting after epoch 33 that can be directly targeted via optimizer/regularization tuning.

### Decisions & Next Steps
- **Final `FeatherNext` Architecture Selected**: 5-stage `num_blocks=[2, 3, 4, 6, 3]`, `cardinality=32`, `base_width=2`, `base_channels=64` (11.75M params).
- **Advance (Stage 3 — Optimizer & Regularization Sweep)**: Run `run_mode=tune` with `training.sweep_scope=optim` and `training.sweep_method=both` (Grid Search vs. Random Search over `lr` and `weight_decay`) on `b2x3x4x6x3-c32-w2` to reduce overfitting and satisfy the Grid vs. Random Search comparison requirement.

---

<!--
## YYYY-MM-DD — <Sweep / Experiment Title>

### Setup
- **W&B Group**: ``
- **Fixed settings**:
- **Swept variables**:

### Summary
| Config | Peak Val Acc | Best Val Loss | Notes |
|---|---:|---:|---|

### Plots
![Description](experiments/<group-name>/<plot>.png)

### Key Findings
1.

### Decisions & Next Steps
- **Prune**:
- **Advance**:
-->
