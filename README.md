# FeatherCam

Fine-grained bird species classification on the **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** dataset (200 classes) built with PyTorch, Hydra, and Weights & Biases (W&B).

---

## Key Features
- **Leakage-Free Stratified Split**: Splits the official CUB-200-2011 training split (`is_train == 1`, 5,994 images) into **80% training (4,795 images)** and **20% validation (1,199 images)** using deterministic per-class stratified sampling (`seed: 42`). The official test split (`is_train == 0`, 5,794 images) is strictly held out for final evaluation.
- **Checkpointing & Error Recovery**: Saves atomic `latest_checkpoint.pt` and `best_checkpoint.pt` state files (model weights, optimizer state, epoch counter, metric history, and early stopping state) under `outputs/checkpoints/` so interrupted runs can be resumed seamlessly.
- **Early Stopping**: Monitors `val_loss` (or `val_acc`) with configurable patience (`default: 5`) and restores the best model weights before uploading the final artifact to W&B.
- **Gradient Monitoring**: Logs parameter gradients via `wandb.watch` during training to monitor for vanishing or exploding gradients.
- **Bayesian Hyperparameter Tuning**: Integrated W&B Sweeps (`run_mode=tune`) optimizing `lr` and `weight_decay`.
- **W&B Artifact Test Evaluation**: Evaluates any trained model artifact stored in W&B directly against the held-out CUB-200-2011 test split (`run_mode=test`).

---

## Project Structure

```text
featherCam/
├── .python-version               # Pinned Python version (3.12) for uv
├── pyproject.toml                # Project dependencies, cpu/cu126 extras, and pytest config
├── uv.lock                       # Reproducible lockfile across CPU and CUDA environments
├── config/
│   ├── main.yaml                 # Top-level Hydra configuration
│   ├── colorization/colorization.yaml # Colorization encoder, loss, and viz settings
│   ├── data/cub200.yaml          # Dataset & stratified split settings
│   ├── tracker/wandb.yaml        # W&B entity and project settings
│   └── training/training.yaml    # Optimizer, checkpointing, early stopping, and sweep settings
├── src/
│   ├── cli.py                    # Main CLI entrypoint (classification & colorization)
│   ├── config_utils.py           # Config section, device, and checkpoint path helpers
│   ├── data/
│   │   ├── color_space.py        # Pure-PyTorch CIE Lab <-> sRGB conversions
│   │   ├── colorization.py       # CUB-200 Lab (L -> ab) Dataset and DataLoaders
│   │   └── cub200.py             # CUB-200-2011 downloader, Dataset, and DataLoaders
│   ├── evaluation/
│   │   ├── colorization_metrics.py # PSNR, MAE, test evaluation, and single-image predict
│   │   └── evaluator.py          # Classification test evaluation from checkpoints or W&B artifacts
│   ├── models/
│   │   ├── colorizer.py          # ConvNeXt U-Net colorization model
│   │   ├── customcnn.py          # FeatherNext / FeatherCam / MockFeatherCam architectures
│   │   └── factory.py            # ModelFactory registry
│   ├── tracking/
│   │   └── wandb_tracker.py      # Centralized W&B runs, metrics, images, sweeps, and artifacts
│   ├── training/
│   │   ├── checkpoint.py         # Atomic checkpoint save/load utilities
│   │   ├── colorization_trainer.py # Colorization training loop, loss & W&B visualization
│   │   ├── early_stopping.py     # EarlyStopping monitor & best-weight restoration
│   │   ├── optimizer.py          # OptimizerFactory with split head/decoder vs backbone LRs
│   │   └── trainer.py            # Classification training & validation epoch loops
│   └── visualization/
│       └── colorization_viz.py   # Side-by-side grayscale/predicted/ground-truth grids
└── tests/
    ├── test_colorization.py      # Unit tests for Lab conversion, U-Net colorizer, metrics, and CLI
    ├── test_factory.py           # Unit tests for models, dataloaders, checkpointing, and evaluation
    ├── test_modules.py           # Unit tests for config helpers, factories, tracking, evaluator, and CLI
    └── test_wandb.py             # End-to-end W&B artifact upload/reload test
```

---

## 1. Environment Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management (`pyproject.toml` + `uv.lock`) with mutually exclusive PyTorch extras:
- `cpu`: CPU-only PyTorch wheels for local development/testing.
- `cu126`: CUDA 12.6 PyTorch wheels for NVIDIA GPUs (e.g., Google Colab).

Install `uv` if it is not already installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Local Machine (CPU)

```bash
uv sync --extra cpu
```

Run commands with `uv run --extra cpu ...` (or activate `.venv/bin/activate` and run `python ...` directly).

> **Important**: Always pass `--extra cpu` (or `--no-sync` after syncing once) when invoking `uv run` locally—running `uv run` without `--extra` will re-sync `.venv` without the `cpu` extra.

### Google Colab (NVIDIA GPU)

In a Colab notebook with a GPU runtime (`T4` / `L4` / `A100`), install `uv` and sync the CUDA 12.6 extra (`--no-dev` skips `pytest`):

```bash
!pip install -q uv
!uv sync --extra cu126 --no-dev
!uv run --extra cu126 --no-dev python src/cli.py
```

Configure your Weights & Biases API key in a `.env` file at the repository root (or run `uv run --no-sync wandb login`):

```bash
echo "WANDB_API_KEY=your_wandb_api_key_here" > .env
```

---

## 2. Dataset Preparation

The CUB-200-2011 dataset is downloaded and extracted automatically into `data/CUB_200_2011` when `data.download=true` (the default). You can also download it manually beforehand:

```bash
uv run --extra cpu python src/data/cub200.py --data-dir data
```

---

## 3. Replicating Experiments

All commands use Hydra CLI overrides through `src/cli.py`. Before execution starts, the CLI displays a summary of the configuration and prompts for confirmation (`[y/N]`). Replace `--extra cpu` with `--extra cu126 --no-dev` when running on an NVIDIA GPU machine such as Google Colab.

### A. Train a Model
Train `custom_cnn` with the default configuration (`AdamW`, `lr=1e-4`, `weight_decay=0.01`, `batch_size=32`, `epochs=10`, early stopping `patience=5`):

```bash
uv run --extra cpu python src/cli.py
```

Override any hyperparameter from the command line:

```bash
uv run --extra cpu python src/cli.py training.epochs=30 training.lr=0.0005 training.batch_size=64
```

At the end of training:
- Local checkpoints are saved to `outputs/checkpoints/latest_checkpoint.pt` and `outputs/checkpoints/best_checkpoint.pt`.
- The best model weights are uploaded to W&B as `<model_name>-weights` (e.g., `custom_cnn-weights:latest`).

### B. Resume / Continue Training from a Checkpoint
To recover from an interrupted run or continue training for more epochs from `outputs/checkpoints/latest_checkpoint.pt`:

```bash
uv run --extra cpu python src/cli.py training.resume_from=true training.epochs=20
```

Or specify an explicit checkpoint file path (such as `best_checkpoint.pt` or a custom path):

```bash
uv run --extra cpu python src/cli.py training.resume_from=outputs/checkpoints/best_checkpoint.pt training.epochs=25
```

### C. Hyperparameter Tuning (W&B Sweeps)
Run Bayesian hyperparameter tuning over `lr` (`[1e-5, 1e-2]`) and `weight_decay` (`[1e-5, 1e-1]`) to minimize `val/loss`:

```bash
uv run --extra cpu python src/cli.py run_mode=tune training.sweep_count=10
```

### D. Evaluate a Model from W&B on the Held-Out Test Set
Evaluate the latest trained model artifact for `model_name` on the official CUB-200-2011 test split (`is_train == 0`):

```bash
uv run --extra cpu python src/cli.py run_mode=test model_name=custom_cnn
```

To pick a specific model artifact name or version from W&B:

```bash
# By short artifact name (resolves to <entity>/<project>/<artifact_name>:latest)
uv run --extra cpu python src/cli.py run_mode=test artifact_name=custom_cnn-weights:v2

# Or by full W&B artifact path
uv run --extra cpu python src/cli.py run_mode=test artifact_name=feathercam/feathercam-cnn/custom_cnn-weights:latest
```

---

### Experiment Tracking Hygiene (W&B)
Runs automatically get structured names (e.g. `cls-convnext-adamw-lr1e-3-ep10-20261206-2000` or `color-convnext-frozen-l1-lr1e-3-ep20-20261206-2000`), groups (`cls-<model>` / `color-<encoder>`), and tags. Resuming from a checkpoint (`resume_from=true`) automatically resumes the same W&B run ID, and running `run_mode=test` attaches `test/*` metrics onto the originating training run's summary (`tracker.log_test_to_run=true`).

Customize metadata per run via Hydra overrides:

```bash
uv run --extra cpu python src/cli.py model_name=convnext tracker.run_name=convnext-baseline tracker.tags='[baseline,cub200]' tracker.notes="Baseline ConvNeXt run"
```

---

### E. Image Colorization (Task 2.1 — ConvNeXt U-Net in CIE Lab)

Trains a U-Net decoder over the W&B fine-tuned `convnext` encoder (`convnext-weights:latest`) to predict `(a, b)` chrominance channels from lightness `L`:

```bash
# Stage 1: Train decoder with frozen ConvNeXt encoder (default L1 loss, 20 epochs)
uv run --extra cpu python src/cli.py task=colorization

# Resume / Stage 2: Unfreeze encoder for low-LR fine-tuning
uv run --extra cpu python src/cli.py task=colorization colorization.freeze_encoder=false colorization.resume_from=true colorization.epochs=30

# Loss ablation (L1 vs MSE)
uv run --extra cpu python src/cli.py task=colorization colorization.loss=mse

# Evaluate trained colorizer on the held-out CUB-200 test set (PSNR, MAE)
uv run --extra cpu python src/cli.py task=colorization run_mode=test

# Single-image inference (writes colorized PNG + side-by-side comparison PNG)
uv run --extra cpu python src/cli.py task=colorization run_mode=predict image_path=path/to/bird.jpg output_path=outputs/bird_colorized.png
```

---

## 4. Running Unit Tests

Run the offline test suite with `pytest`:

```bash
uv run --extra cpu pytest tests/test_factory.py tests/test_modules.py tests/test_colorization.py -v
```
