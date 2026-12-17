import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.tracking.wandb_tracker import (
    get_active_run_id,
    is_run_active,
    load_model_from_wandb,
    log_metrics,
    log_model_summary,
    save_model_to_wandb,
    watch_model,
)
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch over batches and return (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model over validation batches and return (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def _build_scheduler(
    opt: Optimizer,
    train_cfg: Union[Dict[str, Any], DictConfig],
    cfg: Union[Dict[str, Any], DictConfig],
    epochs: int,
) -> Optional[LRScheduler]:
    """Build optional LR scheduler (`none` or `cosine` with optional linear warmup)."""
    sched_name = str(train_cfg.get("scheduler", cfg.get("scheduler", "none")) or "none").strip().lower()
    if sched_name in ("none", "null", "constant", ""):
        return None
    if sched_name != "cosine":
        raise ValueError(
            f"Unsupported training.scheduler '{sched_name}'. Expected 'none' or 'cosine'."
        )

    warmup_epochs = max(0, int(train_cfg.get("warmup_epochs", cfg.get("warmup_epochs", 0))))
    min_lr = float(train_cfg.get("min_lr", cfg.get("min_lr", 1e-6)))
    warmup_epochs = min(warmup_epochs, max(epochs - 1, 0))
    decay_epochs = max(epochs - warmup_epochs, 1)

    def _make_lr_lambda(base_lr: float):
        min_ratio = min(min_lr / max(base_lr, 1e-12), 1.0)
        start_ratio = max(1e-2, min_ratio)

        def lr_lambda(step: int) -> float:
            if warmup_epochs > 0 and step < warmup_epochs:
                frac = step / float(warmup_epochs)
                return start_ratio + (1.0 - start_ratio) * frac
            progress = min(max(step - warmup_epochs, 0) / float(decay_epochs), 1.0)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine_factor

        return lr_lambda

    lambdas = [_make_lr_lambda(float(group["lr"])) for group in opt.param_groups]
    return LambdaLR(opt, lr_lambda=lambdas)


def _build_early_stopping(
    train_cfg: Union[Dict[str, Any], DictConfig],
    cfg: Union[Dict[str, Any], DictConfig],
) -> Optional[EarlyStopping]:
    """Instantiate EarlyStopping from config if enabled."""
    es_cfg = train_cfg.get("early_stopping", cfg.get("early_stopping", {})) or {}
    if not bool(es_cfg.get("enabled", True)):
        return None
    return EarlyStopping(
        patience=int(es_cfg.get("patience", 5)),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
        monitor=str(es_cfg.get("monitor", "val_loss")),
        mode=es_cfg.get("mode", None),
        restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
    )


def _resume_training_state(
    resume_from: Union[bool, str, Path],
    checkpoint_dir: Optional[Path],
    model: nn.Module,
    opt: Optimizer,
    early_stopping: Optional[EarlyStopping],
    device: torch.device,
    history: Dict[str, list],
) -> int:
    """Restore training state from checkpoint and return the next epoch number."""
    resume_path = resolve_checkpoint_path(resume_from, checkpoint_dir)
    ckpt = load_checkpoint(
        filepath=resume_path,
        model=model,
        optimizer=opt,
        early_stopping=early_stopping,
        device=device,
    )
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    loaded_history = ckpt.get("history")
    if isinstance(loaded_history, dict):
        for key in history:
            if key in loaded_history and isinstance(loaded_history[key], list):
                history[key] = list(loaded_history[key])
    if early_stopping is not None:
        early_stopping.early_stop = False
    print(f"Resumed training state from '{resume_path}' at epoch {start_epoch}.")
    return start_epoch


def train(
    model: nn.Module,
    opt: Optimizer,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, list]:
    """
    Full training and validation loop over batches.

    Args:
        model: PyTorch model to train.
        opt: Optimizer instance.
        train_loader: DataLoader yielding (inputs, labels) training batches.
        val_loader: Optional DataLoader yielding (inputs, labels) validation batches.
        cfg: Hydra DictConfig or dict (looks under `cfg.training` or top-level `cfg` for `epochs`).
        criterion: Loss function (defaults to nn.CrossEntropyLoss()).
        device: Target device (defaults to CUDA if available, else CPU).

    Returns:
        Dictionary containing epoch history for `train_loss`, `train_acc`, `val_loss`, and `val_acc`.
    """
    cfg = cfg or {}
    train_cfg = get_section(cfg, "training", default=cfg if is_mapping_config(cfg) else {})
    epochs = int(train_cfg.get("epochs", cfg.get("epochs", 10)))
    resolved_device = resolve_device(cfg, device=device)

    label_smoothing = float(train_cfg.get("label_smoothing", cfg.get("label_smoothing", 0.0)))
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing!r}")

    if criterion is None:
        train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        val_criterion = nn.CrossEntropyLoss()
    else:
        train_criterion = criterion
        val_criterion = criterion

    scheduler = _build_scheduler(opt, train_cfg, cfg, epochs)

    model.to(resolved_device)

    ckpt_dir_raw = train_cfg.get("checkpoint_dir", cfg.get("checkpoint_dir", "outputs/checkpoints"))
    checkpoint_dir: Optional[Path] = Path(ckpt_dir_raw) if ckpt_dir_raw else None
    resume_from = train_cfg.get("resume_from", cfg.get("resume_from", None))

    early_stopping = _build_early_stopping(train_cfg, cfg)
    history: Dict[str, list] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    start_epoch = 1

    if resume_from:
        start_epoch = _resume_training_state(
            resume_from=resume_from,
            checkpoint_dir=checkpoint_dir,
            model=model,
            opt=opt,
            early_stopping=early_stopping,
            device=resolved_device,
            history=history,
        )
        if scheduler is not None:
            for _ in range(max(start_epoch - 1, 0)):
                scheduler.step()

    metrics: Dict[str, Any] = {}
    watch_model(model, log="gradients", log_freq=100)
    log_model_summary(model)

    for epoch in range(start_epoch, epochs + 1):
        current_lr = float(opt.param_groups[0]["lr"])
        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=train_criterion,
            optimizer=opt,
            device=resolved_device,
        )
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "train/lr": current_lr,
        }

        is_best = False
        if val_loader is not None:
            val_loss, val_acc = validate(
                model=model,
                val_loader=val_loader,
                criterion=val_criterion,
                device=resolved_device,
            )
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            metrics["val/loss"] = val_loss
            metrics["val/acc"] = val_acc
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            if early_stopping is not None:
                monitored_value = val_acc if "acc" in early_stopping.monitor else val_loss
                is_best = early_stopping.step(monitored_value, model=model)
        else:
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
            )

        if checkpoint_dir is not None:
            active_run_id = get_active_run_id()
            ckpt_extra = {"wandb_run_id": active_run_id} if active_run_id else None
            save_checkpoint(
                filepath=checkpoint_dir / "latest_checkpoint.pt",
                model=model,
                optimizer=opt,
                epoch=epoch,
                history=history,
                early_stopping=early_stopping,
                extra_state=ckpt_extra,
            )
            if is_best:
                save_checkpoint(
                    filepath=checkpoint_dir / "best_checkpoint.pt",
                    model=model,
                    optimizer=opt,
                    epoch=epoch,
                    history=history,
                    early_stopping=early_stopping,
                    extra_state=ckpt_extra,
                )

        log_metrics(metrics, step=epoch)

        if scheduler is not None:
            scheduler.step()

        if early_stopping is not None and early_stopping.early_stop:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(patience={early_stopping.patience}, best {early_stopping.monitor}={early_stopping.best_score:.4f})."
            )
            break

    if (
        early_stopping is not None
        and early_stopping.restore_best_weights
        and early_stopping.best_state_dict is not None
    ):
        model.load_state_dict(early_stopping.best_state_dict)
        model.to(resolved_device)

    if is_run_active() and bool(train_cfg.get("log_artifacts", True)):
        model_name = (
            str(cfg.get("model_name", "model")).strip().lower()
            if is_mapping_config(cfg)
            else "model"
        )
        artifact_name = f"{model_name}-weights"
        save_model_to_wandb(
            model=model,
            artifact_name=artifact_name,
            metadata={"epochs": epochs, **metrics},
        )

    return history


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[float, float]:
    """Compatibility wrapper forwarding to `src.evaluation.evaluator.evaluate_on_test`."""
    from src.evaluation.evaluator import evaluate_on_test as _evaluate_on_test

    return _evaluate_on_test(
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        artifact_name=artifact_name,
        criterion=criterion,
        device=device,
        _load_wandb_fn=load_model_from_wandb,
    )


__all__ = [
    "EarlyStopping",
    "evaluate_on_test",
    "load_checkpoint",
    "load_model_from_wandb",
    "save_checkpoint",
    "save_model_to_wandb",
    "train",
    "train_one_epoch",
    "validate",
]
