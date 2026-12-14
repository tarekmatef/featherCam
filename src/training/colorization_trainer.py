from pathlib import Path
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.evaluation.colorization_metrics import evaluate_colorization
from src.tracking.wandb_tracker import (
    get_active_run_id,
    is_run_active,
    log_image,
    log_metrics,
    save_model_to_wandb,
    watch_model,
)
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.visualization.colorization_viz import save_colorization_grid


_COLORIZATION_LOSSES = {
    "l1": nn.L1Loss,
    "smooth_l1": nn.SmoothL1Loss,
    "mse": nn.MSELoss,
}


def build_colorization_criterion(loss_name: str = "l1") -> nn.Module:
    """Instantiate a pixel-space colorization loss from `loss_name`."""
    key = str(loss_name).strip().lower()
    if key not in _COLORIZATION_LOSSES:
        raise ValueError(
            f"Unsupported colorization loss: '{loss_name}'. "
            f"Supported options are: {list(_COLORIZATION_LOSSES.keys())}"
        )
    return _COLORIZATION_LOSSES[key]()


def train_colorization_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> float:
    """Run one colorization training epoch over `(l_norm, ab_norm)` batches."""
    model.train()
    running_loss = 0.0
    total = 0

    for l_norm, ab_norm in train_loader:
        l_norm = l_norm.to(device)
        ab_norm = ab_norm.to(device)

        optimizer.zero_grad()
        pred_ab = model(l_norm)
        loss = criterion(pred_ab, ab_norm)
        loss.backward()
        optimizer.step()

        batch_size = l_norm.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

    return running_loss / max(total, 1)


def _build_colorization_early_stopping(
    color_cfg: Union[Dict[str, Any], DictConfig],
    cfg: Union[Dict[str, Any], DictConfig],
) -> Optional[EarlyStopping]:
    es_cfg = color_cfg.get("early_stopping", cfg.get("early_stopping", {})) or {}
    if not bool(es_cfg.get("enabled", True)):
        return None
    return EarlyStopping(
        patience=int(es_cfg.get("patience", 5)),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
        monitor=str(es_cfg.get("monitor", "val_loss")),
        mode=es_cfg.get("mode", None),
        restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
    )


def _resume_colorization_state(
    resume_from: Union[bool, str, Path],
    checkpoint_dir: Optional[Path],
    model: nn.Module,
    opt: Optimizer,
    early_stopping: Optional[EarlyStopping],
    device: torch.device,
    history: Dict[str, list],
) -> int:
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
    print(f"Resumed colorization training state from '{resume_path}' at epoch {start_epoch}.")
    return start_epoch


def _select_monitored_metric(monitor: str, val_metrics: Dict[str, float]) -> float:
    lowered = monitor.lower()
    if "psnr" in lowered:
        return val_metrics["psnr"]
    if "mae" in lowered:
        return val_metrics["mae"]
    return val_metrics["loss"]


@torch.no_grad()
def _save_validation_grid(
    model: nn.Module,
    val_loader: DataLoader,
    viz_dir: Path,
    epoch: int,
    max_samples: int,
    device: torch.device,
) -> Optional[Path]:
    batch = next(iter(val_loader), None)
    if batch is None:
        return None
    l_vis, ab_vis = batch
    model.eval()
    pred_vis = model(l_vis.to(device)).cpu()
    grid_path = save_colorization_grid(
        l_batch=l_vis,
        pred_ab_batch=pred_vis,
        target_ab_batch=ab_vis,
        output_path=viz_dir / f"epoch_{epoch:03d}.png",
        max_samples=max_samples,
    )
    log_image("val/colorization_samples", grid_path, step=epoch, caption=f"Epoch {epoch}")
    return grid_path


def train_colorization(
    model: nn.Module,
    opt: Optimizer,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, list]:
    """
    Full training and validation loop for CIE Lab image colorization.
    Returns history for `train_loss`, `val_loss`, `val_psnr`, and `val_mae`.
    """
    cfg = cfg or {}
    color_cfg = get_section(cfg, "colorization", default=cfg if is_mapping_config(cfg) else {})
    epochs = int(color_cfg.get("epochs", cfg.get("epochs", 20)))

    explicit_device = device if device is not None else color_cfg.get("device")
    resolved_device = resolve_device(cfg, device=explicit_device)

    if criterion is None:
        loss_name = str(color_cfg.get("loss", cfg.get("loss", "l1")))
        criterion = build_colorization_criterion(loss_name)

    model.to(resolved_device)

    ckpt_dir_raw = color_cfg.get(
        "checkpoint_dir", cfg.get("checkpoint_dir", "outputs/checkpoints/colorization")
    )
    checkpoint_dir: Optional[Path] = Path(ckpt_dir_raw) if ckpt_dir_raw else None
    resume_from = color_cfg.get("resume_from", cfg.get("resume_from", None))

    viz_dir_raw = color_cfg.get("viz_dir", cfg.get("viz_dir", "outputs/colorization"))
    viz_dir: Optional[Path] = Path(viz_dir_raw) if viz_dir_raw else None
    viz_every = int(color_cfg.get("viz_every", cfg.get("viz_every", 2)))
    viz_samples = int(color_cfg.get("viz_samples", cfg.get("viz_samples", 4)))

    early_stopping = _build_colorization_early_stopping(color_cfg, cfg)
    history: Dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_mae": [],
    }
    start_epoch = 1

    if resume_from:
        start_epoch = _resume_colorization_state(
            resume_from=resume_from,
            checkpoint_dir=checkpoint_dir,
            model=model,
            opt=opt,
            early_stopping=early_stopping,
            device=resolved_device,
            history=history,
        )

    metrics: Dict[str, Any] = {}
    watch_model(model, log="gradients", log_freq=100)

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_colorization_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=opt,
            device=resolved_device,
        )
        history["train_loss"].append(train_loss)
        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
        }

        is_best = False
        if val_loader is not None:
            val_metrics = evaluate_colorization(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=resolved_device,
            )
            history["val_loss"].append(val_metrics["loss"])
            history["val_psnr"].append(val_metrics["psnr"])
            history["val_mae"].append(val_metrics["mae"])
            metrics["val/loss"] = val_metrics["loss"]
            metrics["val/psnr"] = val_metrics["psnr"]
            metrics["val/mae"] = val_metrics["mae"]
            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                f"Val PSNR: {val_metrics['psnr']:.2f} dB | Val MAE: {val_metrics['mae']:.4f}"
            )

            if early_stopping is not None:
                monitored_value = _select_monitored_metric(early_stopping.monitor, val_metrics)
                is_best = early_stopping.step(monitored_value, model=model)

            if viz_dir is not None and viz_every > 0 and (epoch % viz_every == 0 or epoch == epochs):
                _save_validation_grid(
                    model=model,
                    val_loader=val_loader,
                    viz_dir=viz_dir,
                    epoch=epoch,
                    max_samples=viz_samples,
                    device=resolved_device,
                )
        else:
            print(f"Epoch [{epoch}/{epochs}] Train Loss: {train_loss:.4f}")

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

    if is_run_active():
        encoder_name = str(color_cfg.get("encoder_name", "convnext")).strip().lower()
        artifact_name = f"colorization-{encoder_name}-weights"
        save_model_to_wandb(
            model=model,
            artifact_name=artifact_name,
            metadata={"task": "colorization", "epochs": epochs, **metrics},
        )

    return history
