from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.data.color_space import lab_norm_to_rgb
from src.data.colorization import load_image_for_colorization
from src.tracking.wandb_tracker import (
    get_artifact_run_id,
    load_model_from_wandb,
    log_summary_to_run,
    resolve_artifact_ref,
)
from src.training.checkpoint import load_checkpoint
from src.visualization.colorization_viz import save_colorized_prediction


def compute_psnr(
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    max_val: float = 1.0,
) -> float:
    """Compute mean Peak Signal-to-Noise Ratio (dB) over RGB images in `[0, max_val]`."""
    pred = pred_rgb.detach()
    target = target_rgb.detach()
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1).clamp(min=1e-10)
    psnr = 10.0 * torch.log10((max_val**2) / mse)
    return float(psnr.mean().item())


def compute_mae(pred_rgb: torch.Tensor, target_rgb: torch.Tensor) -> float:
    """Compute Mean Absolute Error over RGB images in `[0, 1]`."""
    return float((pred_rgb.detach() - target_rgb.detach()).abs().mean().item())


@torch.no_grad()
def evaluate_colorization(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate a colorization model over `(l_norm, ab_norm)` batches."""
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_mae = 0.0
    total_samples = 0

    for l_norm, ab_norm in loader:
        l_norm = l_norm.to(device)
        ab_norm = ab_norm.to(device)

        pred_ab = model(l_norm)
        loss = criterion(pred_ab, ab_norm)

        pred_rgb = lab_norm_to_rgb(l_norm, pred_ab)
        target_rgb = lab_norm_to_rgb(l_norm, ab_norm)

        batch_size = l_norm.size(0)
        total_loss += float(loss.item()) * batch_size
        total_psnr += compute_psnr(pred_rgb, target_rgb) * batch_size
        total_mae += compute_mae(pred_rgb, target_rgb) * batch_size
        total_samples += batch_size

    denom = max(total_samples, 1)
    return {
        "loss": total_loss / denom,
        "psnr": total_psnr / denom,
        "mae": total_mae / denom,
    }


def _resolve_colorization_device(
    cfg: Optional[Union[Dict[str, Any], DictConfig]],
    device: Optional[Union[str, torch.device]],
) -> torch.device:
    if device is not None:
        return torch.device(device)
    color_cfg = get_section(cfg, "colorization")
    if is_mapping_config(color_cfg) and color_cfg.get("device") is not None:
        return torch.device(color_cfg.get("device"))
    return resolve_device(cfg)


def _load_colorization_weights(
    model: nn.Module,
    cfg: Union[Dict[str, Any], DictConfig],
    artifact_name: Optional[str],
    device: torch.device,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[str, Optional[str]]:
    color_cfg = get_section(cfg, "colorization")
    resume_from = (
        color_cfg.get("resume_from", cfg.get("resume_from", None))
        if is_mapping_config(cfg)
        else None
    )
    if resume_from:
        ckpt_dir = color_cfg.get("checkpoint_dir", "outputs/checkpoints/colorization")
        ckpt_path = resolve_checkpoint_path(
            resume_from,
            ckpt_dir,
            default_filename="best_checkpoint.pt",
        )
        ckpt = load_checkpoint(filepath=ckpt_path, model=model, device=device)
        raw_run_id = ckpt.get("wandb_run_id") if isinstance(ckpt, dict) else None
        run_id = str(raw_run_id).strip() if raw_run_id is not None and str(raw_run_id).strip() else None
        return str(ckpt_path), run_id

    resolved_name = artifact_name
    if resolved_name is None and is_mapping_config(cfg):
        resolved_name = cfg.get("artifact_name")
    if not resolved_name:
        encoder_name = str(color_cfg.get("encoder_name", "convnext")).strip().lower()
        resolved_name = f"colorization-{encoder_name}-weights:latest"

    artifact_ref = resolve_artifact_ref(cfg, artifact_name=resolved_name)
    loader = _load_wandb_fn or load_model_from_wandb
    loader(model=model, artifact_ref=artifact_ref, device=device)
    run_id = get_artifact_run_id(artifact_ref) if loader is load_model_from_wandb else None
    return artifact_ref, run_id


def evaluate_colorization_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Dict[str, float]:
    """
    Load trained colorizer weights (from local checkpoint or W&B artifact)
    and evaluate on `test_loader`. Returns `{"loss", "psnr", "mae"}`.
    """
    cfg = cfg or {}
    resolved_device = _resolve_colorization_device(cfg, device)
    model.to(resolved_device)
    if criterion is None:
        criterion = nn.L1Loss()

    source_label, source_run_id = _load_colorization_weights(
        model=model,
        cfg=cfg,
        artifact_name=artifact_name,
        device=resolved_device,
        _load_wandb_fn=_load_wandb_fn,
    )
    metrics = evaluate_colorization(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=resolved_device,
    )
    print(
        f"Colorization Test ({source_label}) -> "
        f"Loss: {metrics['loss']:.4f} | PSNR: {metrics['psnr']:.2f} dB | MAE: {metrics['mae']:.4f}"
    )

    tracker_cfg = get_section(cfg, "tracker")
    if bool(tracker_cfg.get("log_test_to_run", True)) and source_run_id:
        if log_summary_to_run(
            cfg=cfg,
            run_id=source_run_id,
            summary_metrics={
                "test/loss": metrics["loss"],
                "test/psnr": metrics["psnr"],
                "test/mae": metrics["mae"],
                "test/source": source_label,
            },
        ):
            print(f"Attached colorization test metrics to W&B training run '{source_run_id}'.")

    return metrics


@torch.no_grad()
def predict_colorization_image(
    model: nn.Module,
    image_path: Union[str, Path],
    output_path: Union[str, Path],
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_weights: bool = True,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[Path, Path]:
    """
    Colorize a single image and write both the colorized output and a side-by-side comparison.
    """
    cfg = cfg or {}
    resolved_device = _resolve_colorization_device(cfg, device)
    model.to(resolved_device)

    if load_weights:
        _, _ = _load_colorization_weights(
            model=model,
            cfg=cfg,
            artifact_name=artifact_name,
            device=resolved_device,
            _load_wandb_fn=_load_wandb_fn,
        )

    data_cfg = get_section(cfg, "data")
    image_size = int(data_cfg.get("image_size", 224))
    l_norm, target_rgb = load_image_for_colorization(image_path=image_path, image_size=image_size)

    model.eval()
    pred_ab = model(l_norm.unsqueeze(0).to(resolved_device))[0].cpu()

    out_target = Path(output_path)
    comp_target = out_target.with_name(f"{out_target.stem}_comparison.png")
    out_path, comp_path = save_colorized_prediction(
        l_norm=l_norm,
        pred_ab=pred_ab,
        output_path=out_target,
        comparison_path=comp_target,
        target_rgb=target_rgb,
    )
    print(f"Saved colorized image to '{out_path}' and comparison grid to '{comp_path}'.")
    return out_path, comp_path
