from typing import Any, Callable, Dict, Optional, Tuple, Union

from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.tracking.wandb_tracker import load_model_from_wandb, resolve_artifact_ref
from src.training.checkpoint import load_checkpoint
from src.training.trainer import validate


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, Any]] = None,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[float, float]:
    """
    Load a model from a local checkpoint (`resume_from`) or W&B artifact
    and evaluate it on `test_loader`. Returns `(test_loss, test_acc)`.
    """
    cfg = cfg or {}
    train_cfg = get_section(cfg, "training", default=cfg if is_mapping_config(cfg) else {})
    resolved_device = resolve_device(cfg, device=device)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    resume_from = (
        train_cfg.get("resume_from", cfg.get("resume_from", None))
        if is_mapping_config(cfg)
        else None
    )
    if resume_from:
        ckpt_dir = train_cfg.get("checkpoint_dir", "outputs/checkpoints")
        ckpt_path = resolve_checkpoint_path(
            resume_from,
            ckpt_dir,
            default_filename="best_checkpoint.pt",
        )
        load_checkpoint(filepath=ckpt_path, model=model, device=resolved_device)
        source_label = str(ckpt_path)
    else:
        artifact_ref = resolve_artifact_ref(cfg, artifact_name=artifact_name)
        loader = _load_wandb_fn or load_model_from_wandb
        loader(model=model, artifact_ref=artifact_ref, device=resolved_device)
        source_label = artifact_ref

    test_loss, test_acc = validate(
        model=model,
        val_loader=test_loader,
        criterion=criterion,
        device=resolved_device,
    )
    print(f"Test Evaluation ({source_label}) -> Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    return test_loss, test_acc
