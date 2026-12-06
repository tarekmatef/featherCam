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
from src.tracking.wandb_tracker import (
    get_artifact_run_id,
    load_model_from_wandb,
    log_summary_to_run,
    resolve_artifact_ref,
)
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
    source_run_id: Optional[str] = None
    if resume_from:
        ckpt_dir = train_cfg.get("checkpoint_dir", "outputs/checkpoints")
        ckpt_path = resolve_checkpoint_path(
            resume_from,
            ckpt_dir,
            default_filename="best_checkpoint.pt",
        )
        ckpt = load_checkpoint(filepath=ckpt_path, model=model, device=resolved_device)
        source_label = str(ckpt_path)
        raw_run_id = ckpt.get("wandb_run_id") if isinstance(ckpt, dict) else None
        if raw_run_id is not None and str(raw_run_id).strip():
            source_run_id = str(raw_run_id).strip()
    else:
        artifact_ref = resolve_artifact_ref(cfg, artifact_name=artifact_name)
        loader = _load_wandb_fn or load_model_from_wandb
        loader(model=model, artifact_ref=artifact_ref, device=resolved_device)
        source_label = artifact_ref
        if loader is load_model_from_wandb:
            source_run_id = get_artifact_run_id(artifact_ref)

    test_loss, test_acc = validate(
        model=model,
        val_loader=test_loader,
        criterion=criterion,
        device=resolved_device,
    )
    print(f"Test Evaluation ({source_label}) -> Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

    tracker_cfg = get_section(cfg, "tracker")
    if bool(tracker_cfg.get("log_test_to_run", True)) and source_run_id:
        if log_summary_to_run(
            cfg=cfg,
            run_id=source_run_id,
            summary_metrics={
                "test/loss": test_loss,
                "test/acc": test_acc,
                "test/source": source_label,
            },
        ):
            print(f"Attached test metrics to W&B training run '{source_run_id}'.")

    return test_loss, test_acc
