from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
from torch import nn
from torch.optim import Optimizer

from src.training.early_stopping import EarlyStopping


def save_checkpoint(
    filepath: Union[str, Path],
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    history: Dict[str, list],
    early_stopping: Optional[EarlyStopping] = None,
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Atomically save full training state checkpoint to `filepath` for error recovery.
    """
    target_path = Path(filepath)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    state: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
    }
    if early_stopping is not None:
        state["early_stopping"] = early_stopping.state_dict()
        state["best_score"] = early_stopping.best_score
    if extra_state:
        state.update(extra_state)

    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(target_path)
    return target_path


def load_checkpoint(
    filepath: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    early_stopping: Optional[EarlyStopping] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """
    Load training state checkpoint from `filepath` into `model`, `optimizer`,
    and `early_stopping`. Returns the loaded checkpoint dictionary.
    """
    ckpt_path = Path(filepath)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found at '{ckpt_path}'.")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
        except ValueError as exc:
            print(
                f"[Checkpoint] Skipping optimizer state restore ({exc}); "
                "continuing with fresh optimizer state (e.g. encoder unfrozen for Stage 2)."
            )

    if early_stopping is not None and "early_stopping" in checkpoint:
        early_stopping.load_state_dict(checkpoint["early_stopping"])

    return checkpoint


def peek_checkpoint_run_id(filepath: Union[str, Path]) -> Optional[str]:
    """Return the W&B run ID stored in `filepath`, or None if missing/absent."""
    ckpt_path = Path(filepath)
    if not ckpt_path.exists():
        return None
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    run_id = checkpoint.get("wandb_run_id") if isinstance(checkpoint, dict) else None
    if run_id is not None and str(run_id).strip():
        return str(run_id).strip()
    return None
