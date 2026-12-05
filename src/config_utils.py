from pathlib import Path
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig
import torch


def is_mapping_config(cfg: Any) -> bool:
    """Return True if `cfg` is a dict or OmegaConf DictConfig."""
    return isinstance(cfg, (dict, DictConfig))


def get_section(
    cfg: Any,
    section: str,
    default: Optional[Dict[str, Any]] = None,
) -> Union[Dict[str, Any], DictConfig]:
    """Safely return a config subsection or fallback mapping."""
    fallback = {} if default is None else default
    if not is_mapping_config(cfg):
        return fallback
    value = cfg.get(section, fallback)
    return fallback if value is None else value


def resolve_device(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """Resolve target torch.device from explicit argument, config, or CUDA availability."""
    if device is not None:
        return torch.device(device)

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    if not is_mapping_config(cfg):
        return torch.device(default_device)

    train_cfg = get_section(cfg, "training")
    device_str = train_cfg.get("device", cfg.get("device", default_device))
    return torch.device(device_str)


def resolve_checkpoint_path(
    resume_from: Union[bool, str, Path],
    checkpoint_dir: Optional[Union[str, Path]],
    default_filename: str = "latest_checkpoint.pt",
) -> Path:
    """Resolve a checkpoint file path from `resume_from` (`True` or explicit path)."""
    if isinstance(resume_from, bool):
        if checkpoint_dir is None:
            raise ValueError(
                "Cannot resume with `resume_from=True` when `checkpoint_dir` is disabled."
            )
        return Path(checkpoint_dir) / default_filename
    return Path(str(resume_from))
