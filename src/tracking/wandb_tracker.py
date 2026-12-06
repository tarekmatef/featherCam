from contextlib import contextmanager
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, Iterator, Optional, Union

from omegaconf import DictConfig, OmegaConf
import torch
from torch import nn

from src.config_utils import get_section, is_mapping_config

try:
    import wandb
except ImportError:
    wandb = None


DEFAULT_SWEEP_CONFIG: Dict[str, Any] = {
    "method": "bayes",
    "metric": {"name": "val/loss", "goal": "minimize"},
    "parameters": {
        "lr": {"distribution": "log_uniform_values", "min": 1e-5, "max": 1e-2},
        "weight_decay": {"distribution": "log_uniform_values", "min": 1e-5, "max": 1e-1},
    },
}


def is_run_active() -> bool:
    """Return True if wandb is available and has an active run."""
    return wandb is not None and getattr(wandb, "run", None) is not None


def start_run(
    cfg: Union[Dict[str, Any], DictConfig],
    job_type: str,
):
    """Initialize a W&B run from `cfg`."""
    if wandb is None:
        raise ImportError("wandb is not installed.")

    tracker_cfg = get_section(cfg, "tracker")
    resolved_cfg = (
        OmegaConf.to_container(cfg, resolve=True)
        if isinstance(cfg, DictConfig)
        else (dict(cfg) if is_mapping_config(cfg) else {})
    )
    return wandb.init(
        entity=tracker_cfg.get("entity"),
        project=tracker_cfg.get("project"),
        job_type=job_type,
        config=resolved_cfg,
    )


def finish_run() -> None:
    """Finish the active W&B run if wandb is installed."""
    if wandb is not None:
        wandb.finish()


def watch_model(
    model: nn.Module,
    log: str = "gradients",
    log_freq: int = 100,
) -> None:
    """Watch model gradients/parameters when a W&B run is active."""
    if is_run_active():
        wandb.watch(model, log=log, log_freq=log_freq)


def log_metrics(
    metrics: Dict[str, Any],
    step: Optional[int] = None,
) -> None:
    """Log metrics to W&B when a run is active."""
    if is_run_active():
        wandb.log(metrics, step=step)


def log_image(
    key: str,
    image_path: Union[str, Path],
    step: Optional[int] = None,
    caption: Optional[str] = None,
) -> None:
    """Log an image file to W&B when a run is active."""
    if is_run_active():
        wandb.log({key: wandb.Image(str(image_path), caption=caption)}, step=step)


def resolve_artifact_ref(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
) -> str:
    """
    Resolve a W&B model artifact reference into `<entity>/<project>/<artifact>:<version>`.
    """
    if artifact_name is None and is_mapping_config(cfg):
        artifact_name = cfg.get("artifact_name")

    if not artifact_name:
        model_name = (
            str(cfg.get("model_name", "custom_cnn")).strip().lower()
            if is_mapping_config(cfg)
            else "custom_cnn"
        )
        artifact_name = f"{model_name}-weights:latest"
    else:
        artifact_name = str(artifact_name).strip()
        if ":" not in artifact_name:
            if not artifact_name.endswith("-weights") and "/" not in artifact_name:
                artifact_name = f"{artifact_name}-weights:latest"
            else:
                artifact_name = f"{artifact_name}:latest"

    if "/" not in artifact_name:
        tracker_cfg = get_section(cfg, "tracker")
        entity = tracker_cfg.get("entity", "feathercam")
        project = tracker_cfg.get("project", "feathercam-cnn")
        return f"{entity}/{project}/{artifact_name}"
    return artifact_name


def save_model_to_wandb(
    model: nn.Module,
    artifact_name: str = "model-weights",
    filename: str = "model_weights.pt",
    metadata: Optional[Dict[str, Any]] = None,
):
    """Save `model.state_dict()` and upload it as a W&B model artifact on the active run."""
    if not is_run_active():
        raise RuntimeError("An active wandb.run is required to log model weights to W&B.")

    with tempfile.TemporaryDirectory() as tmpdir:
        weight_path = Path(tmpdir) / filename
        torch.save(model.state_dict(), weight_path)
        artifact = wandb.Artifact(name=artifact_name, type="model", metadata=metadata or {})
        artifact.add_file(str(weight_path), name=filename)
        logged_artifact = wandb.run.log_artifact(artifact)
        logged_artifact.wait()
        return logged_artifact


def load_model_from_wandb(
    model: nn.Module,
    artifact_ref: str,
    filename: str = "model_weights.pt",
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """
    Download model weights from a W&B artifact and load them into `model`.

    Args:
        model: Uninitialized or freshly created nn.Module of matching architecture.
        artifact_ref: Full W&B artifact path, e.g. 'entity/project/artifact_name:version'.
        filename: Name of the weights file inside the artifact.
        device: Device to map loaded tensors onto.
    """
    if wandb is None:
        raise ImportError("wandb is not installed.")

    api = wandb.Api()
    artifact = api.artifact(artifact_ref, type="model")
    with tempfile.TemporaryDirectory() as tmpdir:
        artifact_dir = Path(artifact.download(root=tmpdir))
        state_dict = torch.load(artifact_dir / filename, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    model.to(device)
    return model


def run_sweep(
    cfg: Union[Dict[str, Any], DictConfig],
    trial_fn: Callable[[], None],
    sweep_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Create and run a W&B sweep agent for `trial_fn`."""
    if wandb is None:
        raise ImportError("wandb is not installed.")

    tracker_cfg = get_section(cfg, "tracker")
    train_cfg = get_section(cfg, "training")
    entity = tracker_cfg.get("entity")
    project = tracker_cfg.get("project")
    sweep_id = wandb.sweep(
        sweep=sweep_cfg or DEFAULT_SWEEP_CONFIG,
        entity=entity,
        project=project,
    )
    wandb.agent(
        sweep_id,
        function=trial_fn,
        entity=entity,
        project=project,
        count=int(train_cfg.get("sweep_count", 10)),
    )


@contextmanager
def sweep_trial() -> Iterator[Any]:
    """Context manager for a single W&B sweep trial, yielding `wandb.config`."""
    if wandb is None:
        raise ImportError("wandb is not installed.")
    with wandb.init():
        yield wandb.config
