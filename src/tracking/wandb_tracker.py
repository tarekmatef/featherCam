from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Union

from omegaconf import DictConfig, OmegaConf
import torch
from torch import nn

from src.config_utils import get_section, is_mapping_config

try:
    import wandb
except ImportError:
    wandb = None


SWEEP_METHODS = ("grid", "random", "both", "bayes")
SWEEP_SCOPES = ("arch", "optim", "all")

DEFAULT_SWEEP_CONFIG: Dict[str, Any] = {
    "method": "random",
    "metric": {"name": "val/loss", "goal": "minimize"},
    "parameters": {
        "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 3e-3},
        "weight_decay": {"distribution": "log_uniform_values", "min": 1e-3, "max": 1e-1},
    },
}

DEFAULT_GRID_SWEEP_CONFIG: Dict[str, Any] = {
    "method": "grid",
    "metric": {"name": "val/loss", "goal": "minimize"},
    "parameters": {
        "lr": {"values": [3e-4, 1e-3, 2e-3]},
        "weight_decay": {"values": [1e-2, 5e-2]},
    },
}

_CUSTOM_CNN_ARCH_PARAMETERS: Dict[str, Any] = {
    "num_blocks": {
        "values": [
            [2, 2, 2, 2],          # 4-stage (28x28, 512 ch)
            [2, 3, 4, 3],          # 4-stage deeper (28x28, 512 ch)
            [2, 3, 4, 6, 3],       # 5-stage (14x14, 1024 ch)
            [2, 3, 4, 6, 4, 3],    # 6-stage default (7x7, 2048 ch)
            [3, 4, 6, 8, 4, 3],    # 6-stage deep (7x7, 2048 ch)
        ]
    },
    "cardinality": {"values": [4, 8, 16, 32]},
    "base_width": {"values": [2, 4, 8]},
}


def build_sweep_config(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    method: str = "random",
    scope: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a W&B sweep config (`grid`, `random`, or `bayes`) for `scope`:
      - 'arch' : ResNeXt depth & breadth only (`custom_cnn`)
      - 'optim': lr & weight_decay only
      - 'all'  : optimizer params + ResNeXt arch params (for `custom_cnn`)
    """
    resolved_method = str(method).strip().lower()
    if resolved_method not in ("grid", "random", "bayes"):
        raise ValueError(
            f"Unsupported sweep method: '{method}'. Expected one of: ('grid', 'random', 'bayes')."
        )

    train_cfg = get_section(cfg, "training")
    resolved_scope = str(scope if scope is not None else train_cfg.get("sweep_scope", "all")).strip().lower()
    if resolved_scope not in SWEEP_SCOPES:
        raise ValueError(
            f"Unsupported sweep_scope: '{resolved_scope}'. Expected one of: {list(SWEEP_SCOPES)}."
        )

    base = DEFAULT_GRID_SWEEP_CONFIG if resolved_method == "grid" else DEFAULT_SWEEP_CONFIG
    model_name = (
        str(cfg.get("model_name", "custom_cnn")).strip().lower()
        if is_mapping_config(cfg)
        else "custom_cnn"
    )

    params: Dict[str, Any] = {}
    if resolved_scope in ("optim", "all"):
        params.update(base["parameters"])
    if resolved_scope in ("arch", "all"):
        if model_name == "custom_cnn":
            params.update(_CUSTOM_CNN_ARCH_PARAMETERS)
        elif resolved_scope == "arch":
            raise ValueError(
                f"sweep_scope='arch' is only supported for model_name='custom_cnn', got '{model_name}'."
            )

    return {
        "method": resolved_method,
        "metric": dict(base["metric"]),
        "parameters": params,
    }


def _format_compact_float(value: Any) -> str:
    """Format floats compactly for W&B run names (e.g. 0.001 -> '1e-3')."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    if num == 0.0:
        return "0"
    if abs(num) < 1e-2:
        mantissa, exp = f"{num:.2e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exp)}"
    return f"{num:g}"


def _dedupe_tags(items: Iterable[Any]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def build_run_name(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    job_type: str = "train",
    timestamp: Optional[str] = None,
) -> str:
    """Build a structured W&B run name from `cfg`, honoring explicit `tracker.run_name`."""
    tracker_cfg = get_section(cfg, "tracker")
    explicit_name = tracker_cfg.get("run_name")
    if explicit_name is not None and str(explicit_name).strip():
        return str(explicit_name).strip()

    ts = timestamp or datetime.now().strftime("%Y%m%d-%H%M")
    task = (
        str(cfg.get("task", "classification")).strip().lower()
        if is_mapping_config(cfg)
        else "classification"
    )

    if task == "colorization":
        color_cfg = get_section(cfg, "colorization")
        encoder = str(color_cfg.get("encoder_name", "convnext")).strip().lower()
        stage = "frozen" if bool(color_cfg.get("freeze_encoder", True)) else "ft"
        loss = str(color_cfg.get("loss", "l1")).strip().lower()
        lr = _format_compact_float(color_cfg.get("lr", 1e-3))
        epochs = int(color_cfg.get("epochs", 20))
        return f"color-{encoder}-{stage}-{loss}-lr{lr}-ep{epochs}-{ts}"

    if task == "captioning":
        cap_cfg = get_section(cfg, "captioning")
        encoder = str(cap_cfg.get("encoder_name", "convnext")).strip().lower()
        decoder = str(cap_cfg.get("decoder_type", "lstm")).strip().lower()
        stage = "frozen" if bool(cap_cfg.get("freeze_encoder", True)) else "ft"
        lr = _format_compact_float(cap_cfg.get("lr", 1e-3))
        epochs = int(cap_cfg.get("epochs", 25))
        return f"cap-{encoder}-{decoder}-{stage}-lr{lr}-ep{epochs}-{ts}"

    train_cfg = get_section(cfg, "training")
    model_name = (
        str(cfg.get("model_name", "custom_cnn")).strip().lower()
        if is_mapping_config(cfg)
        else "custom_cnn"
    )
    opt = str(train_cfg.get("optimizer", "adamw")).strip().lower()
    lr = _format_compact_float(train_cfg.get("lr", 1e-3))
    epochs = int(train_cfg.get("epochs", 10))
    return f"cls-{model_name}-{opt}-lr{lr}-ep{epochs}-{ts}"


def build_run_group(cfg: Optional[Union[Dict[str, Any], DictConfig]] = None) -> str:
    """Build a W&B group name from `cfg`, honoring explicit `tracker.group`."""
    tracker_cfg = get_section(cfg, "tracker")
    explicit_group = tracker_cfg.get("group")
    if explicit_group is not None and str(explicit_group).strip():
        return str(explicit_group).strip()

    task = (
        str(cfg.get("task", "classification")).strip().lower()
        if is_mapping_config(cfg)
        else "classification"
    )
    if task == "colorization":
        color_cfg = get_section(cfg, "colorization")
        encoder = str(color_cfg.get("encoder_name", "convnext")).strip().lower()
        return f"color-{encoder}"

    if task == "captioning":
        cap_cfg = get_section(cfg, "captioning")
        encoder = str(cap_cfg.get("encoder_name", "convnext")).strip().lower()
        decoder = str(cap_cfg.get("decoder_type", "lstm")).strip().lower()
        return f"cap-{encoder}-{decoder}"

    model_name = (
        str(cfg.get("model_name", "custom_cnn")).strip().lower()
        if is_mapping_config(cfg)
        else "custom_cnn"
    )
    return f"cls-{model_name}"


def build_run_tags(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    job_type: str = "train",
) -> List[str]:
    """Build deduplicated W&B tags from task/model config plus `tracker.tags`."""
    tracker_cfg = get_section(cfg, "tracker")
    task = (
        str(cfg.get("task", "classification")).strip().lower()
        if is_mapping_config(cfg)
        else "classification"
    )

    if task == "colorization":
        color_cfg = get_section(cfg, "colorization")
        auto_tags = [
            task,
            str(color_cfg.get("encoder_name", "convnext")).strip().lower(),
            str(color_cfg.get("optimizer", "adamw")).strip().lower(),
            str(color_cfg.get("loss", "l1")).strip().lower(),
            "frozen" if bool(color_cfg.get("freeze_encoder", True)) else "finetune",
        ]
    elif task == "captioning":
        cap_cfg = get_section(cfg, "captioning")
        auto_tags = [
            task,
            str(cap_cfg.get("encoder_name", "convnext")).strip().lower(),
            str(cap_cfg.get("decoder_type", "lstm")).strip().lower(),
            str(cap_cfg.get("optimizer", "adamw")).strip().lower(),
            str(cap_cfg.get("caption_sampling", "random")).strip().lower(),
            "frozen" if bool(cap_cfg.get("freeze_encoder", True)) else "finetune",
        ]
    else:
        train_cfg = get_section(cfg, "training")
        model_name = (
            str(cfg.get("model_name", "custom_cnn")).strip().lower()
            if is_mapping_config(cfg)
            else "custom_cnn"
        )
        auto_tags = [
            task,
            model_name,
            str(train_cfg.get("optimizer", "adamw")).strip().lower(),
        ]

    extra_tags = tracker_cfg.get("tags") or []
    return _dedupe_tags([*auto_tags, *extra_tags])


def is_run_active() -> bool:
    """Return True if wandb is available and has an active run."""
    return wandb is not None and getattr(wandb, "run", None) is not None


def get_active_run_id() -> Optional[str]:
    """Return the active W&B run ID, or None if no run is active."""
    if is_run_active() and getattr(wandb.run, "id", None):
        return str(wandb.run.id)
    return None


def start_run(
    cfg: Union[Dict[str, Any], DictConfig],
    job_type: str,
    run_id: Optional[str] = None,
    resume: Optional[str] = None,
):
    """Initialize (or resume) a W&B run with structured naming, group, and tags."""
    if wandb is None:
        raise ImportError("wandb is not installed.")

    tracker_cfg = get_section(cfg, "tracker")
    resolved_cfg = (
        OmegaConf.to_container(cfg, resolve=True)
        if isinstance(cfg, DictConfig)
        else (dict(cfg) if is_mapping_config(cfg) else {})
    )

    init_kwargs: Dict[str, Any] = {
        "entity": tracker_cfg.get("entity"),
        "project": tracker_cfg.get("project"),
        "job_type": job_type,
        "group": build_run_group(cfg),
        "tags": build_run_tags(cfg, job_type=job_type),
        "config": resolved_cfg,
    }

    notes = tracker_cfg.get("notes")
    if notes is not None and str(notes).strip():
        init_kwargs["notes"] = str(notes).strip()

    explicit_name = tracker_cfg.get("run_name")
    if run_id:
        init_kwargs["id"] = str(run_id)
        init_kwargs["resume"] = resume or "allow"
        if explicit_name is not None and str(explicit_name).strip():
            init_kwargs["name"] = str(explicit_name).strip()
    else:
        init_kwargs["name"] = build_run_name(cfg, job_type=job_type)
        if resume:
            init_kwargs["resume"] = resume

    return wandb.init(**init_kwargs)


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


def log_model_summary(model: nn.Module) -> Dict[str, int]:
    """Compute and log total & learnable parameter counts to the active W&B run summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stats = {
        "model/total_params": int(total_params),
        "model/trainable_params": int(trainable_params),
    }
    if is_run_active():
        summary = getattr(wandb.run, "summary", None)
        if summary is not None:
            summary.update(stats)
    return stats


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

    artifact_metadata = dict(metadata or {})
    if getattr(wandb.run, "id", None):
        artifact_metadata["wandb_run_id"] = str(wandb.run.id)
    if getattr(wandb.run, "name", None):
        artifact_metadata["wandb_run_name"] = str(wandb.run.name)

    with tempfile.TemporaryDirectory() as tmpdir:
        weight_path = Path(tmpdir) / filename
        torch.save(model.state_dict(), weight_path)
        artifact = wandb.Artifact(name=artifact_name, type="model", metadata=artifact_metadata)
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


def get_artifact_run_id(artifact_ref: str) -> Optional[str]:
    """Return the originating W&B run ID for `artifact_ref`, or None if unavailable."""
    if wandb is None:
        return None
    try:
        artifact = wandb.Api().artifact(artifact_ref, type="model")
        meta = getattr(artifact, "metadata", None) or {}
        if meta.get("wandb_run_id"):
            return str(meta["wandb_run_id"])
        logged_by = artifact.logged_by()
        if logged_by is not None and getattr(logged_by, "id", None):
            return str(logged_by.id)
    except Exception:
        return None
    return None


def log_summary_to_run(
    cfg: Optional[Union[Dict[str, Any], DictConfig]],
    run_id: str,
    summary_metrics: Dict[str, Any],
) -> bool:
    """Update summary metrics on an existing W&B run without creating a separate run."""
    if wandb is None or not run_id:
        return False

    tracker_cfg = get_section(cfg, "tracker")
    entity = tracker_cfg.get("entity", "feathercam")
    project = tracker_cfg.get("project", "feathercam-cnn")
    try:
        run = wandb.Api().run(f"{entity}/{project}/{run_id}")
        run.summary.update(summary_metrics)
        run.update()
        return True
    except Exception as exc:
        print(f"Warning: could not attach summary metrics to W&B run '{run_id}': {exc}")
        return False


def resolve_sweep_project(cfg: Optional[Union[Dict[str, Any], DictConfig]] = None) -> Optional[str]:
    """Resolve the dedicated W&B project for sweeps (defaults to `<project>-sweeps`)."""
    tracker_cfg = get_section(cfg, "tracker")
    explicit_sweep_project = tracker_cfg.get("sweep_project")
    if explicit_sweep_project is not None and str(explicit_sweep_project).strip():
        return str(explicit_sweep_project).strip()
    base_project = tracker_cfg.get("project")
    if base_project is not None and str(base_project).strip():
        return f"{str(base_project).strip()}-sweeps"
    return None


def run_sweep(
    cfg: Union[Dict[str, Any], DictConfig],
    trial_fn: Callable[[], None],
    sweep_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Create and run W&B sweep agent(s) for `trial_fn` in an isolated sweep project."""
    if wandb is None:
        raise ImportError("wandb is not installed.")

    tracker_cfg = get_section(cfg, "tracker")
    train_cfg = get_section(cfg, "training")
    entity = tracker_cfg.get("entity")
    project = resolve_sweep_project(cfg)
    count = int(train_cfg.get("sweep_count", 10))

    if sweep_cfg is not None:
        sweep_configs = [sweep_cfg]
    else:
        sweep_method = str(train_cfg.get("sweep_method", "both")).strip().lower()
        if sweep_method not in SWEEP_METHODS:
            raise ValueError(
                f"Unsupported sweep_method: '{sweep_method}'. "
                f"Supported options are: {list(SWEEP_METHODS)}"
            )
        methods = ("grid", "random") if sweep_method == "both" else (sweep_method,)
        sweep_configs = [build_sweep_config(cfg, method=m) for m in methods]

    for active_sweep_cfg in sweep_configs:
        sweep_id = wandb.sweep(
            sweep=active_sweep_cfg,
            entity=entity,
            project=project,
        )
        wandb.agent(
            sweep_id,
            function=trial_fn,
            entity=entity,
            project=project,
            count=count,
        )


@contextmanager
def sweep_trial(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
) -> Iterator[Any]:
    """Context manager for a single W&B sweep trial, yielding `wandb.config`."""
    if wandb is None:
        raise ImportError("wandb is not installed.")

    task = (
        str(cfg.get("task", "classification")).strip().lower()
        if is_mapping_config(cfg)
        else "classification"
    )
    model_name = (
        str(cfg.get("model_name", "custom_cnn")).strip().lower()
        if is_mapping_config(cfg)
        else "custom_cnn"
    )
    tracker_cfg = get_section(cfg, "tracker")
    explicit_group = tracker_cfg.get("group")
    group = (
        str(explicit_group).strip()
        if explicit_group is not None and str(explicit_group).strip()
        else f"sweep-{model_name}"
    )

    with wandb.init(job_type="sweep", group=group) as run:
        if run is not None:
            parts = [f"sweep-{model_name}"]
            num_blocks = getattr(wandb.config, "num_blocks", None)
            if num_blocks is not None:
                parts.append("b" + "x".join(str(b) for b in num_blocks))
            cardinality = getattr(wandb.config, "cardinality", None)
            if cardinality is not None:
                parts.append(f"c{cardinality}")
            base_width = getattr(wandb.config, "base_width", None)
            if base_width is not None:
                parts.append(f"w{base_width}")
            lr = getattr(wandb.config, "lr", None)
            wd = getattr(wandb.config, "weight_decay", None)
            if lr is not None:
                parts.append(f"lr{_format_compact_float(lr)}")
            if wd is not None:
                parts.append(f"wd{_format_compact_float(wd)}")
            if len(parts) > 1:
                run.name = "-".join(parts)
            existing_tags = list(getattr(run, "tags", ()) or ())
            run.tags = tuple(_dedupe_tags([*existing_tags, task, model_name, "sweep"]))
        yield wandb.config
