from pathlib import Path
import sys
from typing import Any, Callable, Dict

from dotenv import load_dotenv
import hydra
from omegaconf import DictConfig, OmegaConf
import torch

# Ensure repo root is on sys.path whether invoked as `python src/cli.py` or `python -m src.cli`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config_utils import get_section, is_mapping_config, resolve_device
from src.data.colorization import (
    create_colorization_dataloaders,
    create_colorization_test_dataloader,
)
from src.data.cub200 import create_dataloaders, create_test_dataloader
from src.evaluation.colorization_metrics import (
    evaluate_colorization,
    evaluate_colorization_on_test,
    predict_colorization_image,
)
from src.evaluation.evaluator import evaluate_on_test
from src.models.colorizer import build_colorization_model
from src.models.factory import ModelFactory
from src.tracking.wandb_tracker import finish_run, run_sweep, start_run, sweep_trial
from src.training.colorization_trainer import (
    build_colorization_criterion,
    train_colorization,
)
from src.training.optimizer import OptimizerFactory
from src.training.trainer import train, validate


def _print_early_stopping_summary(es_cfg: Any) -> None:
    es_cfg = es_cfg or {}
    if es_cfg.get("enabled", True):
        print(
            f"    Early Stop   : monitor={es_cfg.get('monitor', 'val_loss')}, "
            f"patience={es_cfg.get('patience', 5)}, min_delta={es_cfg.get('min_delta', 0.0)}"
        )
    else:
        print("    Early Stop   : disabled")


def review_config(cfg: DictConfig) -> None:
    """Display a structured summary of the active configuration before execution."""
    task = str(cfg.get("task", "classification")).strip().lower()
    run_mode = cfg.get("run_mode", "train")
    model_name = cfg.get("model_name", "custom_cnn")
    train_cfg = get_section(cfg, "training")
    color_cfg = get_section(cfg, "colorization")
    data_cfg = get_section(cfg, "data")
    tracker_cfg = get_section(cfg, "tracker")

    device_override = color_cfg.get("device") if task == "colorization" else None
    device = str(resolve_device(cfg, device=device_override))

    sep = "=" * 55
    print(f"\n{sep}")
    print("           FeatherCam Configuration Review")
    print(sep)
    print(f"  Task           : {task}")
    print(f"  Run Mode       : {run_mode}")
    if task == "classification":
        print(f"  Model          : {model_name}")
    else:
        print(f"  Encoder        : {color_cfg.get('encoder_name', 'convnext')}")
    print(f"  Device         : {device}")
    print("-" * 55)
    print("  Dataset (CUB-200-2011):")
    print(f"    Data Dir     : {data_cfg.get('data_dir', 'data')}")
    print(f"    Image Size   : {data_cfg.get('image_size', 224)}")
    print(f"    Num Workers  : {data_cfg.get('num_workers', 4)}")
    print(f"    Auto-Download: {data_cfg.get('download', True)}")
    print(f"    Val Split    : {data_cfg.get('val_split', 0.2)}")
    print(f"    Split Seed   : {data_cfg.get('seed', 42)}")
    print("-" * 55)

    if task == "colorization":
        print("  Colorization Hyperparameters:")
        print(f"    Encoder Src  : {color_cfg.get('encoder_source', 'wandb')}")
        print(f"    Enc Artifact : {color_cfg.get('encoder_artifact', 'convnext-weights:latest')}")
        print(f"    Freeze Enc   : {color_cfg.get('freeze_encoder', True)}")
        print(f"    Loss         : {color_cfg.get('loss', 'l1')}")
        print(f"    Optimizer    : {color_cfg.get('optimizer', 'AdamW')}")
        print(f"    Decoder LR   : {color_cfg.get('lr', 0.001)}")
        print(f"    Backbone LR  : {color_cfg.get('backbone_lr', 1e-5)}")
        print(f"    Weight Decay : {color_cfg.get('weight_decay', 1e-4)}")
        print(f"    Epochs       : {color_cfg.get('epochs', 20)}")
        print(f"    Batch Size   : {color_cfg.get('batch_size', 32)}")
        print(f"    Checkpoint   : {color_cfg.get('checkpoint_dir', 'outputs/checkpoints/colorization')}")
        print(f"    Resume From  : {color_cfg.get('resume_from', None)}")
        _print_early_stopping_summary(color_cfg.get("early_stopping", {}))
        print(f"    Viz Dir      : {color_cfg.get('viz_dir', 'outputs/colorization')}")
        if cfg.get("image_path"):
            print(f"    Image Path   : {cfg.get('image_path')}")
        if cfg.get("output_path"):
            print(f"    Output Path  : {cfg.get('output_path')}")
    else:
        print("  Training Hyperparameters:")
        print(f"    Optimizer    : {train_cfg.get('optimizer', 'N/A')}")
        print(f"    Head LR      : {train_cfg.get('lr', 'N/A')}")
        print(f"    Backbone LR  : {train_cfg.get('backbone_lr', 1e-5)}")
        print(f"    Weight Decay : {train_cfg.get('weight_decay', 'N/A')}")
        print(f"    Betas        : {train_cfg.get('betas', 'N/A')}")
        print(f"    Eps          : {train_cfg.get('eps', 'N/A')}")
        print(f"    Epochs       : {train_cfg.get('epochs', 'N/A')}")
        print(f"    Batch Size   : {train_cfg.get('batch_size', 'N/A')}")
        print(f"    Checkpoint   : {train_cfg.get('checkpoint_dir', 'outputs/checkpoints')}")
        print(f"    Resume From  : {train_cfg.get('resume_from', None)}")
        _print_early_stopping_summary(train_cfg.get("early_stopping", {}))

    print("-" * 55)
    print("  Experiment Tracker (W&B):")
    print(f"    Entity       : {tracker_cfg.get('entity', 'N/A')}")
    print(f"    Project      : {tracker_cfg.get('project', 'N/A')}")
    print(f"{sep}\n")


def confirm_execution(prompt: str = "Proceed with this configuration? [y/N]: ") -> bool:
    """Prompt the user for confirmation before starting the run."""
    try:
        response = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nExecution cancelled.")
        return False
    return response in ("y", "yes")


def _run_train(cfg: DictConfig) -> None:
    model = ModelFactory.create_model(cfg)
    train_loader, val_loader = create_dataloaders(cfg)
    opt = OptimizerFactory.create_optimizer(model=model, cfg=cfg.training)
    start_run(cfg, job_type="train")
    try:
        train(
            model=model,
            opt=opt,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
        )
    finally:
        finish_run()


def _run_tune(cfg: DictConfig) -> None:
    train_loader, val_loader = create_dataloaders(cfg)

    def _sweep_trial() -> None:
        with sweep_trial() as sweep_cfg:
            trial_model = ModelFactory.create_model(cfg)
            trial_train_cfg = {
                **cfg.training,
                "lr": sweep_cfg.lr,
                "weight_decay": sweep_cfg.weight_decay,
            }
            opt = OptimizerFactory.create_optimizer(model=trial_model, cfg=trial_train_cfg)
            train(
                model=trial_model,
                opt=opt,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=cfg,
            )

    run_sweep(cfg, trial_fn=_sweep_trial)


def _run_validate(cfg: DictConfig) -> None:
    model = ModelFactory.create_model(cfg)
    _, val_loader = create_dataloaders(cfg)
    device = resolve_device(cfg)
    model.to(device)
    val_loss, val_acc = validate(
        model=model,
        val_loader=val_loader,
        criterion=torch.nn.CrossEntropyLoss(),
        device=device,
    )
    print(f"Validation Loss: {val_loss:.4f} | Validation Acc: {val_acc:.4f}")


def _run_test(cfg: DictConfig) -> None:
    model = ModelFactory.create_model(cfg)
    test_loader = create_test_dataloader(cfg)
    evaluate_on_test(
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        artifact_name=cfg.get("artifact_name"),
    )


def _build_colorization_skeleton(cfg: DictConfig, device: torch.device):
    """Build a ColorizationModel without downloading classification encoder weights."""
    cfg_dict: Dict[str, Any] = (
        OmegaConf.to_container(cfg, resolve=True)
        if isinstance(cfg, DictConfig)
        else (dict(cfg) if is_mapping_config(cfg) else {})
    )
    color_cfg = dict(cfg_dict.get("colorization") or {})
    color_cfg["encoder_source"] = "none"
    cfg_dict["colorization"] = color_cfg
    return build_colorization_model(cfg_dict, device=device)


def _run_colorization_train(cfg: DictConfig) -> None:
    color_cfg = get_section(cfg, "colorization")
    device = resolve_device(cfg, device=color_cfg.get("device"))
    model = build_colorization_model(cfg, device=device)
    train_loader, val_loader = create_colorization_dataloaders(cfg)
    opt = OptimizerFactory.create_optimizer(model=model, cfg=color_cfg)
    start_run(cfg, job_type="colorization-train")
    try:
        train_colorization(
            model=model,
            opt=opt,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
        )
    finally:
        finish_run()


def _run_colorization_validate(cfg: DictConfig) -> None:
    color_cfg = get_section(cfg, "colorization")
    device = resolve_device(cfg, device=color_cfg.get("device"))
    model = build_colorization_model(cfg, device=device)
    model.to(device)
    _, val_loader = create_colorization_dataloaders(cfg)
    criterion = build_colorization_criterion(str(color_cfg.get("loss", "l1")))
    metrics = evaluate_colorization(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
    )
    print(
        f"Colorization Validation -> "
        f"Loss: {metrics['loss']:.4f} | PSNR: {metrics['psnr']:.2f} dB | MAE: {metrics['mae']:.4f}"
    )


def _run_colorization_test(cfg: DictConfig) -> None:
    color_cfg = get_section(cfg, "colorization")
    device = resolve_device(cfg, device=color_cfg.get("device"))
    model = _build_colorization_skeleton(cfg, device=device)
    test_loader = create_colorization_test_dataloader(cfg)
    criterion = build_colorization_criterion(str(color_cfg.get("loss", "l1")))
    evaluate_colorization_on_test(
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        artifact_name=cfg.get("artifact_name"),
        criterion=criterion,
        device=device,
    )


def _run_colorization_predict(cfg: DictConfig) -> None:
    image_path = cfg.get("image_path")
    if not image_path:
        raise ValueError("`image_path` must be set when running `task=colorization run_mode=predict`.")

    color_cfg = get_section(cfg, "colorization")
    default_out = Path(color_cfg.get("viz_dir", "outputs/colorization")) / f"{Path(str(image_path)).stem}_colorized.png"
    output_path = cfg.get("output_path") or str(default_out)

    device = resolve_device(cfg, device=color_cfg.get("device"))
    model = _build_colorization_skeleton(cfg, device=device)
    predict_colorization_image(
        model=model,
        image_path=image_path,
        output_path=output_path,
        cfg=cfg,
        artifact_name=cfg.get("artifact_name"),
        device=device,
    )


_TASK_HANDLERS: Dict[str, Dict[str, Callable[[DictConfig], None]]] = {
    "classification": {
        "train": _run_train,
        "tune": _run_tune,
        "sweep": _run_tune,
        "val": _run_validate,
        "validate": _run_validate,
        "eval": _run_validate,
        "test": _run_test,
        "evaluate": _run_test,
    },
    "colorization": {
        "train": _run_colorization_train,
        "val": _run_colorization_validate,
        "validate": _run_colorization_validate,
        "eval": _run_colorization_validate,
        "test": _run_colorization_test,
        "evaluate": _run_colorization_test,
        "predict": _run_colorization_predict,
        "infer": _run_colorization_predict,
    },
}


def dispatch_run_mode(cfg: DictConfig) -> None:
    """Dispatch execution based on `cfg.task` and `cfg.run_mode`."""
    task = str(cfg.get("task", "classification")).strip().lower()
    if task not in _TASK_HANDLERS:
        raise ValueError(
            f"Unsupported task: '{task}'. Expected one of {list(_TASK_HANDLERS.keys())}."
        )

    run_mode = str(cfg.get("run_mode", "train")).strip().lower()
    handler = _TASK_HANDLERS[task].get(run_mode)
    if handler is None:
        supported = list(_TASK_HANDLERS[task].keys())
        raise ValueError(
            f"Unsupported run_mode '{run_mode}' for task '{task}'. Expected one of {supported}."
        )
    handler(cfg)


@hydra.main(version_base=None, config_path="../config", config_name="main")
def feathercam(cfg: DictConfig):
    load_dotenv()
    OmegaConf.set_readonly(cfg, True)

    review_config(cfg)

    if not confirm_execution():
        print("Aborted by user.")
        return

    dispatch_run_mode(cfg)


if __name__ == "__main__":
    feathercam()
