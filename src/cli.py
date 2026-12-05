from pathlib import Path
import sys
from typing import Callable, Dict

from dotenv import load_dotenv
import hydra
from omegaconf import DictConfig, OmegaConf
import torch

# Ensure repo root is on sys.path whether invoked as `python src/cli.py` or `python -m src.cli`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config_utils import get_section, resolve_device
from src.data.cub200 import create_dataloaders, create_test_dataloader
from src.evaluation.evaluator import evaluate_on_test
from src.models.factory import ModelFactory
from src.tracking.wandb_tracker import finish_run, run_sweep, start_run, sweep_trial
from src.training.optimizer import OptimizerFactory
from src.training.trainer import train, validate


def review_config(cfg: DictConfig) -> None:
    """Display a structured summary of the active configuration before execution."""
    run_mode = cfg.get("run_mode", "train")
    model_name = cfg.get("model_name", "custom_cnn")
    train_cfg = get_section(cfg, "training")
    data_cfg = get_section(cfg, "data")
    tracker_cfg = get_section(cfg, "tracker")
    device = str(resolve_device(cfg))

    sep = "=" * 55
    print(f"\n{sep}")
    print("           FeatherCam Configuration Review")
    print(sep)
    print(f"  Run Mode       : {run_mode}")
    print(f"  Model          : {model_name}")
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
    es_cfg = train_cfg.get("early_stopping", {}) or {}
    if es_cfg.get("enabled", True):
        print(
            f"    Early Stop   : monitor={es_cfg.get('monitor', 'val_loss')}, "
            f"patience={es_cfg.get('patience', 5)}, min_delta={es_cfg.get('min_delta', 0.0)}"
        )
    else:
        print("    Early Stop   : disabled")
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


_RUN_MODE_HANDLERS: Dict[str, Callable[[DictConfig], None]] = {
    "train": _run_train,
    "tune": _run_tune,
    "sweep": _run_tune,
    "val": _run_validate,
    "validate": _run_validate,
    "eval": _run_validate,
    "test": _run_test,
    "evaluate": _run_test,
}


def dispatch_run_mode(cfg: DictConfig) -> None:
    """Dispatch execution based on `cfg.run_mode`."""
    run_mode = str(cfg.get("run_mode", "train")).strip().lower()
    handler = _RUN_MODE_HANDLERS.get(run_mode)
    if handler is None:
        raise ValueError(
            f"Unsupported run_mode: '{run_mode}'. Expected 'train', 'tune', 'validate', or 'test'."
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
