from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional, Tuple, Union

from dotenv import load_dotenv
import hydra
from omegaconf import DictConfig, OmegaConf
import torch

# Ensure repo root is on sys.path whether invoked as `python src/cli.py` or `python -m src.cli`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.data.captioning import (
    create_captioning_dataloaders,
    create_captioning_test_dataloader,
)
from src.data.colorization import (
    create_colorization_dataloaders,
    create_colorization_test_dataloader,
)
from src.data.cub200 import (
    create_dataloaders,
    create_test_dataloader,
    get_cub200_transforms,
)
from src.evaluation.captioning_metrics import (
    evaluate_captioning,
    evaluate_captioning_on_test,
    peek_captioning_vocab,
    predict_caption_image,
)
from src.evaluation.colorization_metrics import (
    evaluate_colorization,
    evaluate_colorization_on_test,
    predict_colorization_image,
)
from src.evaluation.evaluator import evaluate_on_test
from src.models.captioner import build_captioning_model
from src.models.colorizer import build_colorization_model
from src.models.factory import ModelFactory
from src.tracking.wandb_tracker import (
    build_run_group,
    build_run_name,
    build_run_tags,
    finish_run,
    load_model_from_wandb,
    resolve_artifact_ref,
    resolve_sweep_project,
    run_sweep,
    start_run,
    sweep_trial,
)
from src.training.captioning_trainer import train_captioning
from src.training.checkpoint import load_checkpoint, peek_checkpoint_run_id
from src.visualization.gradcam import (
    GradCAM,
    generate_gradcam_report,
    load_cub_class_names,
    save_gradcam_single,
)
from src.training.colorization_trainer import (
    build_colorization_criterion,
    train_colorization,
)
from src.training.optimizer import OptimizerFactory
from src.training.trainer import train, validate

COLORIZATION_ENCODERS: Tuple[str, ...] = ("convnext", "mock")
COLORIZATION_ENCODER_SOURCES: Tuple[str, ...] = ("wandb", "checkpoint", "pretrained", "none")
COLORIZATION_LOSSES: Tuple[str, ...] = ("l1", "smooth_l1", "mse")
CAPTIONING_DECODERS: Tuple[str, ...] = ("lstm",)
CAPTIONING_SAMPLING: Tuple[str, ...] = ("random", "all")


def format_options_help() -> str:
    """Return a readable summary of valid CLI options and Hydra override examples."""
    tasks = " | ".join(_TASK_HANDLERS.keys())
    models = " | ".join(ModelFactory.available_models())
    optimizers = " | ".join(OptimizerFactory.available_optimizers())
    enc_names = " | ".join(COLORIZATION_ENCODERS)
    enc_sources = " | ".join(COLORIZATION_ENCODER_SOURCES)
    losses = " | ".join(COLORIZATION_LOSSES)

    lines = [
        "=" * 64,
        "                 FeatherCam CLI Options Guide",
        "=" * 64,
        "How to change any option:",
        "  Pass Hydra overrides as key=value arguments after src/cli.py.",
        "  Example: python src/cli.py task=colorization colorization.loss=mse",
        "",
        "Top-level overrides:",
        f"  task=<val>            {tasks}",
        "  run_mode=<val>        classification: train | tune | validate | test | gradcam",
        "                        colorization:   train | validate | test | predict",
        "                        captioning:     train | validate | test | predict",
        f"  model_name=<val>      {models}   (classification)",
        "  artifact_name=<ref>   W&B artifact name/ref   (test / predict)",
        "  image_path=<path>     Input image path        (colorization / captioning predict)",
        "  output_path=<path>    Output image path       (colorization / captioning predict)",
        "",
        "Classification overrides (task=classification):",
        f"  training.optimizer=<val>              {optimizers}",
        "  training.lr=<float>                   LR (full model for custom_cnn, head for convnext; default: 0.001)",
        "  training.backbone_lr=<float|null>     Backbone LR (null = lr for custom_cnn, 1e-5 for convnext)",
        "  training.epochs=<int>                 Number of epochs (default: 10)",
        "  training.batch_size=<int>             Batch size (default: 32)",
        "  training.resume_from=<bool|path>      null | true | <path/to/ckpt.pt>",
        "  training.early_stopping.monitor=<m>   val_loss | val_acc",
        "  training.sweep_method=<val>           grid | random | both | bayes (default: both)",
        "  training.sweep_scope=<val>            arch | optim | all (default: all)",
        "  training.sweep_count=<int>            Trials per sweep method (default: 10)",
        "  model.num_blocks=[b1,b2,...]          FeatherNext blocks per stage (depth)",
        "  model.cardinality=<int>               FeatherNext grouped conv groups (breadth)",
        "  model.base_width=<int>                FeatherNext channels per group in stage 0",
        "  model.base_channels=<int>             FeatherNext stem/stage 0 channels (default: 64)",
        "",
        "Colorization overrides (task=colorization):",
        f"  colorization.encoder_name=<val>       {enc_names}",
        f"  colorization.encoder_source=<val>     {enc_sources}",
        "  colorization.encoder_artifact=<ref>   e.g. convnext-weights:latest",
        "  colorization.freeze_encoder=<bool>    true (decoder only) | false (fine-tune)",
        f"  colorization.loss=<val>               {losses}",
        f"  colorization.optimizer=<val>          {optimizers}",
        "  colorization.lr=<float>               Decoder LR (default: 0.001)",
        "  colorization.backbone_lr=<float>      Unfrozen encoder LR (default: 1e-5)",
        "  colorization.epochs=<int>             Number of epochs (default: 20)",
        "  colorization.batch_size=<int>         Batch size (default: 32)",
        "  colorization.resume_from=<bool|path>  null | true | <path/to/ckpt.pt>",
        "  colorization.early_stopping.monitor   val_loss | val_psnr | val_mae",
        "",
        "Captioning overrides (task=captioning):",
        f"  captioning.encoder_name=<val>         {enc_names}",
        f"  captioning.encoder_source=<val>       {enc_sources}",
        "  captioning.encoder_artifact=<ref>     e.g. convnext-weights:latest",
        f"  captioning.decoder_type=<val>         {' | '.join(CAPTIONING_DECODERS)}",
        f"  captioning.caption_sampling=<val>     {' | '.join(CAPTIONING_SAMPLING)}",
        "  captioning.freeze_encoder=<bool>      true (frozen) | false",
        f"  captioning.optimizer=<val>            {optimizers}",
        "  captioning.lr=<float>                 Decoder LR (default: 0.001)",
        "  captioning.epochs=<int>               Number of epochs (default: 25)",
        "  captioning.batch_size=<int>           Batch size (default: 32)",
        "  captioning.resume_from=<bool|path>    null | true | <path/to/ckpt.pt>",
        "  captioning.early_stopping.monitor     val_loss | val_bleu4 | val_rouge_l",
        "",
        "Experiment Tracker (tracker.*):",
        "  tracker.sweep_project=<str>           Isolated W&B project for sweeps (null = <project>-sweeps)",
        "  tracker.run_name=<str>                Custom W&B run name (null = auto)",
        "  tracker.group=<str>                   W&B group (null = cls-<model> / color-<enc>)",
        "  tracker.tags=[t1,t2]                  Extra W&B tags merged with auto tags",
        "  tracker.notes=<str>                   Optional W&B run notes",
        "  tracker.log_test_to_run=<bool>        Attach test/* metrics to training run (true)",
        "",
        "Common commands:",
        "  python src/cli.py model_name=convnext training.epochs=20",
        "  python src/cli.py task=colorization",
        "  python src/cli.py task=colorization colorization.freeze_encoder=false colorization.resume_from=true",
        "  python src/cli.py task=colorization run_mode=test",
        "  python src/cli.py task=colorization run_mode=predict image_path=bird.jpg output_path=out.png",
        "  python src/cli.py --help              Show active Hydra config & help",
        "=" * 64,
    ]
    return "\n".join(lines)


def _print_early_stopping_summary(es_cfg: Any, monitor_choices: str) -> None:
    es_cfg = es_cfg or {}
    if es_cfg.get("enabled", True):
        print(
            f"    Early Stop   : monitor={es_cfg.get('monitor', 'val_loss')} [{monitor_choices}], "
            f"patience={es_cfg.get('patience', 5)}, min_delta={es_cfg.get('min_delta', 0.0)}"
        )
    else:
        print("    Early Stop   : disabled  [early_stopping.enabled=true|false]")


def review_config(cfg: DictConfig) -> None:
    """Display a structured summary of the active configuration and valid choices."""
    task = str(cfg.get("task", "classification")).strip().lower()
    run_mode = cfg.get("run_mode", "train")
    model_name = cfg.get("model_name", "custom_cnn")
    train_cfg = get_section(cfg, "training")
    color_cfg = get_section(cfg, "colorization")
    cap_cfg = get_section(cfg, "captioning")
    data_cfg = get_section(cfg, "data")
    tracker_cfg = get_section(cfg, "tracker")

    if task == "colorization":
        device_override = color_cfg.get("device")
    elif task == "captioning":
        device_override = cap_cfg.get("device")
    else:
        device_override = None
    device = str(resolve_device(cfg, device=device_override))

    task_choices = " | ".join(_TASK_HANDLERS.keys())
    mode_choices = (
        "train | validate | test | predict"
        if task in ("colorization", "captioning")
        else "train | tune | validate | test"
    )
    opt_choices = " | ".join(OptimizerFactory.available_optimizers())

    sep = "=" * 55
    print(f"\n{sep}")
    print("           FeatherCam Configuration Review")
    print(sep)
    print(f"  Task           : {task}  [{task_choices}]")
    print(f"  Run Mode       : {run_mode}  [{mode_choices}]")
    if task == "classification":
        model_choices = " | ".join(ModelFactory.available_models())
        print(f"  Model          : {model_name}  [{model_choices}]")
        if str(model_name).strip().lower() == "custom_cnn":
            model_cfg = get_section(cfg, "model")
            print(
                f"  ResNeXt Config : num_blocks={list(model_cfg.get('num_blocks', [2, 3, 4, 6, 4, 3]))}, "
                f"cardinality={model_cfg.get('cardinality', 8)}, "
                f"base_width={model_cfg.get('base_width', 4)}, "
                f"base_channels={model_cfg.get('base_channels', 64)}"
            )
    elif task == "captioning":
        enc_choices = " | ".join(COLORIZATION_ENCODERS)
        dec_choices = " | ".join(CAPTIONING_DECODERS)
        print(f"  Encoder        : {cap_cfg.get('encoder_name', 'convnext')}  [{enc_choices}]")
        print(f"  Decoder        : {cap_cfg.get('decoder_type', 'lstm')}  [{dec_choices}]")
    else:
        enc_choices = " | ".join(COLORIZATION_ENCODERS)
        print(f"  Encoder        : {color_cfg.get('encoder_name', 'convnext')}  [{enc_choices}]")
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
        src_choices = " | ".join(COLORIZATION_ENCODER_SOURCES)
        loss_choices = " | ".join(COLORIZATION_LOSSES)
        print("  Colorization Hyperparameters:")
        print(f"    Encoder Src  : {color_cfg.get('encoder_source', 'wandb')}  [{src_choices}]")
        print(f"    Enc Artifact : {color_cfg.get('encoder_artifact', 'convnext-weights:latest')}")
        print(f"    Freeze Enc   : {color_cfg.get('freeze_encoder', True)}  [true | false]")
        print(f"    Loss         : {color_cfg.get('loss', 'l1')}  [{loss_choices}]")
        print(f"    Optimizer    : {color_cfg.get('optimizer', 'AdamW')}  [{opt_choices}]")
        print(f"    Decoder LR   : {color_cfg.get('lr', 0.001)}")
        print(f"    Backbone LR  : {color_cfg.get('backbone_lr', 1e-5)}")
        print(f"    Weight Decay : {color_cfg.get('weight_decay', 1e-4)}")
        print(f"    Epochs       : {color_cfg.get('epochs', 20)}")
        print(f"    Batch Size   : {color_cfg.get('batch_size', 32)}")
        print(f"    Checkpoint   : {color_cfg.get('checkpoint_dir', 'outputs/checkpoints/colorization')}")
        print(f"    Resume From  : {color_cfg.get('resume_from', None)}  [null | true | <path.pt>]")
        _print_early_stopping_summary(color_cfg.get("early_stopping", {}), "val_loss | val_psnr | val_mae")
        print(f"    Viz Dir      : {color_cfg.get('viz_dir', 'outputs/colorization')}")
        if cfg.get("image_path"):
            print(f"    Image Path   : {cfg.get('image_path')}")
        if cfg.get("output_path"):
            print(f"    Output Path  : {cfg.get('output_path')}")
    elif task == "captioning":
        src_choices = " | ".join(COLORIZATION_ENCODER_SOURCES)
        samp_choices = " | ".join(CAPTIONING_SAMPLING)
        print("  Captioning Hyperparameters:")
        print(f"    Encoder Src  : {cap_cfg.get('encoder_source', 'wandb')}  [{src_choices}]")
        print(f"    Enc Artifact : {cap_cfg.get('encoder_artifact', 'convnext-weights:latest')}")
        print(f"    Freeze Enc   : {cap_cfg.get('freeze_encoder', True)}  [true | false]")
        print(f"    Sampling     : {cap_cfg.get('caption_sampling', 'random')}  [{samp_choices}]")
        print(f"    Vocab MinFreq: {cap_cfg.get('min_freq', 2)} | Max Len: {cap_cfg.get('max_len', 36)}")
        print(f"    Embed / Hid  : {cap_cfg.get('embed_dim', 256)} / {cap_cfg.get('hidden_dim', 512)} (layers={cap_cfg.get('num_layers', 1)})")
        print(f"    Optimizer    : {cap_cfg.get('optimizer', 'AdamW')}  [{opt_choices}]")
        print(f"    Decoder LR   : {cap_cfg.get('lr', 0.001)}")
        print(f"    Weight Decay : {cap_cfg.get('weight_decay', 1e-4)}")
        print(f"    Grad Clip    : {cap_cfg.get('grad_clip', 1.0)}")
        print(f"    Epochs       : {cap_cfg.get('epochs', 25)}")
        print(f"    Batch Size   : {cap_cfg.get('batch_size', 32)}")
        print(f"    Checkpoint   : {cap_cfg.get('checkpoint_dir', 'outputs/checkpoints/captioning')}")
        print(f"    Resume From  : {cap_cfg.get('resume_from', None)}  [null | true | <path.pt>]")
        _print_early_stopping_summary(cap_cfg.get("early_stopping", {}), "val_loss | val_bleu4 | val_rouge_l")
        print(f"    Viz Dir      : {cap_cfg.get('viz_dir', 'outputs/captioning')}")
        if cfg.get("image_path"):
            print(f"    Image Path   : {cfg.get('image_path')}")
        if cfg.get("output_path"):
            print(f"    Output Path  : {cfg.get('output_path')}")
    else:
        print("  Training Hyperparameters:")
        print(f"    Optimizer    : {train_cfg.get('optimizer', 'N/A')}  [{opt_choices}]")
        effective_lr = float(train_cfg.get("lr", 1e-3))
        effective_backbone_lr = _resolve_classification_backbone_lr(
            model_name, train_cfg, effective_lr
        )
        backbone_lr_note = (
            ""
            if train_cfg.get("backbone_lr") is not None
            else (
                "  (auto: pretrained convnext)"
                if str(model_name).strip().lower() == "convnext"
                else f"  (auto: matches lr for {model_name})"
            )
        )
        print(f"    Head LR      : {train_cfg.get('lr', 'N/A')}")
        print(f"    Backbone LR  : {effective_backbone_lr}{backbone_lr_note}")
        print(f"    Weight Decay : {train_cfg.get('weight_decay', 'N/A')}")
        print(f"    Betas        : {train_cfg.get('betas', 'N/A')}")
        print(f"    Eps          : {train_cfg.get('eps', 'N/A')}")
        print(f"    Epochs       : {train_cfg.get('epochs', 'N/A')}")
        print(f"    Batch Size   : {train_cfg.get('batch_size', 'N/A')}")
        print(f"    Checkpoint   : {train_cfg.get('checkpoint_dir', 'outputs/checkpoints')}")
        print(f"    Resume From  : {train_cfg.get('resume_from', None)}  [null | true | <path.pt>]")
        if str(run_mode).strip().lower() == "tune":
            print(
                f"    Sweep        : method={train_cfg.get('sweep_method', 'both')} "
                f"[grid | random | both | bayes], "
                f"scope={train_cfg.get('sweep_scope', 'all')} [arch | optim | all], "
                f"count={train_cfg.get('sweep_count', 10)}"
            )
        _print_early_stopping_summary(train_cfg.get("early_stopping", {}), "val_loss | val_acc")

    print("-" * 55)
    print("  Experiment Tracker (W&B):")
    print(f"    Entity       : {tracker_cfg.get('entity', 'N/A')}")
    print(f"    Project      : {tracker_cfg.get('project', 'N/A')}")
    if str(run_mode).strip().lower() == "tune":
        print(f"    Sweep Project: {resolve_sweep_project(cfg)}  (isolated from main project)")
    explicit_name = tracker_cfg.get("run_name")
    run_name_display = (
        str(explicit_name)
        if explicit_name is not None and str(explicit_name).strip()
        else f"{build_run_name(cfg)}  (auto)"
    )
    print(f"    Run Name     : {run_name_display}")
    print(f"    Group        : {build_run_group(cfg)}")
    print(f"    Tags         : {build_run_tags(cfg)}")
    if tracker_cfg.get("notes"):
        print(f"    Notes        : {tracker_cfg.get('notes')}")
    print(f"    Log Test->Run: {tracker_cfg.get('log_test_to_run', True)}  [true | false]")
    print(f"{sep}")
    print("Tip: Override any setting via key=value (e.g. task=colorization colorization.loss=mse).")
    print("     Run 'python src/cli.py --options' or '--help' to see all valid options.\n")


def confirm_execution(prompt: str = "Proceed with this configuration? [y/N]: ") -> bool:
    """Prompt the user for confirmation before starting the run."""
    try:
        response = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nExecution cancelled.")
        return False
    return response in ("y", "yes")


def _resolve_resume_run_id(
    section_cfg: Union[Dict[str, Any], DictConfig],
    default_ckpt_dir: str,
) -> Optional[str]:
    resume_from = section_cfg.get("resume_from")
    if not resume_from:
        return None
    ckpt_dir = section_cfg.get("checkpoint_dir", default_ckpt_dir)
    if isinstance(resume_from, bool) and ckpt_dir is None:
        return None
    ckpt_path = resolve_checkpoint_path(resume_from, ckpt_dir)
    return peek_checkpoint_run_id(ckpt_path)


def _resolve_classification_backbone_lr(
    model_name: str,
    train_cfg: Union[Dict[str, Any], DictConfig],
    lr: float,
) -> float:
    """Resolve backbone LR: honor explicit override, else 1e-5 for pretrained convnext or `lr` from scratch."""
    explicit = train_cfg.get("backbone_lr") if is_mapping_config(train_cfg) else None
    if explicit is not None:
        return float(explicit)
    if str(model_name).strip().lower() == "convnext":
        return 1e-5
    return float(lr)


def _run_train(cfg: DictConfig) -> None:
    model = ModelFactory.create_model(cfg)
    train_loader, val_loader = create_dataloaders(cfg)
    model_name = str(cfg.get("model_name", "custom_cnn")).strip().lower()
    train_lr = float(cfg.training.get("lr", 1e-3))
    opt_cfg = {
        **cfg.training,
        "backbone_lr": _resolve_classification_backbone_lr(model_name, cfg.training, train_lr),
    }
    opt = OptimizerFactory.create_optimizer(model=model, cfg=opt_cfg)
    resumed_run_id = _resolve_resume_run_id(cfg.training, "outputs/checkpoints")
    start_run(
        cfg,
        job_type="train",
        run_id=resumed_run_id,
        resume="allow" if resumed_run_id else None,
    )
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
    model_name = str(cfg.get("model_name", "custom_cnn")).strip().lower()

    def _sweep_trial() -> None:
        with sweep_trial(cfg) as sweep_cfg:
            trial_model_cfg = dict(get_section(cfg, "model"))
            for key in ("num_blocks", "cardinality", "base_width", "base_channels"):
                val = getattr(sweep_cfg, key, None)
                if val is not None:
                    trial_model_cfg[key] = list(val) if key == "num_blocks" else val

            trial_cfg = (
                OmegaConf.to_container(cfg, resolve=True)
                if isinstance(cfg, DictConfig)
                else dict(cfg)
            )
            trial_cfg["model"] = trial_model_cfg

            trial_model = ModelFactory.create_model(trial_cfg)
            trial_lr = float(getattr(sweep_cfg, "lr", cfg.training.lr))
            trial_train_cfg = {
                **cfg.training,
                "lr": trial_lr,
                "backbone_lr": _resolve_classification_backbone_lr(
                    model_name, cfg.training, trial_lr
                ),
                "weight_decay": getattr(sweep_cfg, "weight_decay", cfg.training.weight_decay),
                "checkpoint_dir": None,
                "log_artifacts": False,
            }
            trial_cfg["training"] = trial_train_cfg
            opt = OptimizerFactory.create_optimizer(model=trial_model, cfg=trial_train_cfg)
            train(
                model=trial_model,
                opt=opt,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=trial_cfg,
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
    model_name = str(cfg.get("model_name", "custom_cnn")).strip().lower()
    cm_path = (
        Path(str(cfg.get("output_path")))
        if cfg.get("output_path")
        else Path("outputs/eval") / f"{model_name}_confusion_matrix.png"
    )
    evaluate_on_test(
        model=model,
        test_loader=test_loader,
        cfg=cfg,
        artifact_name=cfg.get("artifact_name"),
        confusion_matrix_path=cm_path,
    )


def _run_gradcam(cfg: DictConfig) -> None:
    """Generate Grad-CAM heatmaps for either a single `image_path` or the CUB-200 test split."""
    from PIL import Image

    device = resolve_device(cfg)
    model = ModelFactory.create_model(cfg).to(device)
    model_name = str(cfg.get("model_name", "custom_cnn")).strip().lower()
    train_cfg = get_section(cfg, "training")
    data_cfg = get_section(cfg, "data")

    resume_from = train_cfg.get("resume_from")
    artifact_name = cfg.get("artifact_name")
    if resume_from:
        ckpt_dir = train_cfg.get("checkpoint_dir", "outputs/checkpoints")
        ckpt_path = resolve_checkpoint_path(
            resume_from, ckpt_dir, default_filename="best_checkpoint.pt"
        )
        load_checkpoint(filepath=ckpt_path, model=model, device=device)
        print(f"[Grad-CAM] Loaded checkpoint: {ckpt_path}")
    elif artifact_name:
        artifact_ref = resolve_artifact_ref(cfg, artifact_name=artifact_name)
        load_model_from_wandb(model=model, artifact_ref=artifact_ref, device=device)
        print(f"[Grad-CAM] Loaded W&B artifact: {artifact_ref}")
    else:
        print(
            "[Grad-CAM] Warning: neither `training.resume_from` nor `artifact_name` was set; "
            "using current/initialized model weights."
        )

    class_names = load_cub_class_names(data_cfg.get("data_dir", "data"))
    image_path = cfg.get("image_path")
    output_path = cfg.get("output_path")

    if image_path:
        image_size = int(data_cfg.get("image_size", 224))
        _, val_transform = get_cub200_transforms(image_size=image_size)
        img = Image.open(Path(str(image_path)).expanduser().resolve()).convert("RGB")
        tensor = val_transform(img).unsqueeze(0).to(device)

        with GradCAM(model) as gradcam:
            cams, pred_classes, pred_probs = gradcam.generate(tensor)

        pred_idx = int(pred_classes[0])
        pred_prob = float(pred_probs[0])
        pred_name = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else f"Class {pred_idx}"
        out_file = Path(str(output_path)) if output_path else Path("outputs/gradcam") / f"{model_name}_single.png"
        saved = save_gradcam_single(
            tensor[0],
            cams[0],
            out_file,
            title=f"Pred: {pred_name} ({pred_prob * 100:.1f}%)",
        )
        print(f"[Grad-CAM] Predicted '{pred_name}' ({pred_prob * 100:.1f}%) -> saved to {saved}")
        return

    test_loader = create_test_dataloader(cfg)
    out_dir = Path(str(output_path)) if output_path else Path("outputs/gradcam") / model_name
    result = generate_gradcam_report(
        model=model,
        dataloader=test_loader,
        device=device,
        output_dir=out_dir,
        class_names=class_names,
    )
    print(
        f"[Grad-CAM] Saved report to {out_dir} "
        f"(correct={result['correct_count']}, wrong={result['wrong_count']}, "
        f"summary={result['summary_path']})"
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
    resumed_run_id = _resolve_resume_run_id(color_cfg, "outputs/checkpoints/colorization")
    start_run(
        cfg,
        job_type="colorization-train",
        run_id=resumed_run_id,
        resume="allow" if resumed_run_id else None,
    )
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
        raise ValueError(
            "`image_path` must be set when running `task=colorization run_mode=predict`. "
            "Hint: python src/cli.py task=colorization run_mode=predict image_path=path/to/bird.jpg"
        )

    color_cfg = get_section(cfg, "colorization")
    default_out = (
        Path(color_cfg.get("viz_dir", "outputs/colorization"))
        / f"{Path(str(image_path)).stem}_colorized.png"
    )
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


def _build_captioning_skeleton(cfg: DictConfig, vocab, device: torch.device):
    """Build an ImageCaptioner without downloading classification encoder weights."""
    cfg_dict: Dict[str, Any] = (
        OmegaConf.to_container(cfg, resolve=True)
        if isinstance(cfg, DictConfig)
        else (dict(cfg) if is_mapping_config(cfg) else {})
    )
    cap_cfg = dict(cfg_dict.get("captioning") or {})
    cap_cfg["encoder_source"] = "none"
    cfg_dict["captioning"] = cap_cfg
    return build_captioning_model(
        cfg_dict,
        vocab_size=len(vocab),
        pad_idx=vocab.pad_idx,
        bos_idx=vocab.bos_idx,
        eos_idx=vocab.eos_idx,
        device=device,
    )


def _run_captioning_train(cfg: DictConfig) -> None:
    cap_cfg = get_section(cfg, "captioning")
    device = resolve_device(cfg, device=cap_cfg.get("device"))
    saved_vocab = peek_captioning_vocab(cfg, default_filename="latest_checkpoint.pt")
    train_loader, val_loader, vocab = create_captioning_dataloaders(cfg, vocab=saved_vocab)
    model = build_captioning_model(
        cfg,
        vocab_size=len(vocab),
        pad_idx=vocab.pad_idx,
        bos_idx=vocab.bos_idx,
        eos_idx=vocab.eos_idx,
        device=device,
    )
    opt = OptimizerFactory.create_optimizer(model=model, cfg=cap_cfg)
    resumed_run_id = _resolve_resume_run_id(cap_cfg, "outputs/checkpoints/captioning")
    start_run(
        cfg,
        job_type="captioning-train",
        run_id=resumed_run_id,
        resume="allow" if resumed_run_id else None,
    )
    try:
        train_captioning(
            model=model,
            opt=opt,
            train_loader=train_loader,
            vocab=vocab,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
        )
    finally:
        finish_run()


def _run_captioning_validate(cfg: DictConfig) -> None:
    cap_cfg = get_section(cfg, "captioning")
    device = resolve_device(cfg, device=cap_cfg.get("device"))
    saved_vocab = peek_captioning_vocab(cfg)
    _, val_loader, vocab = create_captioning_dataloaders(cfg, vocab=saved_vocab)
    model = build_captioning_model(
        cfg,
        vocab_size=len(vocab),
        pad_idx=vocab.pad_idx,
        bos_idx=vocab.bos_idx,
        eos_idx=vocab.eos_idx,
        device=device,
    )
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    metrics = evaluate_captioning(
        model=model,
        loader=val_loader,
        vocab=vocab,
        criterion=criterion,
        device=device,
        max_len=int(cap_cfg.get("max_len", 36)),
    )
    print(
        f"Captioning Validation -> "
        f"Loss: {metrics['loss']:.4f} | PPL: {metrics['perplexity']:.2f} | "
        f"BLEU-1: {metrics['bleu1']:.4f} | BLEU-4: {metrics['bleu4']:.4f} | "
        f"ROUGE-L: {metrics['rouge_l']:.4f}"
    )


def _run_captioning_test(cfg: DictConfig) -> None:
    cap_cfg = get_section(cfg, "captioning")
    device = resolve_device(cfg, device=cap_cfg.get("device"))
    vocab = peek_captioning_vocab(cfg)
    if vocab is None:
        _, _, vocab = create_captioning_dataloaders(cfg)
    model = _build_captioning_skeleton(cfg, vocab=vocab, device=device)
    test_loader = create_captioning_test_dataloader(cfg, vocab=vocab)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    evaluate_captioning_on_test(
        model=model,
        test_loader=test_loader,
        vocab=vocab,
        cfg=cfg,
        artifact_name=cfg.get("artifact_name"),
        criterion=criterion,
        device=device,
    )


def _run_captioning_predict(cfg: DictConfig) -> None:
    image_path = cfg.get("image_path")
    if not image_path:
        raise ValueError(
            "`image_path` must be set when running `task=captioning run_mode=predict`. "
            "Hint: python src/cli.py task=captioning run_mode=predict image_path=path/to/bird.jpg"
        )

    cap_cfg = get_section(cfg, "captioning")
    default_out = (
        Path(cap_cfg.get("viz_dir", "outputs/captioning"))
        / f"{Path(str(image_path)).stem}_caption.png"
    )
    output_path = cfg.get("output_path") or str(default_out)

    device = resolve_device(cfg, device=cap_cfg.get("device"))
    vocab = peek_captioning_vocab(cfg)
    if vocab is None:
        _, _, vocab = create_captioning_dataloaders(cfg)
    model = _build_captioning_skeleton(cfg, vocab=vocab, device=device)
    predict_caption_image(
        model=model,
        image_path=image_path,
        vocab=vocab,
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
        "gradcam": _run_gradcam,
        "explain": _run_gradcam,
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
    "captioning": {
        "train": _run_captioning_train,
        "val": _run_captioning_validate,
        "validate": _run_captioning_validate,
        "eval": _run_captioning_validate,
        "test": _run_captioning_test,
        "evaluate": _run_captioning_test,
        "predict": _run_captioning_predict,
        "infer": _run_captioning_predict,
    },
}


def dispatch_run_mode(cfg: DictConfig) -> None:
    """Dispatch execution based on `cfg.task` and `cfg.run_mode`."""
    task = str(cfg.get("task", "classification")).strip().lower()
    if task not in _TASK_HANDLERS:
        raise ValueError(
            f"Unsupported task: '{task}'. Expected one of {list(_TASK_HANDLERS.keys())}. "
            "Hint: python src/cli.py task=colorization run_mode=train (or pass --options)"
        )

    run_mode = str(cfg.get("run_mode", "train")).strip().lower()
    handler = _TASK_HANDLERS[task].get(run_mode)
    if handler is None:
        supported = list(_TASK_HANDLERS[task].keys())
        raise ValueError(
            f"Unsupported run_mode '{run_mode}' for task '{task}'. Expected one of {supported}. "
            f"Hint: python src/cli.py task={task} run_mode={supported[0]} (or pass --options)"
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


def main() -> None:
    """Entry point supporting `--options` / `-o` before Hydra initialization."""
    if any(arg in ("--options", "-o") for arg in sys.argv[1:]):
        print(format_options_help())
        return
    feathercam()


if __name__ == "__main__":
    main()
