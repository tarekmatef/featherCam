import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

from omegaconf import DictConfig
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.data.captioning import CaptionVocabulary
from src.evaluation.captioning_metrics import evaluate_captioning
from src.tracking.wandb_tracker import (
    get_active_run_id,
    is_run_active,
    log_image,
    log_metrics,
    save_model_to_wandb,
    watch_model,
)
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.early_stopping import EarlyStopping
from src.visualization.captioning_viz import save_captioning_grid


def train_captioning_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    pad_idx: int = 0,
    grad_clip: float = 1.0,
) -> float:
    """Run one teacher-forced training epoch over `(images, tokens, lengths, refs)` batches."""
    model.train()
    running_loss = 0.0
    total_tokens = 0

    for images, tokens, _lengths, _refs in train_loader:
        images = images.to(device)
        tokens = tokens.to(device)

        input_tokens = tokens[:, :-1]
        target_tokens = tokens[:, 1:]

        optimizer.zero_grad()
        logits = model(images, input_tokens)
        loss = criterion(logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1))
        loss.backward()

        if grad_clip and grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                max_norm=float(grad_clip),
            )
        optimizer.step()

        non_pad = int((target_tokens != pad_idx).sum().item())
        running_loss += float(loss.item()) * max(non_pad, 1)
        total_tokens += max(non_pad, 1)

    return running_loss / max(total_tokens, 1)


def _build_captioning_early_stopping(
    cap_cfg: Union[Dict[str, Any], DictConfig],
    cfg: Union[Dict[str, Any], DictConfig],
) -> Optional[EarlyStopping]:
    es_cfg = cap_cfg.get("early_stopping", cfg.get("early_stopping", {})) or {}
    if not bool(es_cfg.get("enabled", True)):
        return None
    return EarlyStopping(
        patience=int(es_cfg.get("patience", 5)),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
        monitor=str(es_cfg.get("monitor", "val_loss")),
        mode=es_cfg.get("mode", None),
        restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
    )


def _resume_captioning_state(
    resume_from: Union[bool, str, Path],
    checkpoint_dir: Optional[Path],
    model: nn.Module,
    opt: Optimizer,
    early_stopping: Optional[EarlyStopping],
    device: torch.device,
    history: Dict[str, list],
) -> int:
    resume_path = resolve_checkpoint_path(resume_from, checkpoint_dir)
    ckpt = load_checkpoint(
        filepath=resume_path,
        model=model,
        optimizer=opt,
        early_stopping=early_stopping,
        device=device,
    )
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    loaded_history = ckpt.get("history")
    if isinstance(loaded_history, dict):
        for key in history:
            if key in loaded_history and isinstance(loaded_history[key], list):
                history[key] = list(loaded_history[key])
    if early_stopping is not None:
        early_stopping.early_stop = False
    print(f"Resumed captioning training state from '{resume_path}' at epoch {start_epoch}.")
    return start_epoch


def _select_monitored_metric(monitor: str, val_metrics: Dict[str, float]) -> float:
    lowered = monitor.lower()
    if "bleu4" in lowered:
        return val_metrics["bleu4"]
    if "bleu1" in lowered:
        return val_metrics["bleu1"]
    if "rouge" in lowered:
        return val_metrics["rouge_l"]
    return val_metrics["loss"]


@torch.no_grad()
def _save_validation_grid(
    model: nn.Module,
    val_loader: DataLoader,
    vocab: CaptionVocabulary,
    viz_dir: Path,
    epoch: int,
    max_samples: int,
    max_len: int,
    device: torch.device,
    beam_size: int = 1,
) -> Optional[Path]:
    batch = next(iter(val_loader), None)
    if batch is None:
        return None
    images, _tokens, _lengths, references = batch
    model.eval()
    gen_ids = (
        model.generate(images[:max_samples].to(device), max_len=max_len, beam_size=beam_size)
        .cpu()
        .tolist()
    )
    preds = [vocab.decode(seq, skip_special_tokens=True, stop_at_eos=True) for seq in gen_ids]
    grid_path = save_captioning_grid(
        images=images[:max_samples],
        predictions=preds,
        references=references[:max_samples],
        output_path=viz_dir / f"epoch_{epoch:03d}.png",
        max_samples=max_samples,
    )
    log_image("val/captioning_samples", grid_path, step=epoch, caption=f"Epoch {epoch}")
    return grid_path


def train_captioning(
    model: nn.Module,
    opt: Optimizer,
    train_loader: DataLoader,
    vocab: CaptionVocabulary,
    val_loader: Optional[DataLoader] = None,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, list]:
    """
    Full training and validation loop for image captioning.
    Returns history for `train_loss`, `train_ppl`, `val_loss`, `val_ppl`,
    `val_bleu1`, `val_bleu4`, and `val_rouge_l`.
    """
    cfg = cfg or {}
    cap_cfg = get_section(cfg, "captioning", default=cfg if is_mapping_config(cfg) else {})
    epochs = int(cap_cfg.get("epochs", cfg.get("epochs", 25)))
    max_len = int(cap_cfg.get("max_len", cfg.get("max_len", 36)))
    val_beam_size = int(cap_cfg.get("val_beam_size", cfg.get("val_beam_size", 1)))
    grad_clip = float(cap_cfg.get("grad_clip", cfg.get("grad_clip", 1.0)))

    explicit_device = device if device is not None else cap_cfg.get("device")
    resolved_device = resolve_device(cfg, device=explicit_device)

    if criterion is None:
        criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    model.to(resolved_device)

    ckpt_dir_raw = cap_cfg.get(
        "checkpoint_dir", cfg.get("checkpoint_dir", "outputs/checkpoints/captioning")
    )
    checkpoint_dir: Optional[Path] = Path(ckpt_dir_raw) if ckpt_dir_raw else None
    resume_from = cap_cfg.get("resume_from", cfg.get("resume_from", None))

    viz_dir_raw = cap_cfg.get("viz_dir", cfg.get("viz_dir", "outputs/captioning"))
    viz_dir: Optional[Path] = Path(viz_dir_raw) if viz_dir_raw else None
    viz_every = int(cap_cfg.get("viz_every", cfg.get("viz_every", 2)))
    viz_samples = int(cap_cfg.get("viz_samples", cfg.get("viz_samples", 4)))

    early_stopping = _build_captioning_early_stopping(cap_cfg, cfg)
    history: Dict[str, list] = {
        "train_loss": [],
        "train_ppl": [],
        "val_loss": [],
        "val_ppl": [],
        "val_bleu1": [],
        "val_bleu4": [],
        "val_rouge_l": [],
    }
    start_epoch = 1

    if resume_from:
        start_epoch = _resume_captioning_state(
            resume_from=resume_from,
            checkpoint_dir=checkpoint_dir,
            model=model,
            opt=opt,
            early_stopping=early_stopping,
            device=resolved_device,
            history=history,
        )

    metrics: Dict[str, Any] = {}
    watch_model(model, log="gradients", log_freq=100)

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_captioning_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=opt,
            device=resolved_device,
            pad_idx=vocab.pad_idx,
            grad_clip=grad_clip,
        )
        train_ppl = float(math.exp(min(train_loss, 20.0)))
        history["train_loss"].append(train_loss)
        history["train_ppl"].append(train_ppl)
        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/perplexity": train_ppl,
        }

        is_best = False
        if val_loader is not None:
            val_metrics = evaluate_captioning(
                model=model,
                loader=val_loader,
                vocab=vocab,
                criterion=criterion,
                device=resolved_device,
                max_len=max_len,
                beam_size=val_beam_size,
            )
            history["val_loss"].append(val_metrics["loss"])
            history["val_ppl"].append(val_metrics["perplexity"])
            history["val_bleu1"].append(val_metrics["bleu1"])
            history["val_bleu4"].append(val_metrics["bleu4"])
            history["val_rouge_l"].append(val_metrics["rouge_l"])

            metrics["val/loss"] = val_metrics["loss"]
            metrics["val/perplexity"] = val_metrics["perplexity"]
            metrics["val/bleu1"] = val_metrics["bleu1"]
            metrics["val/bleu4"] = val_metrics["bleu4"]
            metrics["val/rouge_l"] = val_metrics["rouge_l"]

            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_loss:.4f} (PPL {train_ppl:.2f}) | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"BLEU-1: {val_metrics['bleu1']:.4f} | BLEU-4: {val_metrics['bleu4']:.4f} | "
                f"ROUGE-L: {val_metrics['rouge_l']:.4f}"
            )

            if early_stopping is not None:
                monitored = _select_monitored_metric(early_stopping.monitor, val_metrics)
                is_best = early_stopping.step(monitored, model=model)
            else:
                is_best = val_metrics["loss"] <= min(history["val_loss"])

            if viz_dir is not None and viz_every > 0 and (epoch % viz_every == 0 or epoch == epochs):
                _save_validation_grid(
                    model=model,
                    val_loader=val_loader,
                    vocab=vocab,
                    viz_dir=viz_dir,
                    epoch=epoch,
                    max_samples=viz_samples,
                    max_len=max_len,
                    device=resolved_device,
                    beam_size=val_beam_size,
                )
        else:
            print(f"Epoch [{epoch}/{epochs}] Train Loss: {train_loss:.4f} (PPL {train_ppl:.2f})")

        log_metrics(metrics, step=epoch)

        if checkpoint_dir is not None:
            active_run_id = get_active_run_id()
            extra_state: Dict[str, Any] = {"vocab": vocab.to_dict()}
            if active_run_id:
                extra_state["wandb_run_id"] = active_run_id
            save_checkpoint(
                filepath=checkpoint_dir / "latest_checkpoint.pt",
                model=model,
                optimizer=opt,
                epoch=epoch,
                history=history,
                early_stopping=early_stopping,
                extra_state=extra_state,
            )
            if is_best:
                save_checkpoint(
                    filepath=checkpoint_dir / "best_checkpoint.pt",
                    model=model,
                    optimizer=opt,
                    epoch=epoch,
                    history=history,
                    early_stopping=early_stopping,
                    extra_state=extra_state,
                )

        if early_stopping is not None and early_stopping.early_stop:
            print(
                f"Captioning early stopping triggered at epoch {epoch} "
                f"(best {early_stopping.monitor}={early_stopping.best_score:.4f})."
            )
            break

    if (
        early_stopping is not None
        and early_stopping.restore_best_weights
        and early_stopping.best_state_dict is not None
    ):
        model.load_state_dict(early_stopping.best_state_dict)
        print(
            f"Restored best captioning model weights "
            f"({early_stopping.monitor}={early_stopping.best_score:.4f})."
        )

    if is_run_active():
        encoder_name = str(cap_cfg.get("encoder_name", "convnext")).strip().lower()
        decoder_type = str(cap_cfg.get("decoder_type", "lstm")).strip().lower()
        artifact_name = f"captioning-{encoder_name}-{decoder_type}-weights"
        save_model_to_wandb(
            model=model,
            artifact_name=artifact_name,
            metadata={
                "task": "captioning",
                "encoder_name": encoder_name,
                "decoder_type": decoder_type,
                "freeze_encoder": bool(cap_cfg.get("freeze_encoder", True)),
                "vocab_size": len(vocab),
                "max_len": max_len,
                **metrics,
            },
        )

    return history
