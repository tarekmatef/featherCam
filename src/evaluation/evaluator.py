import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# Ensure headless Matplotlib backend before importing pyplot
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig
import torch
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
from src.visualization.gradcam import load_cub_class_names


@torch.no_grad()
def compute_classification_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    num_classes: Optional[int] = None,
    top_k_confusions: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate a classification model over `dataloader` and return:
      - `loss`, `top1_acc`, `top5_acc`
      - `macro_precision`, `macro_recall`, `macro_f1`
      - `confusion_matrix`: `(C, C)` int64 tensor (rows=true, cols=pred)
      - `top_confusions`: list of `(count, true_idx, pred_idx)` for off-diagonal errors
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    running_loss = 0.0
    total = 0
    top1_correct = 0
    top5_correct = 0
    all_preds: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    inferred_classes = num_classes

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)
        loss = criterion(logits, labels)

        if inferred_classes is None:
            inferred_classes = int(logits.size(1))

        batch_size = inputs.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

        preds = logits.argmax(dim=1)
        top1_correct += int((preds == labels).sum().item())

        k = min(5, int(logits.size(1)))
        topk_preds = logits.topk(k, dim=1).indices
        top5_correct += int((topk_preds == labels.unsqueeze(1)).any(dim=1).sum().item())

        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

    if total == 0:
        c = int(inferred_classes or 1)
        return {
            "loss": 0.0,
            "top1_acc": 0.0,
            "top5_acc": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "confusion_matrix": torch.zeros((c, c), dtype=torch.int64),
            "top_confusions": [],
        }

    preds_cat = torch.cat(all_preds, dim=0).to(torch.int64)
    labels_cat = torch.cat(all_labels, dim=0).to(torch.int64)
    c = int(max(inferred_classes or 1, int(labels_cat.max().item()) + 1, int(preds_cat.max().item()) + 1))

    # Vectorized confusion matrix: cm[true, pred]
    flat_idx = labels_cat * c + preds_cat
    cm = torch.bincount(flat_idx, minlength=c * c).view(c, c)

    tp = cm.diag().to(torch.float64)
    fp = cm.sum(dim=0).to(torch.float64) - tp
    fn = cm.sum(dim=1).to(torch.float64) - tp
    support = cm.sum(dim=1)

    precision_per_class = torch.where((tp + fp) > 0, tp / (tp + fp), torch.zeros_like(tp))
    recall_per_class = torch.where((tp + fn) > 0, tp / (tp + fn), torch.zeros_like(tp))
    f1_per_class = torch.where(
        (precision_per_class + recall_per_class) > 0,
        2.0 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class),
        torch.zeros_like(tp),
    )

    present = support > 0
    if bool(present.any()):
        macro_precision = float(precision_per_class[present].mean().item())
        macro_recall = float(recall_per_class[present].mean().item())
        macro_f1 = float(f1_per_class[present].mean().item())
    else:
        macro_precision = macro_recall = macro_f1 = 0.0

    # Extract top off-diagonal confusions
    cm_off = cm.clone()
    cm_off.fill_diagonal_(0)
    flat_off = cm_off.view(-1)
    nonzero_count = int((flat_off > 0).sum().item())
    top_confusions: List[Tuple[int, int, int]] = []
    if nonzero_count > 0:
        k_conf = min(int(top_k_confusions), nonzero_count)
        vals, idxs = torch.topk(flat_off, k=k_conf)
        for val, flat_i in zip(vals.tolist(), idxs.tolist()):
            true_i, pred_i = divmod(flat_i, c)
            top_confusions.append((int(val), int(true_i), int(pred_i)))

    return {
        "loss": running_loss / total,
        "top1_acc": top1_correct / total,
        "top5_acc": top5_correct / total,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "top_confusions": top_confusions,
    }


def save_confusion_matrix_plot(
    confusion_matrix: torch.Tensor,
    output_path: Union[str, Path],
    top_confusions: Optional[Sequence[Tuple[int, int, int]]] = None,
    class_names: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> Path:
    """
    Save a 2-panel figure:
      - Left: row-normalized confusion matrix heatmap
      - Right: top-10 most confused species pairs
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm_np = confusion_matrix.detach().cpu().numpy().astype(np.float64)
    row_sums = cm_np.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_np, row_sums, out=np.zeros_like(cm_np), where=row_sums > 0)

    has_conf = bool(top_confusions)
    ncols = 2 if has_conf else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13 if has_conf else 6.5, 5.2))
    if not has_conf:
        axes = [axes]

    im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title("Row-Normalized Confusion Matrix", fontsize=10.5)
    axes[0].set_xlabel("Predicted Class Index")
    axes[0].set_ylabel("True Class Index")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    if has_conf and top_confusions is not None:
        def _name(i: int) -> str:
            if class_names is not None and 0 <= i < len(class_names):
                return class_names[i]
            return f"Class {i}"

        top_items = list(top_confusions)[:10]
        labels = [f"{_name(t)} -> {_name(p)}" for _, t, p in top_items]
        counts = [cnt for cnt, _, _ in top_items]
        y_pos = np.arange(len(labels))[::-1]
        axes[1].barh(y_pos, counts, color="#c53030", alpha=0.85)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels, fontsize=8)
        axes[1].set_xlabel("Misclassified Count")
        axes[1].set_title("Top Confused Species Pairs", fontsize=10.5)
        axes[1].grid(axis="x", alpha=0.25)

    if title:
        fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, Any]] = None,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
    confusion_matrix_path: Optional[Union[str, Path]] = None,
) -> Tuple[float, float]:
    """
    Load a model from a local checkpoint (`resume_from`) or W&B artifact
    and evaluate it on `test_loader` (loss, Top-1/Top-5 acc, Macro P/R/F1, confusion matrix).
    Returns `(test_loss, test_acc)` for backwards compatibility.
    """
    cfg = cfg or {}
    train_cfg = get_section(cfg, "training", default=cfg if is_mapping_config(cfg) else {})
    data_cfg = get_section(cfg, "data")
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

    model.to(resolved_device)
    metrics = compute_classification_metrics(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=resolved_device,
    )
    test_loss = float(metrics["loss"])
    test_acc = float(metrics["top1_acc"])
    top5_acc = float(metrics["top5_acc"])
    macro_p = float(metrics["macro_precision"])
    macro_r = float(metrics["macro_recall"])
    macro_f1 = float(metrics["macro_f1"])

    print(
        f"Test Evaluation ({source_label}) -> "
        f"Loss: {test_loss:.4f} | Top-1 Acc: {test_acc:.4f} | Top-5 Acc: {top5_acc:.4f} | "
        f"Macro P: {macro_p:.4f} | Macro R: {macro_r:.4f} | Macro F1: {macro_f1:.4f}"
    )

    class_names = load_cub_class_names(data_cfg.get("data_dir", "data")) if data_cfg else None
    top_confs = metrics["top_confusions"]
    if top_confs:
        print("Top confused species pairs (True -> Pred):")
        for cnt, true_i, pred_i in top_confs[:5]:
            t_name = class_names[true_i] if class_names and true_i < len(class_names) else f"Class {true_i}"
            p_name = class_names[pred_i] if class_names and pred_i < len(class_names) else f"Class {pred_i}"
            print(f"  {t_name} -> {p_name}: {cnt}")

    if confusion_matrix_path is not None:
        saved_cm = save_confusion_matrix_plot(
            confusion_matrix=metrics["confusion_matrix"],
            output_path=confusion_matrix_path,
            top_confusions=top_confs,
            class_names=class_names,
            title=f"Test Confusion Matrix (Top-1: {test_acc * 100:.2f}%, Macro F1: {macro_f1 * 100:.2f}%)",
        )
        print(f"Saved confusion matrix plot to {saved_cm}")

    tracker_cfg = get_section(cfg, "tracker")
    if bool(tracker_cfg.get("log_test_to_run", True)) and source_run_id:
        if log_summary_to_run(
            cfg=cfg,
            run_id=source_run_id,
            summary_metrics={
                "test/loss": test_loss,
                "test/acc": test_acc,
                "test/top5_acc": top5_acc,
                "test/macro_precision": macro_p,
                "test/macro_recall": macro_r,
                "test/macro_f1": macro_f1,
                "test/source": source_label,
            },
        ):
            print(f"Attached test metrics to W&B training run '{source_run_id}'.")

    return test_loss, test_acc
