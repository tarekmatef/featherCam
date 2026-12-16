import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

# Override Colab/Jupyter inline MPLBACKEND before importing matplotlib into an isolated venv
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.cub200 import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class GradCAMSample:
    """Container for a single Grad-CAM visualization entry."""

    image: torch.Tensor       # Normalized (3, H, W) tensor
    cam: torch.Tensor         # Upsampled (H, W) heatmap in [0, 1]
    true_label: int
    pred_label: int
    confidence: float
    true_name: str
    pred_name: str


def resolve_target_layer(model: nn.Module) -> nn.Module:
    """
    Resolve the default final convolutional block/layer for Grad-CAM.

    Supports:
      - `FeatherNext` (`model.stages[-1][-1]`)
      - `timm` ConvNeXt (`model.stages[-1].blocks[-1]`)
      - Generic fallback: last `nn.Conv2d` in `model.modules()`
    """
    stages = getattr(model, "stages", None)
    if stages is not None and len(stages) > 0:
        last_stage = stages[-1]
        blocks = getattr(last_stage, "blocks", None)
        if blocks is not None and len(blocks) > 0:
            return blocks[-1]
        if isinstance(last_stage, nn.Sequential) and len(last_stage) > 0:
            return last_stage[-1]
        if isinstance(last_stage, nn.Module):
            return last_stage

    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv

    raise ValueError(
        f"Could not automatically resolve a convolutional target layer for {type(model).__name__}. "
        "Pass `target_layer` explicitly."
    )


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Selvaraju et al., ICCV 2017).

    Hooks the target convolutional layer to capture forward activations `A^k`
    and backward gradients `d(y^c)/d(A^k)`, then computes:
        alpha_k^c = mean_{i,j}(d(y^c)/d(A_{i,j}^k))
        L_GradCAM^c = ReLU(sum_k alpha_k^c * A^k)
    followed by bilinear upsampling to the input spatial resolution.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer or resolve_target_layer(model)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def close(self) -> None:
        """Remove registered forward/backward hooks."""
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None
        if self._bwd_handle is not None:
            self._bwd_handle.remove()
            self._bwd_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def generate(
        self,
        images: torch.Tensor,
        target_class: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Grad-CAM heatmaps for a batch of images `(B, C, H, W)`.

        Returns:
            `cams`: `(B, H, W)` normalized heatmaps in `[0, 1]`
            `pred_classes`: `(B,)` argmax predicted class indices
            `pred_probs`: `(B,)` softmax confidence for the predicted class
        """
        if images.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(images.shape)}.")

        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None

        try:
            with torch.enable_grad():
                x = images.detach().requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)
                probs = torch.softmax(logits.detach(), dim=1)
                pred_probs, pred_classes = probs.max(dim=1)

                if target_class is None:
                    targets = pred_classes
                elif isinstance(target_class, int):
                    targets = torch.full(
                        (images.size(0),),
                        fill_value=int(target_class),
                        dtype=torch.long,
                        device=logits.device,
                    )
                elif isinstance(target_class, torch.Tensor):
                    targets = target_class.to(device=logits.device, dtype=torch.long).view(-1)
                else:
                    targets = torch.tensor(
                        list(target_class), dtype=torch.long, device=logits.device
                    )

                selected_scores = logits.gather(1, targets.unsqueeze(1)).sum()
                selected_scores.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Grad-CAM hooks did not capture activations/gradients. "
                    "Ensure `target_layer` participates in the forward pass."
                )

            # alpha_k^c: global average pool of gradients over (H_f, W_f)
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))

            # Bilinearly upsample coarse (H_f, W_f) map to input (H, W)
            cam = F.interpolate(
                cam,
                size=images.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            # Per-sample min-max normalization to [0, 1]
            flat = cam.view(cam.size(0), -1)
            cam_min = flat.min(dim=1).values.view(-1, 1, 1)
            cam_max = flat.max(dim=1).values.view(-1, 1, 1)
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

            return cam.detach().cpu(), pred_classes.detach().cpu(), pred_probs.detach().cpu()
        finally:
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()


def denormalize_imagenet(image_tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized `(3, H, W)` tensor to `(H, W, 3)` float numpy in `[0, 1]`."""
    img = image_tensor.detach().cpu().float()
    if img.ndim == 4:
        img = img.squeeze(0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img.dtype).view(3, 1, 1)
    img = (img * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def overlay_cam(
    rgb_image: np.ndarray,
    cam: Union[torch.Tensor, np.ndarray],
    alpha: float = 0.45,
    cmap_name: str = "jet",
) -> np.ndarray:
    """Blend an `(H, W)` heatmap in `[0, 1]` onto an `(H, W, 3)` RGB image in `[0, 1]`."""
    cam_np = cam.detach().cpu().numpy() if isinstance(cam, torch.Tensor) else np.asarray(cam)
    cam_np = np.clip(cam_np, 0.0, 1.0)
    heatmap = plt.get_cmap(cmap_name)(cam_np)[..., :3]
    blended = (1.0 - float(alpha)) * rgb_image + float(alpha) * heatmap
    return np.clip(blended, 0.0, 1.0)


def load_cub_class_names(data_dir: Union[str, Path] = "data") -> List[str]:
    """Load human-readable CUB-200 species names from `classes.txt` if present."""
    classes_file = Path(data_dir).expanduser().resolve() / "CUB_200_2011" / "classes.txt"
    if not classes_file.exists():
        return [f"Class {i}" for i in range(200)]

    names: List[Tuple[int, str]] = []
    with open(classes_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                idx = int(parts[0]) - 1
                raw = parts[1].split(".", 1)[-1].replace("_", " ")
                names.append((idx, raw))
    names.sort(key=lambda item: item[0])
    return [name for _, name in names]


def _format_label(idx: int, class_names: Optional[Sequence[str]]) -> str:
    if class_names is not None and 0 <= idx < len(class_names):
        return class_names[idx]
    return f"Class {idx}"


def save_gradcam_single(
    image_tensor: torch.Tensor,
    cam: torch.Tensor,
    output_path: Union[str, Path],
    title: Optional[str] = None,
    alpha: float = 0.45,
) -> Path:
    """Save a 3-panel `Original | Grad-CAM Heatmap | Overlay` figure for one image."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb = denormalize_imagenet(image_tensor)
    cam_np = cam.detach().cpu().numpy()
    blended = overlay_cam(rgb, cam_np, alpha=alpha)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(rgb)
    axes[0].set_title("Original Image")
    axes[1].imshow(cam_np, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[2].imshow(blended)
    axes[2].set_title("Grad-CAM Overlay")

    for ax in axes:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_gradcam_grid(
    samples: Sequence[GradCAMSample],
    output_path: Union[str, Path],
    title: Optional[str] = None,
    alpha: float = 0.45,
) -> Path:
    """
    Save an `N x 2` grid (`Original | Grad-CAM Overlay`) annotated with true/predicted species
    and confidence. Titles are colored green for correct predictions and red for errors.
    """
    if not samples:
        raise ValueError("Cannot save Grad-CAM grid for an empty sample list.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(samples)
    fig, axes = plt.subplots(n, 2, figsize=(8.5, 3.4 * n))
    axes = np.asarray(axes).reshape(n, 2)

    for row, sample in enumerate(samples):
        rgb = denormalize_imagenet(sample.image)
        blended = overlay_cam(rgb, sample.cam, alpha=alpha)
        is_correct = sample.true_label == sample.pred_label
        status_color = "#1b7f3a" if is_correct else "#b42318"

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"True: {sample.true_name}", fontsize=9.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(blended)
        axes[row, 1].set_title(
            f"Pred: {sample.pred_name} ({sample.confidence * 100:.1f}%)",
            fontsize=9.5,
            color=status_color,
            fontweight="bold",
        )
        axes[row, 1].axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_gradcam_report(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    output_dir: Union[str, Path],
    class_names: Optional[Sequence[str]] = None,
    num_correct: int = 4,
    num_wrong: int = 4,
    target_layer: Optional[nn.Module] = None,
    alpha: float = 0.45,
) -> dict:
    """
    Collect up to `num_correct` correctly classified and `num_wrong` misclassified samples
    from `dataloader`, compute Grad-CAM overlays, and save report-ready figures into `output_dir`.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    correct_samples: List[GradCAMSample] = []
    wrong_samples: List[GradCAMSample] = []

    model.to(device)
    model.eval()

    with GradCAM(model, target_layer=target_layer) as gradcam:
        for images, labels in dataloader:
            if len(correct_samples) >= num_correct and len(wrong_samples) >= num_wrong:
                break

            images_dev = images.to(device)
            labels_cpu = labels.detach().cpu()

            with torch.no_grad():
                logits = model(images_dev)
                preds_cpu = logits.argmax(dim=1).cpu()

            selected_indices: List[int] = []
            for idx in range(images.size(0)):
                is_correct = int(preds_cpu[idx]) == int(labels_cpu[idx])
                if is_correct and len(correct_samples) + sum(
                    1 for j in selected_indices if int(preds_cpu[j]) == int(labels_cpu[j])
                ) < num_correct:
                    selected_indices.append(idx)
                elif (not is_correct) and len(wrong_samples) + sum(
                    1 for j in selected_indices if int(preds_cpu[j]) != int(labels_cpu[j])
                ) < num_wrong:
                    selected_indices.append(idx)

            if not selected_indices:
                continue

            sub_images = images_dev[selected_indices]
            cams, pred_classes, pred_probs = gradcam.generate(sub_images)

            for local_i, batch_i in enumerate(selected_indices):
                true_id = int(labels_cpu[batch_i])
                pred_id = int(pred_classes[local_i])
                sample = GradCAMSample(
                    image=images[batch_i].detach().cpu(),
                    cam=cams[local_i],
                    true_label=true_id,
                    pred_label=pred_id,
                    confidence=float(pred_probs[local_i]),
                    true_name=_format_label(true_id, class_names),
                    pred_name=_format_label(pred_id, class_names),
                )
                if true_id == pred_id and len(correct_samples) < num_correct:
                    correct_samples.append(sample)
                elif true_id != pred_id and len(wrong_samples) < num_wrong:
                    wrong_samples.append(sample)

    saved: dict = {
        "correct_count": len(correct_samples),
        "wrong_count": len(wrong_samples),
        "correct_path": None,
        "wrong_path": None,
        "summary_path": None,
    }

    if correct_samples:
        saved["correct_path"] = save_gradcam_grid(
            correct_samples,
            out_dir / "gradcam_correct.png",
            title="Grad-CAM: Correctly Classified Predictions",
            alpha=alpha,
        )
    if wrong_samples:
        saved["wrong_path"] = save_gradcam_grid(
            wrong_samples,
            out_dir / "gradcam_wrong.png",
            title="Grad-CAM: Misclassified Predictions",
            alpha=alpha,
        )

    combined = correct_samples + wrong_samples
    if combined:
        saved["summary_path"] = save_gradcam_grid(
            combined,
            out_dir / "gradcam_summary.png",
            title="Grad-CAM Explanations (Correct & Misclassified)",
            alpha=alpha,
        )

    return saved
