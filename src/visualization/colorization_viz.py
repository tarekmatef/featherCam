import os
from pathlib import Path
from typing import Optional, Tuple, Union

# Override Colab/Jupyter inline MPLBACKEND before importing matplotlib into an isolated venv
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

from src.data.color_space import lab_norm_to_rgb


def _tensor_to_uint8_hwc(rgb_tensor: torch.Tensor) -> "torch.Tensor":
    return (rgb_tensor.detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0)


def save_colorization_grid(
    l_batch: torch.Tensor,
    pred_ab_batch: torch.Tensor,
    target_ab_batch: torch.Tensor,
    output_path: Union[str, Path],
    max_samples: int = 4,
) -> Path:
    """
    Save an `N x 3` comparison grid (`Grayscale Input | Predicted Color | Ground Truth`).
    """
    n = min(int(max_samples), l_batch.size(0))
    if n <= 0:
        raise ValueError("Cannot save colorization grid for an empty batch.")

    l_sub = l_batch[:n].detach().cpu()
    pred_sub = pred_ab_batch[:n].detach().cpu()
    target_sub = target_ab_batch[:n].detach().cpu()

    pred_rgb = lab_norm_to_rgb(l_sub, pred_sub)
    target_rgb = lab_norm_to_rgb(l_sub, target_sub)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    axes = axes.reshape(n, 3)
    titles = ("Grayscale Input", "Predicted Color", "Ground Truth")

    for row in range(n):
        gray_img = l_sub[row, 0].clamp(0.0, 1.0).numpy()
        pred_img = pred_rgb[row].clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        gt_img = target_rgb[row].clamp(0.0, 1.0).permute(1, 2, 0).numpy()

        axes[row, 0].imshow(gray_img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 1].imshow(pred_img)
        axes[row, 2].imshow(gt_img)

        for col in range(3):
            if row == 0:
                axes[row, col].set_title(titles[col])
            axes[row, col].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_colorized_prediction(
    l_norm: torch.Tensor,
    pred_ab: torch.Tensor,
    output_path: Union[str, Path],
    comparison_path: Optional[Union[str, Path]] = None,
    target_rgb: Optional[torch.Tensor] = None,
) -> Tuple[Path, Optional[Path]]:
    """
    Save a single colorized prediction image and an optional side-by-side comparison plot
    (including `Original / Target` when `target_rgb` is provided).
    """
    l_single = l_norm.squeeze(0) if l_norm.ndim == 4 else l_norm
    ab_single = pred_ab.squeeze(0) if pred_ab.ndim == 4 else pred_ab

    rgb_pred = lab_norm_to_rgb(l_single.detach().cpu(), ab_single.detach().cpu())
    rgb_uint8 = _tensor_to_uint8_hwc(rgb_pred).numpy()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_uint8).save(out_path)

    saved_comp: Optional[Path] = None
    if comparison_path is not None:
        comp_path = Path(comparison_path)
        comp_path.parent.mkdir(parents=True, exist_ok=True)

        ncols = 3 if target_rgb is not None else 2
        fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))
        gray_img = l_single[0].detach().cpu().clamp(0.0, 1.0).numpy()
        axes[0].imshow(gray_img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0].set_title("Grayscale Input")
        axes[0].axis("off")

        axes[1].imshow(rgb_uint8)
        axes[1].set_title("Predicted Color" if target_rgb is not None else "Colorized Output")
        axes[1].axis("off")

        if target_rgb is not None:
            target_single = target_rgb.squeeze(0) if target_rgb.ndim == 4 else target_rgb
            target_uint8 = _tensor_to_uint8_hwc(target_single).numpy()
            axes[2].imshow(target_uint8)
            axes[2].set_title("Original / Target")
            axes[2].axis("off")

        fig.tight_layout()
        fig.savefig(comp_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_comp = comp_path

    return out_path, saved_comp
