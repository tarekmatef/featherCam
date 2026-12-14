from pathlib import Path
import textwrap
from typing import Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch

from src.data.cub200 import IMAGENET_MEAN, IMAGENET_STD


def _denormalize_image(tensor: torch.Tensor) -> torch.Tensor:
    """Convert an ImageNet-normalized `(3, H, W)` tensor back to `[0, 1]` `(H, W, 3)`."""
    img = tensor.detach().cpu().float()
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img.dtype).view(3, 1, 1)
    img = (img * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0)


def save_captioning_grid(
    images: torch.Tensor,
    predictions: Sequence[str],
    references: Sequence[Sequence[str]],
    output_path: Union[str, Path],
    max_samples: int = 4,
    max_refs: int = 2,
) -> Path:
    """
    Save a vertical visualization grid showing each bird image alongside its
    generated caption and up to `max_refs` ground-truth reference captions.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    count = min(int(max_samples), int(images.size(0)), len(predictions), len(references))
    if count <= 0:
        raise ValueError("Cannot save captioning grid with 0 samples.")

    fig, axes = plt.subplots(count, 2, figsize=(11, 3.2 * count), gridspec_kw={"width_ratios": [1, 2.2]})
    if count == 1:
        axes = [axes]

    for idx in range(count):
        ax_img, ax_txt = axes[idx]
        ax_img.imshow(_denormalize_image(images[idx]).numpy())
        ax_img.axis("off")

        pred_wrapped = textwrap.fill(f"Pred: {predictions[idx]}", width=62)
        ref_lines = [
            textwrap.fill(f"Ref {r_i + 1}: {ref}", width=62)
            for r_i, ref in enumerate(references[idx][:max_refs])
        ]
        body = "\n\n".join([pred_wrapped, *ref_lines])

        ax_txt.axis("off")
        ax_txt.text(
            0.0,
            0.5,
            body,
            va="center",
            ha="left",
            fontsize=10,
            family="monospace",
            transform=ax_txt.transAxes,
        )

    fig.tight_layout()
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def save_caption_prediction(
    pil_image: Image.Image,
    prediction: str,
    output_path: Union[str, Path],
) -> Path:
    """Save a single bird image with its predicted caption rendered underneath."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(pil_image)
    ax.axis("off")
    wrapped = textwrap.fill(prediction, width=55)
    ax.set_title(wrapped, fontsize=11, pad=12)

    fig.tight_layout()
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target
