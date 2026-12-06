from pathlib import Path
from typing import Any, Dict, Tuple, Union

from omegaconf import DictConfig
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config_utils import get_section, is_mapping_config
from src.data.color_space import normalize_lab, rgb_to_lab
from src.data.cub200 import (
    CUB200Dataset,
    _extract_loader_settings,
    stratified_split_samples,
)


def get_colorization_transforms(
    image_size: int = 224,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return `(train_transform, val_transform)` yielding `[0, 1]` RGB tensors.
    ColorJitter and RandomErasing are intentionally omitted to preserve true colors.
    """
    resize_dim = int(image_size * 256 / 224)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop((image_size, image_size), scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((resize_dim, resize_dim)),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
    return train_transform, val_transform


class CUB200ColorizationDataset(Dataset):
    """Wraps `CUB200Dataset` to return normalized CIE Lab `(l_norm, ab_norm)` pairs."""

    def __init__(self, base_dataset: CUB200Dataset) -> None:
        super().__init__()
        self.base_dataset = base_dataset
        self.samples = base_dataset.samples
        self.bboxes = base_dataset.bboxes
        self.crop_bbox = base_dataset.crop_bbox

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_tensor, _ = self.base_dataset[index]
        lab = rgb_to_lab(rgb_tensor)
        return normalize_lab(lab)


def _extract_colorization_loader_settings(
    cfg: Union[Dict[str, Any], DictConfig],
) -> Dict[str, Any]:
    settings = _extract_loader_settings(cfg)
    color_cfg = get_section(cfg, "colorization")
    if is_mapping_config(color_cfg) and color_cfg.get("batch_size") is not None:
        settings["batch_size"] = int(color_cfg.get("batch_size"))
    return settings


def create_colorization_dataloaders(
    cfg: Union[Dict[str, Any], DictConfig],
) -> Tuple[DataLoader, DataLoader]:
    """
    Create `(train_loader, val_loader)` for colorization using the exact same
    stratified 80/20 split as classification.
    """
    settings = _extract_colorization_loader_settings(cfg)
    train_transform, val_transform = get_colorization_transforms(image_size=settings["image_size"])

    full_train_dataset = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=None,
        download=settings["download"],
    )
    train_samples, val_samples = stratified_split_samples(
        full_train_dataset.samples,
        val_ratio=settings["val_split"],
        seed=settings["seed"],
    )

    train_base = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=train_transform,
        download=False,
        samples=train_samples,
        bboxes=full_train_dataset.bboxes,
        crop_bbox=True,
    )
    val_base = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=val_transform,
        download=False,
        samples=val_samples,
        bboxes=full_train_dataset.bboxes,
        crop_bbox=False,
    )

    train_loader = DataLoader(
        CUB200ColorizationDataset(train_base),
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )
    val_loader = DataLoader(
        CUB200ColorizationDataset(val_base),
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )
    return train_loader, val_loader


def create_colorization_test_dataloader(
    cfg: Union[Dict[str, Any], DictConfig],
) -> DataLoader:
    """Create `test_loader` for colorization on the held-out CUB-200 test split."""
    settings = _extract_colorization_loader_settings(cfg)
    _, test_transform = get_colorization_transforms(image_size=settings["image_size"])

    test_base = CUB200Dataset(
        root=settings["data_dir"],
        train=False,
        transform=test_transform,
        download=settings["download"],
    )
    return DataLoader(
        CUB200ColorizationDataset(test_base),
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )


def load_image_for_colorization(
    image_path: Union[str, Path],
    image_size: int = 224,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load an image from `image_path` and return `(l_norm, rgb_tensor)` for inference.
    """
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found at '{img_path}'.")

    _, val_transform = get_colorization_transforms(image_size=image_size)
    with Image.open(img_path) as img:
        rgb_tensor = val_transform(img.convert("RGB"))
    l_norm, _ = normalize_lab(rgb_to_lab(rgb_tensor))
    return l_norm, rgb_tensor
