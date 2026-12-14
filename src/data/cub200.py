import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets.utils import download_and_extract_archive

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config_utils import get_section, is_mapping_config

CUB_ARCHIVE_FILENAME = "CUB_200_2011.tgz"
CUB_EXTRACTED_FOLDER = "CUB_200_2011"
CUB_MD5 = "97eceeb196236b17998738112f37df78"
CUB_URLS = [
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _is_cub200_extracted(cub_dir: Path) -> bool:
    required = [
        cub_dir / "images.txt",
        cub_dir / "image_class_labels.txt",
        cub_dir / "train_test_split.txt",
        cub_dir / "images",
    ]
    return all(p.exists() for p in required)


def download_cub200(
    root: Union[str, Path] = "data",
    remove_finished: bool = False,
) -> Path:
    """
    Download and extract the CUB-200-2011 dataset into `root/CUB_200_2011`.
    Skips downloading if the extracted dataset files already exist.
    """
    root_path = Path(root).expanduser().resolve()
    cub_dir = root_path / CUB_EXTRACTED_FOLDER

    if _is_cub200_extracted(cub_dir):
        print(f"[CUB-200] Dataset already exists at: {cub_dir}")
        return cub_dir

    root_path.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None

    for url in CUB_URLS:
        try:
            print(f"[CUB-200] Downloading dataset from {url} into {root_path} ...")
            download_and_extract_archive(
                url=url,
                download_root=str(root_path),
                extract_root=str(root_path),
                filename=CUB_ARCHIVE_FILENAME,
                md5=CUB_MD5,
                remove_finished=remove_finished,
            )
            if _is_cub200_extracted(cub_dir):
                print(f"[CUB-200] Successfully extracted dataset to: {cub_dir}")
                return cub_dir
        except Exception as exc:
            last_err = exc
            print(f"[CUB-200] Warning: download attempt from {url} failed ({exc}).")

    raise RuntimeError(
        f"Failed to download and extract CUB-200-2011 into {root_path}."
    ) from last_err


def stratified_split_samples(
    samples: List[Tuple[Path, int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """
    Split `(path, label)` samples into `(train_samples, val_samples)` using
    deterministic stratified sampling per class.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    rng = random.Random(seed)
    by_class: Dict[int, List[Tuple[Path, int]]] = defaultdict(list)
    for sample in samples:
        by_class[sample[1]].append(sample)

    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []
    carry = 0.0

    for label in sorted(by_class.keys()):
        class_items = list(by_class[label])
        rng.shuffle(class_items)
        n = len(class_items)
        if n <= 1:
            train_samples.extend(class_items)
            continue

        exact_val = n * val_ratio + carry
        n_val = int(round(exact_val))
        n_val = max(1, min(n - 1, n_val))
        carry = exact_val - n_val

        val_samples.extend(class_items[:n_val])
        train_samples.extend(class_items[n_val:])

    return train_samples, val_samples


class CUB200Dataset(Dataset):
    """
    PyTorch Dataset for Caltech-UCSD Birds-200-2011 (CUB-200-2011).

    Reads official metadata files:
      - images.txt: `<image_id> <rel_path>`
      - image_class_labels.txt: `<image_id> <class_id>` (1..200 -> 0..199)
      - train_test_split.txt: `<image_id> <is_train>` (1 = train, 0 = test)
      - bounding_boxes.txt: `<image_id> <x> <y> <width> <height>` (optional)
    """

    def __init__(
        self,
        root: Union[str, Path] = "data",
        train: bool = True,
        transform: Optional[Callable] = None,
        download: bool = False,
        samples: Optional[List[Tuple[Path, int]]] = None,
        bboxes: Optional[Dict[Path, Tuple[float, float, float, float]]] = None,
        crop_bbox: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve()
        self.cub_dir = self.root / CUB_EXTRACTED_FOLDER
        self.train = train
        self.transform = transform
        self.crop_bbox = bool(crop_bbox)
        self.bboxes: Dict[Path, Tuple[float, float, float, float]] = dict(bboxes) if bboxes else {}

        if samples is not None:
            self.samples: List[Tuple[Path, int]] = list(samples)
            if self.crop_bbox and not self.bboxes:
                self.bboxes = self._load_bboxes()
            return

        if download:
            download_cub200(self.root)

        if not _is_cub200_extracted(self.cub_dir):
            raise FileNotFoundError(
                f"CUB-200-2011 dataset not found at '{self.cub_dir}'. "
                "Pass `download=True` or run `python src/data/cub200.py` first."
            )

        self.samples = self._load_metadata()
        self.bboxes = self._load_bboxes()

    def _read_image_paths(self) -> Dict[int, str]:
        images_file = self.cub_dir / "images.txt"
        img_paths: Dict[int, str] = {}
        with open(images_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_paths[int(parts[0])] = parts[1]
        return img_paths

    def _load_bboxes(self) -> Dict[Path, Tuple[float, float, float, float]]:
        images_file = self.cub_dir / "images.txt"
        bboxes_file = self.cub_dir / "bounding_boxes.txt"
        if not images_file.exists() or not bboxes_file.exists():
            return {}

        img_paths = self._read_image_paths()
        bboxes: Dict[Path, Tuple[float, float, float, float]] = {}
        with open(bboxes_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    img_id = int(parts[0])
                    if img_id in img_paths:
                        full_path = self.cub_dir / "images" / img_paths[img_id]
                        bboxes[full_path] = (
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )
        return bboxes

    def _load_metadata(self) -> List[Tuple[Path, int]]:
        labels_file = self.cub_dir / "image_class_labels.txt"
        split_file = self.cub_dir / "train_test_split.txt"

        img_paths = self._read_image_paths()

        labels: Dict[int, int] = {}
        with open(labels_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    # Convert 1-indexed class IDs (1..200) to 0-indexed (0..199)
                    labels[int(parts[0])] = int(parts[1]) - 1

        target_split = 1 if self.train else 0
        samples: List[Tuple[Path, int]] = []
        with open(split_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    img_id, is_train = int(parts[0]), int(parts[1])
                    if is_train == target_split:
                        full_path = self.cub_dir / "images" / img_paths[img_id]
                        samples.append((full_path, labels[img_id]))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.crop_bbox and img_path in self.bboxes:
            x, y, w, h = self.bboxes[img_path]
            img_w, img_h = image.size
            left = max(0, int(round(x)))
            top = max(0, int(round(y)))
            right = min(img_w, int(round(x + w)))
            bottom = min(img_h, int(round(y + h)))
            if right > left and bottom > top:
                image = image.crop((left, top, right, bottom))

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_cub200_transforms(
    image_size: int = 224,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return `(train_transform, val_transform)` for CUB-200-2011 images."""
    resize_dim = int(image_size * 256 / 224)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                (image_size, image_size),
                scale=(0.6, 1.0),
                ratio=(0.8, 1.25),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((resize_dim, resize_dim)),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def _extract_loader_settings(
    cfg: Union[Dict[str, Any], DictConfig],
) -> Dict[str, Any]:
    """Extract shared CUB-200 DataLoader configuration values from `cfg`."""
    data_cfg = get_section(cfg, "data")
    train_cfg = get_section(cfg, "training")
    mapping_cfg = cfg if is_mapping_config(cfg) else {}

    return {
        "data_dir": data_cfg.get("data_dir", mapping_cfg.get("data_dir", "data")),
        "image_size": int(data_cfg.get("image_size", mapping_cfg.get("image_size", 224))),
        "num_workers": int(data_cfg.get("num_workers", mapping_cfg.get("num_workers", 4))),
        "download": bool(data_cfg.get("download", mapping_cfg.get("download", True))),
        "val_split": float(data_cfg.get("val_split", mapping_cfg.get("val_split", 0.2))),
        "seed": int(data_cfg.get("seed", mapping_cfg.get("seed", 42))),
        "batch_size": int(train_cfg.get("batch_size", mapping_cfg.get("batch_size", 32))),
        "pin_memory": torch.cuda.is_available(),
    }


def create_dataloaders(
    cfg: Union[Dict[str, Any], DictConfig],
) -> Tuple[DataLoader, DataLoader]:
    """
    Create and return `(train_loader, val_loader)` for CUB-200-2011 from config
    using a stratified split (default 80/20) on the official train split.
    """
    settings = _extract_loader_settings(cfg)
    train_transform, val_transform = get_cub200_transforms(image_size=settings["image_size"])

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

    train_dataset = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=train_transform,
        download=False,
        samples=train_samples,
        bboxes=full_train_dataset.bboxes,
        crop_bbox=True,
    )
    val_dataset = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=val_transform,
        download=False,
        samples=val_samples,
        bboxes=full_train_dataset.bboxes,
        crop_bbox=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )

    return train_loader, val_loader


def create_test_dataloader(
    cfg: Union[Dict[str, Any], DictConfig],
) -> DataLoader:
    """
    Create and return `test_loader` for the official CUB-200-2011 test split (`is_train == 0`).
    """
    settings = _extract_loader_settings(cfg)
    _, test_transform = get_cub200_transforms(image_size=settings["image_size"])

    test_dataset = CUB200Dataset(
        root=settings["data_dir"],
        train=False,
        transform=test_transform,
        download=settings["download"],
    )

    return DataLoader(
        test_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
    )


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Invert channel normalization on a `(C, H, W)` image tensor to `(H, W, 3)` RGB in `[0, 1]`."""
    img = tensor.detach().cpu().float()
    if img.ndim == 4:
        img = img[0]
    mean_t = torch.tensor(mean, dtype=img.dtype).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype).view(-1, 1, 1)
    unnorm = (img * std_t + mean_t).clamp(0.0, 1.0)
    return unnorm.permute(1, 2, 0).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and extract the CUB-200-2011 dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root directory where CUB_200_2011 will be downloaded and extracted (default: data).",
    )
    parser.add_argument(
        "--remove-archive",
        action="store_true",
        help="Remove CUB_200_2011.tgz after extraction.",
    )
    args = parser.parse_args()
    download_cub200(root=args.data_dir, remove_finished=args.remove_archive)
