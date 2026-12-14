import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from omegaconf import DictConfig
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config_utils import get_section, is_mapping_config
from src.data.cub200 import (
    CUB200Dataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    stratified_split_samples,
)

CUB_CAPTIONS_FILENAME = "cub_captions.json"
HF_CUB_TRAIN_DATASET = "Multimodal-Fatima/CUB_train"
HF_CUB_TEST_DATASET = "Multimodal-Fatima/CUB_test"

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS: Tuple[str, ...] = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)

_HYPHEN_RE = re.compile(r"[-/]+")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s']")
_APOSTROPHE_RE = re.compile(r"(?:^'+|'+$|\s'+|'+\s)")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_caption(text: str) -> str:
    """
    Normalize a raw CUB caption into lowercase, whitespace-separated tokens.
    Hyphens and slashes are split into spaces (e.g. 'red-bellied' -> 'red bellied'),
    punctuation is removed, and whitespace is collapsed.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().lower()
    cleaned = _HYPHEN_RE.sub(" ", cleaned)
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def parse_description_field(
    description: str,
    deduplicate: bool = True,
) -> List[str]:
    """
    Split a multi-line `description` string into cleaned captions, dropping empty
    lines and optionally deduplicating exact matches while preserving order.
    """
    if not isinstance(description, str):
        return []

    captions: List[str] = []
    seen = set()
    for raw_line in description.splitlines():
        cleaned = clean_caption(raw_line)
        if not cleaned:
            continue
        if deduplicate:
            if cleaned in seen:
                continue
            seen.add(cleaned)
        captions.append(cleaned)
    return captions


def tokenize_caption(text: str) -> List[str]:
    """Tokenize a caption string into normalized word tokens."""
    cleaned = clean_caption(text)
    return cleaned.split() if cleaned else []


def _extract_hf_split_captions(
    dataset_name: str,
    split: str,
    deduplicate: bool = True,
) -> Dict[str, List[str]]:
    """Fetch `(file_name, description)` pairs from Hugging Face without decoding images."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `datasets` is required to download CUB captions. "
            "Install it with `uv sync --extra cpu` (or `pip install datasets`)."
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    keep_cols = [c for c in ("file_name", "description") if c in ds.column_names]
    drop_cols = [c for c in ds.column_names if c not in keep_cols]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)

    captions_map: Dict[str, List[str]] = {}
    for row in ds:
        file_name = Path(str(row["file_name"])).name
        description = str(row.get("description", ""))
        captions_map[file_name] = parse_description_field(
            description, deduplicate=deduplicate
        )
    return captions_map


def download_cub_captions(
    root: Union[str, Path] = "data",
    force: bool = False,
    deduplicate: bool = True,
) -> Path:
    """
    Download CUB-200-2011 captions from Hugging Face (`Multimodal-Fatima/CUB_train`
    and `CUB_test`), clean and deduplicate per-image captions, and cache them to
    `root/cub_captions.json` keyed by image basename (`file_name`).
    """
    root_path = Path(root).expanduser().resolve()
    cache_path = root_path / CUB_CAPTIONS_FILENAME

    if cache_path.exists() and not force:
        print(f"[CUB-Captions] Using cached captions at: {cache_path}")
        return cache_path

    root_path.mkdir(parents=True, exist_ok=True)
    print(f"[CUB-Captions] Fetching captions from {HF_CUB_TRAIN_DATASET} ...")
    train_caps = _extract_hf_split_captions(
        HF_CUB_TRAIN_DATASET, split="train", deduplicate=deduplicate
    )
    print(f"[CUB-Captions] Fetching captions from {HF_CUB_TEST_DATASET} ...")
    test_caps = _extract_hf_split_captions(
        HF_CUB_TEST_DATASET, split="test", deduplicate=deduplicate
    )

    merged: Dict[str, List[str]] = {}
    merged.update(train_caps)
    merged.update(test_caps)

    tmp_path = cache_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, sort_keys=True)
    tmp_path.replace(cache_path)

    total_captions = sum(len(v) for v in merged.values())
    print(
        f"[CUB-Captions] Cached {len(merged)} images ({total_captions} captions) -> {cache_path}"
    )
    return cache_path


def load_cub_captions(
    root: Union[str, Path] = "data",
    download: bool = True,
) -> Dict[str, List[str]]:
    """Load cached CUB captions keyed by image basename (`file_name`)."""
    root_path = Path(root).expanduser().resolve()
    cache_path = root_path / CUB_CAPTIONS_FILENAME

    if not cache_path.exists():
        if not download:
            raise FileNotFoundError(
                f"CUB captions cache not found at '{cache_path}'. "
                "Pass `download=True` or run `python src/data/captioning.py` first."
            )
        download_cub_captions(root=root_path, force=False)

    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid captions cache format in '{cache_path}'.")
    return {str(k): [str(c) for c in v] for k, v in data.items() if v}


class CaptionVocabulary:
    """Word-level vocabulary with `<pad>`, `<bos>`, `<eos>`, `<unk>` special tokens."""

    def __init__(self, tokens: Sequence[str]) -> None:
        self.itos: List[str] = list(tokens)
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        for special in SPECIAL_TOKENS:
            if special not in self.stoi:
                raise ValueError(f"Vocabulary missing required special token: '{special}'.")

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def bos_idx(self) -> int:
        return self.stoi[BOS_TOKEN]

    @property
    def eos_idx(self) -> int:
        return self.stoi[EOS_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK_TOKEN]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(
        cls,
        captions: Iterable[str],
        min_freq: int = 2,
    ) -> "CaptionVocabulary":
        """Build a deterministic vocabulary from `captions` keeping words with freq >= `min_freq`."""
        counter: Counter = Counter()
        for caption in captions:
            counter.update(tokenize_caption(caption))

        sorted_words = sorted(
            (
                word
                for word, freq in counter.items()
                if freq >= int(min_freq) and word not in SPECIAL_TOKENS
            ),
            key=lambda w: (-counter[w], w),
        )
        return cls([*SPECIAL_TOKENS, *sorted_words])

    def encode(
        self,
        text: str,
        max_len: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """Encode a caption string into token IDs, optionally truncating to `max_len`."""
        tokens = tokenize_caption(text)
        if max_len is not None:
            reserve = 2 if add_special_tokens else 0
            limit = max(0, int(max_len) - reserve)
            tokens = tokens[:limit]

        ids = [self.stoi.get(tok, self.unk_idx) for tok in tokens]
        if add_special_tokens:
            return [self.bos_idx, *ids, self.eos_idx]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
        stop_at_eos: bool = True,
    ) -> str:
        """Decode token IDs back into a human-readable caption string."""
        words: List[str] = []
        specials = set(SPECIAL_TOKENS)
        for raw_idx in token_ids:
            idx = int(raw_idx)
            if idx < 0 or idx >= len(self.itos):
                continue
            tok = self.itos[idx]
            if stop_at_eos and tok == EOS_TOKEN:
                break
            if skip_special_tokens and tok in specials:
                continue
            words.append(tok)
        return " ".join(words)

    def to_dict(self) -> Dict[str, Any]:
        return {"itos": list(self.itos)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaptionVocabulary":
        if "itos" not in data or not isinstance(data["itos"], list):
            raise ValueError("Invalid vocabulary dictionary: missing 'itos' list.")
        return cls(data["itos"])

    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CaptionVocabulary":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def get_captioning_transforms(
    image_size: int = 224,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return `(train_transform, eval_transform)` for image captioning.
    Preserves bird colors (no ColorJitter or RandomErasing) so visual features
    stay consistent with color descriptions in the captions.
    """
    resize_dim = int(image_size * 256 / 224)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                (image_size, image_size),
                scale=(0.8, 1.0),
                ratio=(0.85, 1.15),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((resize_dim, resize_dim)),
            transforms.CenterCrop((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def load_image_for_captioning(
    image_path: Union[str, Path],
    image_size: int = 224,
) -> Tuple[torch.Tensor, Image.Image]:
    """Load an RGB image and return `(normalized_tensor, pil_image)`."""
    _, eval_transform = get_captioning_transforms(image_size=image_size)
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
    tensor = eval_transform(rgb)
    return tensor, rgb


class CUB200CaptionDataset(Dataset):
    """
    PyTorch Dataset pairing CUB-200-2011 images with cleaned captions.

    - When `sampling="random"` (default for train) or `is_eval=True`, each item
      corresponds to one image; training samples 1 random caption per access,
      while evaluation deterministically uses caption 0 for teacher-forced loss
      and returns all reference captions for multi-reference BLEU / ROUGE-L.
    - When `sampling="all"` (train only), flattens every `(image, caption)` pair.
    """

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        captions_by_filename: Dict[str, List[str]],
        vocab: CaptionVocabulary,
        transform: Optional[Callable] = None,
        max_len: int = 36,
        sampling: str = "random",
        is_eval: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        mode = str(sampling).strip().lower()
        if mode not in ("random", "all"):
            raise ValueError(
                f"Unsupported caption_sampling '{sampling}'. Expected 'random' or 'all'."
            )

        self.vocab = vocab
        self.transform = transform
        self.max_len = int(max_len)
        self.sampling = "random" if is_eval else mode
        self.is_eval = bool(is_eval)
        self._rng = random.Random(seed)

        self.items: List[Tuple[Path, List[str], Optional[int]]] = []
        missing = 0
        for img_path, _label in samples:
            caps = captions_by_filename.get(img_path.name)
            if not caps:
                missing += 1
                continue
            if self.sampling == "all":
                for cap_idx in range(len(caps)):
                    self.items.append((img_path, caps, cap_idx))
            else:
                self.items.append((img_path, caps, 0 if self.is_eval else None))

        if not self.items:
            raise ValueError(
                "No image/caption pairs found. Ensure `cub_captions.json` matches your CUB-200 images."
            )
        if missing > 0:
            print(f"[CUB-Captions] Warning: skipped {missing} images without captions.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        img_path, caps, fixed_idx = self.items[index]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        if fixed_idx is not None:
            caption = caps[fixed_idx]
        else:
            caption = caps[self._rng.randrange(len(caps))]

        token_ids = torch.tensor(
            self.vocab.encode(caption, max_len=self.max_len, add_special_tokens=True),
            dtype=torch.long,
        )
        return image, token_ids, list(caps)


def make_caption_collate_fn(pad_idx: int) -> Callable:
    """Return a collate function that pads token sequences to the batch max length."""

    def _collate(
        batch: Sequence[Tuple[torch.Tensor, torch.Tensor, List[str]]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[str]]]:
        images = torch.stack([item[0] for item in batch], dim=0)
        token_seqs = [item[1] for item in batch]
        references = [item[2] for item in batch]
        lengths = torch.tensor([len(seq) for seq in token_seqs], dtype=torch.long)

        max_seq_len = int(lengths.max().item())
        padded = torch.full(
            (len(batch), max_seq_len),
            fill_value=int(pad_idx),
            dtype=torch.long,
        )
        for i, seq in enumerate(token_seqs):
            padded[i, : len(seq)] = seq

        return images, padded, lengths, references

    return _collate


def _extract_caption_loader_settings(
    cfg: Union[Dict[str, Any], DictConfig],
) -> Dict[str, Any]:
    data_cfg = get_section(cfg, "data")
    cap_cfg = get_section(cfg, "captioning")
    mapping_cfg = cfg if is_mapping_config(cfg) else {}

    return {
        "data_dir": data_cfg.get("data_dir", mapping_cfg.get("data_dir", "data")),
        "image_size": int(data_cfg.get("image_size", mapping_cfg.get("image_size", 224))),
        "num_workers": int(data_cfg.get("num_workers", mapping_cfg.get("num_workers", 4))),
        "download": bool(data_cfg.get("download", mapping_cfg.get("download", True))),
        "val_split": float(data_cfg.get("val_split", mapping_cfg.get("val_split", 0.2))),
        "seed": int(data_cfg.get("seed", mapping_cfg.get("seed", 42))),
        "batch_size": int(cap_cfg.get("batch_size", mapping_cfg.get("batch_size", 32))),
        "min_freq": int(cap_cfg.get("min_freq", mapping_cfg.get("min_freq", 2))),
        "max_len": int(cap_cfg.get("max_len", mapping_cfg.get("max_len", 36))),
        "caption_sampling": str(
            cap_cfg.get("caption_sampling", mapping_cfg.get("caption_sampling", "random"))
        ),
        "pin_memory": torch.cuda.is_available(),
    }


def create_captioning_dataloaders(
    cfg: Union[Dict[str, Any], DictConfig],
    vocab: Optional[CaptionVocabulary] = None,
) -> Tuple[DataLoader, DataLoader, CaptionVocabulary]:
    """
    Create `(train_loader, val_loader, vocab)` for CUB-200-2011 captioning.
    The vocabulary is built strictly from the training split unless `vocab` is provided.
    """
    settings = _extract_caption_loader_settings(cfg)
    train_transform, eval_transform = get_captioning_transforms(image_size=settings["image_size"])

    full_train = CUB200Dataset(
        root=settings["data_dir"],
        train=True,
        transform=None,
        download=settings["download"],
    )
    train_samples, val_samples = stratified_split_samples(
        full_train.samples,
        val_ratio=settings["val_split"],
        seed=settings["seed"],
    )
    captions_by_filename = load_cub_captions(
        root=settings["data_dir"],
        download=settings["download"],
    )

    if vocab is None:
        train_captions = [
            cap
            for img_path, _ in train_samples
            for cap in captions_by_filename.get(img_path.name, [])
        ]
        vocab = CaptionVocabulary.build(train_captions, min_freq=settings["min_freq"])

    train_dataset = CUB200CaptionDataset(
        samples=train_samples,
        captions_by_filename=captions_by_filename,
        vocab=vocab,
        transform=train_transform,
        max_len=settings["max_len"],
        sampling=settings["caption_sampling"],
        is_eval=False,
        seed=settings["seed"],
    )
    val_dataset = CUB200CaptionDataset(
        samples=val_samples,
        captions_by_filename=captions_by_filename,
        vocab=vocab,
        transform=eval_transform,
        max_len=settings["max_len"],
        sampling="random",
        is_eval=True,
        seed=settings["seed"],
    )

    collate_fn = make_caption_collate_fn(vocab.pad_idx)
    train_loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, vocab


def create_captioning_test_dataloader(
    cfg: Union[Dict[str, Any], DictConfig],
    vocab: CaptionVocabulary,
) -> DataLoader:
    """Create `test_loader` for the official CUB-200-2011 test split with captions."""
    settings = _extract_caption_loader_settings(cfg)
    _, eval_transform = get_captioning_transforms(image_size=settings["image_size"])

    test_base = CUB200Dataset(
        root=settings["data_dir"],
        train=False,
        transform=None,
        download=settings["download"],
    )
    captions_by_filename = load_cub_captions(
        root=settings["data_dir"],
        download=settings["download"],
    )
    test_dataset = CUB200CaptionDataset(
        samples=test_base.samples,
        captions_by_filename=captions_by_filename,
        vocab=vocab,
        transform=eval_transform,
        max_len=settings["max_len"],
        sampling="random",
        is_eval=True,
        seed=settings["seed"],
    )
    return DataLoader(
        test_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
        collate_fn=make_caption_collate_fn(vocab.pad_idx),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and cache CUB-200-2011 captions from Hugging Face."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root directory where cub_captions.json will be cached (default: data).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite cub_captions.json even if it already exists.",
    )
    args = parser.parse_args()
    download_cub_captions(root=args.data_dir, force=args.force)
