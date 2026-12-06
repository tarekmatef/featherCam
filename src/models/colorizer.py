from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
import torch.nn.functional as F

from src.config_utils import get_section
from src.data.color_space import l_to_encoder_input
from src.tracking.wandb_tracker import load_model_from_wandb, resolve_artifact_ref
from src.training.checkpoint import load_checkpoint


class _ConvBlock(nn.Module):
    """Two 3x3 Conv-BatchNorm-GELU layers for U-Net feature refinement."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    """Bilinear upsampling block with optional skip concatenation and conv refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = _ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat((x, skip), dim=1)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)


class UNetColorizationDecoder(nn.Module):
    """
    Multi-scale U-Net decoder turning 4 encoder feature maps `[f0, f1, f2, f3]`
    plus full-resolution `l_norm` into normalized `(a, b)` channels in `[-1, 1]`.
    """

    def __init__(
        self,
        encoder_channels: Sequence[int],
        decoder_channels: Tuple[int, int, int, int, int] = (512, 256, 128, 64, 32),
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError(
                f"Expected 4 encoder feature channel sizes, got {len(encoder_channels)}."
            )

        c0, c1, c2, c3 = (int(c) for c in encoder_channels)
        d0, d1, d2, d3, d4 = (int(d) for d in decoder_channels)

        self.up1 = _UpBlock(c3, c2, d0)   # stride 32 -> 16 (concat f2)
        self.up2 = _UpBlock(d0, c1, d1)   # stride 16 -> 8  (concat f1)
        self.up3 = _UpBlock(d1, c0, d2)   # stride 8  -> 4  (concat f0)
        self.up4 = _UpBlock(d2, 0, d3)    # stride 4  -> 2  (stem has no stride-2 skip)
        self.up5 = _UpBlock(d3, 1, d4)    # stride 2  -> 1  (concat l_norm)
        self.head = nn.Conv2d(d4, 2, kernel_size=1)

    def forward(
        self,
        features: Sequence[torch.Tensor],
        l_norm: torch.Tensor,
    ) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError(f"Expected 4 encoder feature maps, got {len(features)}.")

        f0, f1, f2, f3 = features
        x = self.up1(f3, f2)
        x = self.up2(x, f1)
        x = self.up3(x, f0)
        x = self.up4(x)
        x = self.up5(x, l_norm)
        return torch.tanh(self.head(x))


class MockColorizationEncoder(nn.Module):
    """Lightweight 4-stage strided CNN encoder mimicking `timm` `forward_intermediates`."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_info = [
            {"num_chs": 16, "reduction": 4, "module": "stage0"},
            {"num_chs": 32, "reduction": 8, "module": "stage1"},
            {"num_chs": 64, "reduction": 16, "module": "stage2"},
            {"num_chs": 128, "reduction": 32, "module": "stage3"},
        ]
        self.stage0 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=4, padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )

    def forward_intermediates(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        f0 = self.stage0(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return f3, [f0, f1, f2, f3]


class ColorizationModel(nn.Module):
    """Visual encoder + U-Net decoder for CIE Lab `(L -> ab)` image colorization."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: UNetColorizationDecoder,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = bool(freeze_encoder)
        self.set_encoder_frozen(self.freeze_encoder)

    def set_encoder_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze encoder parameters and keep frozen encoders in eval mode."""
        self.freeze_encoder = bool(frozen)
        for param in self.encoder.parameters():
            param.requires_grad = not self.freeze_encoder
        if self.freeze_encoder:
            self.encoder.eval()
        else:
            self.encoder.train()

    def train(self, mode: bool = True) -> "ColorizationModel":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, l_norm: torch.Tensor) -> torch.Tensor:
        enc_in = l_to_encoder_input(l_norm)
        if self.freeze_encoder:
            with torch.no_grad():
                _, feats = self.encoder.forward_intermediates(enc_in)
        else:
            _, feats = self.encoder.forward_intermediates(enc_in)
        return self.decoder(feats, l_norm)


def _build_convnext_encoder(
    cfg: Union[Dict[str, Any], DictConfig],
    color_cfg: Union[Dict[str, Any], DictConfig],
    device: Union[str, torch.device],
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[nn.Module, List[int]]:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for encoder_name='convnext'. Install it with `pip install timm`."
        ) from exc

    encoder_source = str(color_cfg.get("encoder_source", "wandb")).strip().lower()
    valid_sources = ("wandb", "checkpoint", "pretrained", "none")
    if encoder_source not in valid_sources:
        raise ValueError(
            f"Unsupported encoder_source: '{encoder_source}'. Expected one of {valid_sources}."
        )

    encoder = timm.create_model(
        "convnext_base.fb_in22k_ft_in1k_384",
        pretrained=(encoder_source == "pretrained"),
        num_classes=200,
    )

    if encoder_source == "wandb":
        artifact_name = color_cfg.get("encoder_artifact", "convnext-weights:latest")
        artifact_ref = resolve_artifact_ref(cfg, artifact_name=artifact_name)
        loader = _load_wandb_fn or load_model_from_wandb
        loader(encoder, artifact_ref=artifact_ref, device=device)
    elif encoder_source == "checkpoint":
        ckpt_path = color_cfg.get("encoder_checkpoint")
        if not ckpt_path:
            raise ValueError(
                "`colorization.encoder_checkpoint` must be set when `encoder_source='checkpoint'`."
            )
        load_checkpoint(filepath=ckpt_path, model=encoder, device=device)

    encoder_channels = [int(info["num_chs"]) for info in encoder.feature_info]
    return encoder, encoder_channels


def build_colorization_model(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    device: Union[str, torch.device] = "cpu",
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> ColorizationModel:
    """Instantiate a `ColorizationModel` configured from `cfg.colorization`."""
    cfg = cfg or {}
    color_cfg = get_section(cfg, "colorization")
    encoder_name = str(color_cfg.get("encoder_name", "convnext")).strip().lower()
    freeze_encoder = bool(color_cfg.get("freeze_encoder", True))

    if encoder_name == "mock":
        encoder: nn.Module = MockColorizationEncoder()
        decoder = UNetColorizationDecoder(
            encoder_channels=[16, 32, 64, 128],
            decoder_channels=(64, 32, 16, 16, 16),
        )
    elif encoder_name == "convnext":
        encoder, encoder_channels = _build_convnext_encoder(
            cfg=cfg,
            color_cfg=color_cfg,
            device=device,
            _load_wandb_fn=_load_wandb_fn,
        )
        decoder = UNetColorizationDecoder(encoder_channels=encoder_channels)
    else:
        raise ValueError(
            f"Unsupported colorization encoder_name: '{encoder_name}'. "
            "Supported options are: ['convnext', 'mock']"
        )

    return ColorizationModel(
        encoder=encoder,
        decoder=decoder,
        freeze_encoder=freeze_encoder,
    )
