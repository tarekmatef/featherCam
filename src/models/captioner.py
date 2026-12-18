from typing import Any, Callable, Dict, Optional, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn

from src.config_utils import get_section
from src.models.captioner_extensions import (
    TransformerCaptionDecoder,
    beam_search_lstm,
    build_custom_caption_encoder,
)
from src.tracking.wandb_tracker import load_model_from_wandb, resolve_artifact_ref
from src.training.checkpoint import load_checkpoint


class MockCaptionEncoder(nn.Module):
    """Lightweight CNN encoder mimicking `timm` `forward_features` + `forward_head(..., pre_logits=True)`."""

    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        self.num_features = int(feature_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, self.num_features, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.num_features),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(self.num_features)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)

    def forward_head(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        pooled = x.mean(dim=(-2, -1))
        return self.norm(pooled)


class BaseCaptionDecoder(nn.Module):
    """Common interface for autoregressive caption decoders (LSTM, Transformer, etc.)."""

    def forward(
        self,
        visual_features: torch.Tensor,
        input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def generate_greedy(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
    ) -> torch.Tensor:
        raise NotImplementedError


class LSTMCaptionDecoder(BaseCaptionDecoder):
    """
    Baseline LSTM caption decoder conditioned by projecting the pooled visual
    feature vector to initialize `(h_0, c_0)` with LayerNorm and Dropout.
    """

    def __init__(
        self,
        feature_dim: int,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.pad_idx = int(pad_idx)

        self.visual_norm = nn.LayerNorm(self.feature_dim)
        self.visual_dropout = nn.Dropout(float(dropout))
        self.init_h = nn.Linear(self.feature_dim, self.num_layers * self.hidden_dim)
        self.init_c = nn.Linear(self.feature_dim, self.num_layers * self.hidden_dim)

        self.embedding = nn.Embedding(
            self.vocab_size, self.embed_dim, padding_idx=self.pad_idx
        )
        self.embed_dropout = nn.Dropout(float(dropout))
        self.lstm = nn.LSTM(
            input_size=self.embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(float(dropout))
        self.fc_out = nn.Linear(self.hidden_dim, self.vocab_size)

    def _init_hidden(
        self,
        visual_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = visual_features.size(0)
        normed = self.visual_dropout(torch.tanh(self.visual_norm(visual_features)))
        h0 = (
            self.init_h(normed)
            .view(batch_size, self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )
        c0 = (
            self.init_c(normed)
            .view(batch_size, self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )
        return h0, c0

    def forward(
        self,
        visual_features: torch.Tensor,
        input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Teacher-forced forward pass.
        - `visual_features`: `(B, feature_dim)`
        - `input_tokens`: `(B, T)` token IDs (e.g. `<bos> w_1 ... w_n`)
        Returns logits of shape `(B, T, vocab_size)`.
        """
        hidden = self._init_hidden(visual_features)
        embedded = self.embed_dropout(self.embedding(input_tokens))
        outputs, _ = self.lstm(embedded, hidden)
        logits = self.fc_out(self.out_dropout(outputs))
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
    ) -> torch.Tensor:
        """
        Autoregressively decode captions by picking the highest-probability token
        at each step until `<eos>` or `max_len` tokens are produced.
        Returns generated token IDs `(B, L)` (excluding the initial `<bos>`).
        """
        batch_size = visual_features.size(0)
        device = visual_features.device
        hidden = self._init_hidden(visual_features)

        current_tokens = torch.full(
            (batch_size, 1), fill_value=int(bos_idx), dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated_steps = []

        for _ in range(max(1, int(max_len))):
            embedded = self.embedding(current_tokens)
            outputs, hidden = self.lstm(embedded, hidden)
            logits = self.fc_out(outputs[:, -1, :])
            next_tokens = logits.argmax(dim=-1)
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, int(eos_idx)),
                next_tokens,
            )
            generated_steps.append(next_tokens)
            finished = finished | (next_tokens == int(eos_idx))
            if bool(finished.all().item()):
                break
            current_tokens = next_tokens.unsqueeze(1)

        return torch.stack(generated_steps, dim=1)


class ImageCaptioner(nn.Module):
    """Frozen (or fine-tunable) visual encoder paired with an autoregressive caption decoder."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: BaseCaptionDecoder,
        freeze_encoder: bool = True,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.freeze_encoder = bool(freeze_encoder)
        self.pad_idx = int(pad_idx)
        self.bos_idx = int(bos_idx)
        self.eos_idx = int(eos_idx)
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

    def train(self, mode: bool = True) -> "ImageCaptioner":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Extract pooled `(B, C)` or spatial `(B, C, H', W')` features for the active decoder."""
        use_spatial = bool(getattr(self.decoder, "uses_spatial_features", False))
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self.encoder.forward_features(images)
                if use_spatial:
                    return feats
                pooled = self.encoder.forward_head(feats, pre_logits=True)
        else:
            feats = self.encoder.forward_features(images)
            if use_spatial:
                return feats
            pooled = self.encoder.forward_head(feats, pre_logits=True)
        return pooled

    def forward(
        self,
        images: torch.Tensor,
        input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        visual_features = self.encode_images(images)
        return self.decoder(visual_features, input_tokens)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int = 36,
        beam_size: int = 1,
    ) -> torch.Tensor:
        """Generate token ID sequences autoregressively via greedy or beam search decoding."""
        was_training = self.training
        self.eval()
        try:
            visual_features = self.encode_images(images)
            if int(beam_size) > 1:
                if hasattr(self.decoder, "generate_beam"):
                    return self.decoder.generate_beam(
                        visual_features=visual_features,
                        bos_idx=self.bos_idx,
                        eos_idx=self.eos_idx,
                        max_len=max_len,
                        beam_size=int(beam_size),
                    )
                return beam_search_lstm(
                    decoder=self.decoder,
                    visual_features=visual_features,
                    bos_idx=self.bos_idx,
                    eos_idx=self.eos_idx,
                    max_len=max_len,
                    beam_size=int(beam_size),
                )
            return self.decoder.generate_greedy(
                visual_features=visual_features,
                bos_idx=self.bos_idx,
                eos_idx=self.eos_idx,
                max_len=max_len,
            )
        finally:
            if was_training:
                self.train()


def _build_convnext_caption_encoder(
    cfg: Union[Dict[str, Any], DictConfig],
    cap_cfg: Union[Dict[str, Any], DictConfig],
    device: Union[str, torch.device],
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[nn.Module, int]:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for encoder_name='convnext'. Install it with `pip install timm`."
        ) from exc

    encoder_source = str(cap_cfg.get("encoder_source", "wandb")).strip().lower()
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
        artifact_name = cap_cfg.get("encoder_artifact", "convnext-weights:latest")
        artifact_ref = resolve_artifact_ref(cfg, artifact_name=artifact_name)
        loader = _load_wandb_fn or load_model_from_wandb
        loader(encoder, artifact_ref=artifact_ref, device=device)
    elif encoder_source == "checkpoint":
        ckpt_path = cap_cfg.get("encoder_checkpoint")
        if not ckpt_path:
            raise ValueError(
                "`captioning.encoder_checkpoint` must be set when `encoder_source='checkpoint'`."
            )
        load_checkpoint(filepath=ckpt_path, model=encoder, device=device)

    return encoder, int(encoder.num_features)


def build_captioning_model(
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    vocab_size: int = 1000,
    pad_idx: int = 0,
    bos_idx: int = 1,
    eos_idx: int = 2,
    device: Union[str, torch.device] = "cpu",
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> ImageCaptioner:
    """Instantiate an `ImageCaptioner` configured from `cfg.captioning`."""
    cfg = cfg or {}
    cap_cfg = get_section(cfg, "captioning")
    encoder_name = str(cap_cfg.get("encoder_name", "convnext")).strip().lower()
    decoder_type = str(cap_cfg.get("decoder_type", "lstm")).strip().lower()
    freeze_encoder = bool(cap_cfg.get("freeze_encoder", True))

    if encoder_name == "mock":
        encoder: nn.Module = MockCaptionEncoder(feature_dim=128)
        feature_dim = 128
    elif encoder_name == "convnext":
        encoder, feature_dim = _build_convnext_caption_encoder(
            cfg=cfg,
            cap_cfg=cap_cfg,
            device=device,
            _load_wandb_fn=_load_wandb_fn,
        )
    elif encoder_name in ("custom_cnn", "feathernext"):
        encoder, feature_dim = build_custom_caption_encoder(
            encoder_name=encoder_name,
            cfg=cfg,
            cap_cfg=cap_cfg,
            device=device,
            _load_wandb_fn=_load_wandb_fn,
        )
    else:
        raise ValueError(
            f"Unsupported captioning encoder_name: '{encoder_name}'. "
            "Supported options are: ['convnext', 'custom_cnn', 'feathernext', 'mock']"
        )

    if decoder_type == "lstm":
        decoder: BaseCaptionDecoder = LSTMCaptionDecoder(
            feature_dim=feature_dim,
            vocab_size=vocab_size,
            embed_dim=int(cap_cfg.get("embed_dim", 256)),
            hidden_dim=int(cap_cfg.get("hidden_dim", 512)),
            num_layers=int(cap_cfg.get("num_layers", 1)),
            dropout=float(cap_cfg.get("dropout", 0.3)),
            pad_idx=pad_idx,
        )
    elif decoder_type == "transformer":
        decoder = TransformerCaptionDecoder(
            feature_dim=feature_dim,
            vocab_size=vocab_size,
            embed_dim=int(cap_cfg.get("embed_dim", 256)),
            num_heads=int(cap_cfg.get("num_heads", 4)),
            num_layers=int(cap_cfg.get("num_layers", 2)),
            ff_dim=int(cap_cfg.get("ff_dim", cap_cfg.get("hidden_dim", 512))),
            dropout=float(cap_cfg.get("dropout", 0.2)),
            pad_idx=pad_idx,
        )
    else:
        raise ValueError(
            f"Unsupported captioning decoder_type: '{decoder_type}'. "
            "Supported options are: ['lstm', 'transformer']"
        )

    return ImageCaptioner(
        encoder=encoder,
        decoder=decoder,
        freeze_encoder=freeze_encoder,
        pad_idx=pad_idx,
        bos_idx=bos_idx,
        eos_idx=eos_idx,
    )
