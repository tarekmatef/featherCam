import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
import torch.nn.functional as F

from src.config_utils import get_section
from src.models.customcnn import FeatherCam, FeatherNext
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

    uses_spatial_features: bool = False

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

    @torch.no_grad()
    def generate_beam(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
        beam_size: int = 3,
        length_penalty: float = 0.7,
    ) -> torch.Tensor:
        raise NotImplementedError


def _pad_generated_sequences(
    sequences: List[List[int]],
    eos_idx: int,
    device: torch.device,
) -> torch.Tensor:
    max_t = max((len(seq) for seq in sequences), default=1)
    out = torch.full((len(sequences), max_t), fill_value=int(eos_idx), dtype=torch.long, device=device)
    for idx, seq in enumerate(sequences):
        if seq:
            out[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return out


class LSTMCaptionDecoder(BaseCaptionDecoder):
    """
    Baseline LSTM caption decoder conditioned by projecting the pooled visual
    feature vector to initialize `(h_0, c_0)` with LayerNorm and Dropout.
    """

    uses_spatial_features: bool = False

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

    @torch.no_grad()
    def generate_beam(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
        beam_size: int = 3,
        length_penalty: float = 0.7,
    ) -> torch.Tensor:
        """Autoregressive beam search returning `(B, L)` token IDs excluding `<bos>`."""
        beam_k = max(1, int(beam_size))
        if beam_k == 1:
            return self.generate_greedy(visual_features, bos_idx, eos_idx, max_len=max_len)

        device = visual_features.device
        steps = max(1, int(max_len))
        results: List[List[int]] = []

        for i in range(visual_features.size(0)):
            feat = visual_features[i : i + 1]
            init_h = self._init_hidden(feat)
            # Each beam: (cumulative_log_prob, generated_tokens_without_bos, last_token_id, hidden)
            beams: List[Tuple[float, List[int], int, Tuple[torch.Tensor, torch.Tensor]]] = [
                (0.0, [], int(bos_idx), init_h)
            ]
            completed: List[Tuple[float, List[int]]] = []

            for _ in range(steps):
                candidates: List[
                    Tuple[float, List[int], int, Tuple[torch.Tensor, torch.Tensor]]
                ] = []
                for score, seq, last_tok, hidden in beams:
                    if seq and seq[-1] == int(eos_idx):
                        completed.append((score, seq))
                        continue
                    step_in = torch.tensor([[last_tok]], dtype=torch.long, device=device)
                    outputs, next_hidden = self.lstm(self.embedding(step_in), hidden)
                    log_probs = F.log_softmax(self.fc_out(outputs[:, -1, :]), dim=-1).squeeze(0)
                    top_lp, top_ids = log_probs.topk(min(beam_k, self.vocab_size))
                    for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                        candidates.append((score + lp, seq + [int(tid)], int(tid), next_hidden))

                if not candidates:
                    break
                candidates.sort(
                    key=lambda item: item[0] / (max(len(item[1]), 1) ** length_penalty),
                    reverse=True,
                )
                beams = candidates[:beam_k]
                if len(completed) >= beam_k:
                    break

            for score, seq, _, _ in beams:
                completed.append((score, seq))
            completed.sort(
                key=lambda item: item[0] / (max(len(item[1]), 1) ** length_penalty),
                reverse=True,
            )
            results.append(completed[0][1] if completed else [int(eos_idx)])

        return _pad_generated_sequences(results, eos_idx=eos_idx, device=device)


class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerCaptionDecoder(BaseCaptionDecoder):
    """
    Autoregressive Transformer decoder with causal self-attention and spatial
    cross-attention over encoder feature maps `(B, C, H', W')`.
    """

    uses_spatial_features: bool = True

    def __init__(
        self,
        feature_dim: int,
        vocab_size: int,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 512,
        dropout: float = 0.2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_layers = max(1, int(num_layers))
        self.ff_dim = int(ff_dim)
        self.pad_idx = int(pad_idx)

        self.visual_norm = nn.LayerNorm(self.feature_dim)
        self.visual_proj = nn.Linear(self.feature_dim, self.embed_dim)
        self.visual_dropout = nn.Dropout(float(dropout))

        self.embedding = nn.Embedding(
            self.vocab_size, self.embed_dim, padding_idx=self.pad_idx
        )
        self.pos_encoding = _SinusoidalPositionalEncoding(self.embed_dim)
        self.embed_dropout = nn.Dropout(float(dropout))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=self.num_layers)
        self.out_norm = nn.LayerNorm(self.embed_dim)
        self.fc_out = nn.Linear(self.embed_dim, self.vocab_size)

    def _prepare_memory(self, visual_features: torch.Tensor) -> torch.Tensor:
        """Convert `(B, C, H', W')`, `(B, S, C)`, or `(B, C)` features to `(B, S, embed_dim)`."""
        if visual_features.ndim == 4:
            tokens = visual_features.flatten(2).transpose(1, 2)
        elif visual_features.ndim == 3:
            tokens = visual_features
        elif visual_features.ndim == 2:
            tokens = visual_features.unsqueeze(1)
        else:
            raise ValueError(
                f"Expected 2D, 3D, or 4D visual features, got shape {tuple(visual_features.shape)}."
            )
        return self.visual_dropout(self.visual_proj(self.visual_norm(tokens)))

    def _decode_with_memory(
        self,
        memory: torch.Tensor,
        input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = input_tokens.size(1)
        device = input_tokens.device
        tgt = self.embedding(input_tokens) * math.sqrt(self.embed_dim)
        tgt = self.embed_dropout(self.pos_encoding(tgt))

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        pad_mask = input_tokens.eq(self.pad_idx)

        decoded = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.fc_out(self.out_norm(decoded))

    def forward(
        self,
        visual_features: torch.Tensor,
        input_tokens: torch.Tensor,
    ) -> torch.Tensor:
        memory = self._prepare_memory(visual_features)
        return self._decode_with_memory(memory, input_tokens)

    @torch.no_grad()
    def generate_greedy(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
    ) -> torch.Tensor:
        batch_size = visual_features.size(0)
        device = visual_features.device
        memory = self._prepare_memory(visual_features)

        prefix = torch.full(
            (batch_size, 1), fill_value=int(bos_idx), dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated_steps = []

        for _ in range(max(1, int(max_len))):
            logits = self._decode_with_memory(memory, prefix)
            next_tokens = logits[:, -1, :].argmax(dim=-1)
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, int(eos_idx)),
                next_tokens,
            )
            generated_steps.append(next_tokens)
            finished = finished | (next_tokens == int(eos_idx))
            if bool(finished.all().item()):
                break
            prefix = torch.cat([prefix, next_tokens.unsqueeze(1)], dim=1)

        return torch.stack(generated_steps, dim=1)

    @torch.no_grad()
    def generate_beam(
        self,
        visual_features: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = 36,
        beam_size: int = 3,
        length_penalty: float = 0.7,
    ) -> torch.Tensor:
        beam_k = max(1, int(beam_size))
        if beam_k == 1:
            return self.generate_greedy(visual_features, bos_idx, eos_idx, max_len=max_len)

        device = visual_features.device
        steps = max(1, int(max_len))
        memory_all = self._prepare_memory(visual_features)
        results: List[List[int]] = []

        for i in range(memory_all.size(0)):
            memory = memory_all[i : i + 1]
            # Each beam: (cumulative_log_prob, full_prefix_including_bos)
            beams: List[Tuple[float, List[int]]] = [(0.0, [int(bos_idx)])]
            completed: List[Tuple[float, List[int]]] = []

            for _ in range(steps):
                candidates: List[Tuple[float, List[int]]] = []
                for score, prefix in beams:
                    if len(prefix) > 1 and prefix[-1] == int(eos_idx):
                        completed.append((score, prefix[1:]))
                        continue
                    prefix_t = torch.tensor([prefix], dtype=torch.long, device=device)
                    logits = self._decode_with_memory(memory, prefix_t)
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
                    top_lp, top_ids = log_probs.topk(min(beam_k, self.vocab_size))
                    for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                        candidates.append((score + lp, prefix + [int(tid)]))

                if not candidates:
                    break
                candidates.sort(
                    key=lambda item: item[0] / (max(len(item[1]) - 1, 1) ** length_penalty),
                    reverse=True,
                )
                beams = candidates[:beam_k]
                if len(completed) >= beam_k:
                    break

            for score, prefix in beams:
                completed.append((score, prefix[1:]))
            completed.sort(
                key=lambda item: item[0] / (max(len(item[1]), 1) ** length_penalty),
                reverse=True,
            )
            results.append(completed[0][1] if completed else [int(eos_idx)])

        return _pad_generated_sequences(results, eos_idx=eos_idx, device=device)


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
        """
        Extract visual features for the active decoder:
          - Spatial feature maps `(B, C, H', W')` when `decoder.uses_spatial_features` is True
          - Pooled latent vectors `(B, C)` otherwise
        """
        use_spatial = bool(getattr(self.decoder, "uses_spatial_features", False))
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self.encoder.forward_features(images)
                if use_spatial:
                    return feats
                return self.encoder.forward_head(feats, pre_logits=True)
        feats = self.encoder.forward_features(images)
        if use_spatial:
            return feats
        return self.encoder.forward_head(feats, pre_logits=True)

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
        """Generate token ID sequences autoregressively via Greedy or Beam Search decoding."""
        was_training = self.training
        self.eval()
        try:
            visual_features = self.encode_images(images)
            if int(beam_size) > 1:
                return self.decoder.generate_beam(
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


def _load_encoder_weights(
    encoder: nn.Module,
    cfg: Union[Dict[str, Any], DictConfig],
    cap_cfg: Union[Dict[str, Any], DictConfig],
    default_artifact: str,
    device: Union[str, torch.device],
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> None:
    encoder_source = str(cap_cfg.get("encoder_source", "wandb")).strip().lower()
    valid_sources = ("wandb", "checkpoint", "pretrained", "none")
    if encoder_source not in valid_sources:
        raise ValueError(
            f"Unsupported encoder_source: '{encoder_source}'. Expected one of {valid_sources}."
        )

    if encoder_source == "wandb":
        artifact_name = cap_cfg.get("encoder_artifact") or default_artifact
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
    encoder = timm.create_model(
        "convnext_base.fb_in22k_ft_in1k_384",
        pretrained=(encoder_source == "pretrained"),
        num_classes=200,
    )
    _load_encoder_weights(
        encoder=encoder,
        cfg=cfg,
        cap_cfg=cap_cfg,
        default_artifact="convnext-weights:latest",
        device=device,
        _load_wandb_fn=_load_wandb_fn,
    )
    return encoder, int(encoder.num_features)


def _build_custom_caption_encoder(
    encoder_name: str,
    cfg: Union[Dict[str, Any], DictConfig],
    cap_cfg: Union[Dict[str, Any], DictConfig],
    device: Union[str, torch.device],
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[nn.Module, int]:
    if encoder_name == "custom_cnn":
        encoder: nn.Module = FeatherCam(num_classes=200)
        default_artifact = "custom_cnn-weights:latest"
    else:
        encoder = FeatherNext(num_classes=200)
        default_artifact = "feathernext-weights:latest"

    _load_encoder_weights(
        encoder=encoder,
        cfg=cfg,
        cap_cfg=cap_cfg,
        default_artifact=default_artifact,
        device=device,
        _load_wandb_fn=_load_wandb_fn,
    )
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
        encoder, feature_dim = _build_custom_caption_encoder(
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
