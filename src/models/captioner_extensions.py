"""
Standalone Task 2.2 captioning extensions built on top of `src/models/captioner.py`:
  - `CustomCNNCaptionAdapter`: adapts `FeatherCam` / `FeatherNext` without editing `customcnn.py`
  - `TransformerCaptionDecoder`: autoregressive Transformer decoder with spatial cross-attention
  - `beam_search_lstm`: length-normalized Beam Search for `LSTMCaptionDecoder`
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
import torch.nn.functional as F

from src.models.customcnn import FeatherCam, FeatherNext
from src.tracking.wandb_tracker import load_model_from_wandb, resolve_artifact_ref
from src.training.checkpoint import load_checkpoint


def _pad_generated_sequences(
    sequences: List[List[int]],
    eos_idx: int,
    device: torch.device,
) -> torch.Tensor:
    max_t = max((len(seq) for seq in sequences), default=1)
    out = torch.full(
        (len(sequences), max_t), fill_value=int(eos_idx), dtype=torch.long, device=device
    )
    for idx, seq in enumerate(sequences):
        if seq:
            out[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return out


class CustomCNNCaptionAdapter(nn.Module):
    """
    Wraps `FeatherCam` or `FeatherNext` to provide the `timm`-compatible
    `forward_features` + `forward_head(..., pre_logits=True)` interface required
    by `ImageCaptioner`, without modifying `src/models/customcnn.py`.
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        if isinstance(backbone, FeatherCam):
            self.num_features = int(backbone.fc.in_features)
        elif isinstance(backbone, FeatherNext):
            self.num_features = int(backbone.fc.in_features)
        else:
            raise TypeError(
                f"CustomCNNCaptionAdapter expects FeatherCam or FeatherNext, got {type(backbone).__name__}."
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.backbone, FeatherCam):
            x = self.backbone.stage1(x)
            x = self.backbone.stage2(x)
            x = self.backbone.stage3(x)
            return self.backbone.stage4(x)
        x = self.backbone.stem(x)
        for stage in self.backbone.stages:
            x = stage(x)
        return x

    def forward_head(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        if isinstance(self.backbone, FeatherCam):
            pooled = torch.flatten(self.backbone.gap(x), 1)
            return pooled if pre_logits else self.backbone.fc(self.backbone.dropout(pooled))
        pooled = self.backbone.pool(x).flatten(1)
        if pre_logits:
            return pooled
        return self.backbone.fc(self.backbone.head_dropout(pooled))


def build_custom_caption_encoder(
    encoder_name: str,
    cfg: Union[Dict[str, Any], DictConfig],
    cap_cfg: Union[Dict[str, Any], DictConfig],
    device: Union[str, torch.device],
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[nn.Module, int]:
    """Instantiate a `FeatherCam` or `FeatherNext` encoder wrapped in `CustomCNNCaptionAdapter`."""
    if encoder_name == "custom_cnn":
        backbone: nn.Module = FeatherCam(num_classes=200)
        default_artifact = "custom_cnn-weights:latest"
    elif encoder_name == "feathernext":
        backbone = FeatherNext(num_classes=200)
        default_artifact = "feathernext-weights:latest"
    else:
        raise ValueError(f"Unsupported custom caption encoder: '{encoder_name}'.")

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
        loader(backbone, artifact_ref=artifact_ref, device=device)
    elif encoder_source == "checkpoint":
        ckpt_path = cap_cfg.get("encoder_checkpoint")
        if not ckpt_path:
            raise ValueError(
                "`captioning.encoder_checkpoint` must be set when `encoder_source='checkpoint'`."
            )
        load_checkpoint(filepath=ckpt_path, model=backbone, device=device)

    adapter = CustomCNNCaptionAdapter(backbone)
    return adapter, int(adapter.num_features)


@torch.no_grad()
def beam_search_lstm(
    decoder: nn.Module,
    visual_features: torch.Tensor,
    bos_idx: int,
    eos_idx: int,
    max_len: int = 36,
    beam_size: int = 3,
    length_penalty: float = 0.7,
) -> torch.Tensor:
    """Length-normalized autoregressive beam search for `LSTMCaptionDecoder`."""
    beam_k = max(1, int(beam_size))
    if beam_k == 1:
        return decoder.generate_greedy(visual_features, bos_idx, eos_idx, max_len=max_len)

    device = visual_features.device
    steps = max(1, int(max_len))
    results: List[List[int]] = []

    for i in range(visual_features.size(0)):
        feat = visual_features[i : i + 1]
        init_h = decoder._init_hidden(feat)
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
                outputs, next_hidden = decoder.lstm(decoder.embedding(step_in), hidden)
                log_probs = F.log_softmax(decoder.fc_out(outputs[:, -1, :]), dim=-1).squeeze(0)
                top_lp, top_ids = log_probs.topk(min(beam_k, decoder.vocab_size))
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


class TransformerCaptionDecoder(nn.Module):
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
