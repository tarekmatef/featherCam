from collections import Counter
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from omegaconf import DictConfig
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config_utils import (
    get_section,
    is_mapping_config,
    resolve_checkpoint_path,
    resolve_device,
)
from src.data.captioning import (
    CaptionVocabulary,
    load_image_for_captioning,
    tokenize_caption,
)
from src.tracking.wandb_tracker import (
    get_artifact_run_id,
    load_model_from_wandb,
    log_summary_to_run,
    resolve_artifact_ref,
)
from src.training.checkpoint import load_checkpoint
from src.visualization.captioning_viz import save_caption_prediction


def _ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    """
    Compute multi-reference corpus BLEU-N (Papineni et al., 2002) in pure Python.
    Uses clipped n-gram precision across all references per image, closest-length
    brevity penalty, and optional add-1 smoothing for higher-order n-grams with 0 matches.
    """
    if len(predictions) != len(references_list):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references_list)} reference lists."
        )
    if not predictions:
        return 0.0

    clipped_totals = [0] * max_n
    pred_totals = [0] * max_n
    cand_len_total = 0
    ref_len_total = 0

    for pred_str, refs in zip(predictions, references_list):
        cand_tokens = tokenize_caption(pred_str)
        ref_tokens_list = [tokenize_caption(r) for r in refs if r]
        if not ref_tokens_list:
            continue

        cand_len = len(cand_tokens)
        cand_len_total += cand_len
        closest_ref_len = min(
            (len(r) for r in ref_tokens_list),
            key=lambda rl: (abs(rl - cand_len), rl),
        )
        ref_len_total += closest_ref_len

        for n in range(1, max_n + 1):
            cand_ngrams = _ngram_counts(cand_tokens, n)
            if not cand_ngrams:
                continue
            max_ref_ngrams: Counter = Counter()
            for r_toks in ref_tokens_list:
                r_ngrams = _ngram_counts(r_toks, n)
                for gram, count in r_ngrams.items():
                    if count > max_ref_ngrams[gram]:
                        max_ref_ngrams[gram] = count

            clipped = sum(min(count, max_ref_ngrams[gram]) for gram, count in cand_ngrams.items())
            clipped_totals[n - 1] += clipped
            pred_totals[n - 1] += sum(cand_ngrams.values())

    if cand_len_total == 0:
        return 0.0

    log_prec_sum = 0.0
    for n in range(max_n):
        c_val = clipped_totals[n]
        p_val = pred_totals[n]
        if c_val == 0:
            if smooth and p_val > 0:
                prec = 1.0 / (p_val + 1.0)
            else:
                return 0.0
        else:
            prec = c_val / max(p_val, 1)
        log_prec_sum += math.log(prec) / max_n

    bp = 1.0 if cand_len_total > ref_len_total else math.exp(1.0 - ref_len_total / cand_len_total)
    return float(bp * math.exp(log_prec_sum))


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Longest Common Subsequence length in O(len(a)*len(b)) time and O(len(b)) space."""
    if not seq_a or not seq_b:
        return 0
    prev = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tok_b in enumerate(seq_b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def compute_rouge_l(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str]],
    beta: float = 1.2,
) -> float:
    """
    Compute multi-reference ROUGE-L F-score (taking max score across references
    per image and averaging over the dataset).
    """
    if len(predictions) != len(references_list):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references_list)} reference lists."
        )
    if not predictions:
        return 0.0

    beta_sq = beta * beta
    total_score = 0.0
    valid = 0

    for pred_str, refs in zip(predictions, references_list):
        cand_tokens = tokenize_caption(pred_str)
        ref_tokens_list = [tokenize_caption(r) for r in refs if r]
        if not ref_tokens_list:
            continue
        valid += 1
        if not cand_tokens:
            continue

        best_f = 0.0
        for ref_tokens in ref_tokens_list:
            if not ref_tokens:
                continue
            lcs = _lcs_length(cand_tokens, ref_tokens)
            if lcs == 0:
                continue
            prec = lcs / len(cand_tokens)
            rec = lcs / len(ref_tokens)
            denom = rec + beta_sq * prec
            f_score = ((1.0 + beta_sq) * prec * rec / denom) if denom > 0.0 else 0.0
            if f_score > best_f:
                best_f = f_score
        total_score += best_f

    return float(total_score / max(valid, 1))


@torch.no_grad()
def evaluate_captioning(
    model: nn.Module,
    loader: DataLoader,
    vocab: CaptionVocabulary,
    criterion: nn.Module,
    device: torch.device,
    max_len: int = 36,
    beam_size: int = 1,
) -> Dict[str, float]:
    """
    Evaluate a captioning model on `(images, padded_tokens, lengths, references)` batches.
    Returns `{"loss", "perplexity", "bleu1", "bleu4", "rouge_l"}`.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_predictions: List[str] = []
    all_references: List[List[str]] = []

    for images, tokens, _lengths, references in loader:
        images = images.to(device)
        tokens = tokens.to(device)

        input_tokens = tokens[:, :-1]
        target_tokens = tokens[:, 1:]
        logits = model(images, input_tokens)

        loss = criterion(logits.reshape(-1, logits.size(-1)), target_tokens.reshape(-1))
        non_pad = int((target_tokens != vocab.pad_idx).sum().item())
        total_loss += float(loss.item()) * max(non_pad, 1)
        total_tokens += max(non_pad, 1)

        gen_ids = model.generate(images, max_len=max_len, beam_size=beam_size).cpu().tolist()
        for seq_ids, refs in zip(gen_ids, references):
            all_predictions.append(vocab.decode(seq_ids, skip_special_tokens=True, stop_at_eos=True))
            all_references.append(list(refs))

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = float(math.exp(min(avg_loss, 20.0)))
    bleu1 = compute_corpus_bleu(all_predictions, all_references, max_n=1, smooth=True)
    bleu4 = compute_corpus_bleu(all_predictions, all_references, max_n=4, smooth=True)
    rouge_l = compute_rouge_l(all_predictions, all_references)

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "bleu1": bleu1,
        "bleu4": bleu4,
        "rouge_l": rouge_l,
    }


def _resolve_captioning_device(
    cfg: Optional[Union[Dict[str, Any], DictConfig]],
    device: Optional[Union[str, torch.device]],
) -> torch.device:
    if device is not None:
        return torch.device(device)
    cap_cfg = get_section(cfg, "captioning")
    if is_mapping_config(cap_cfg) and cap_cfg.get("device") is not None:
        return torch.device(cap_cfg.get("device"))
    return resolve_device(cfg)


def peek_captioning_vocab(
    cfg: Union[Dict[str, Any], DictConfig],
    default_filename: str = "best_checkpoint.pt",
) -> Optional[CaptionVocabulary]:
    """Load saved `CaptionVocabulary` from local checkpoint if `resume_from` is set and exists."""
    cap_cfg = get_section(cfg, "captioning")
    resume_from = (
        cap_cfg.get("resume_from", cfg.get("resume_from", None))
        if is_mapping_config(cfg)
        else None
    )
    if not resume_from:
        return None
    ckpt_dir = cap_cfg.get("checkpoint_dir", "outputs/checkpoints/captioning")
    ckpt_path = resolve_checkpoint_path(
        resume_from,
        ckpt_dir,
        default_filename=default_filename,
    )
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab_dict = ckpt.get("vocab") if isinstance(ckpt, dict) else None
    if isinstance(vocab_dict, dict) and "itos" in vocab_dict:
        return CaptionVocabulary.from_dict(vocab_dict)
    return None


def _load_captioning_weights(
    model: nn.Module,
    cfg: Union[Dict[str, Any], DictConfig],
    artifact_name: Optional[str],
    device: torch.device,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[str, Optional[str]]:
    cap_cfg = get_section(cfg, "captioning")
    resume_from = (
        cap_cfg.get("resume_from", cfg.get("resume_from", None))
        if is_mapping_config(cfg)
        else None
    )
    if resume_from:
        ckpt_dir = cap_cfg.get("checkpoint_dir", "outputs/checkpoints/captioning")
        ckpt_path = resolve_checkpoint_path(
            resume_from,
            ckpt_dir,
            default_filename="best_checkpoint.pt",
        )
        ckpt = load_checkpoint(filepath=ckpt_path, model=model, device=device)
        raw_run_id = ckpt.get("wandb_run_id") if isinstance(ckpt, dict) else None
        run_id = (
            str(raw_run_id).strip()
            if raw_run_id is not None and str(raw_run_id).strip()
            else None
        )
        return str(ckpt_path), run_id

    resolved_name = artifact_name
    if resolved_name is None and is_mapping_config(cfg):
        resolved_name = cfg.get("artifact_name")
    if not resolved_name:
        encoder_name = str(cap_cfg.get("encoder_name", "convnext")).strip().lower()
        decoder_type = str(cap_cfg.get("decoder_type", "lstm")).strip().lower()
        resolved_name = f"captioning-{encoder_name}-{decoder_type}-weights:latest"

    artifact_ref = resolve_artifact_ref(cfg, artifact_name=resolved_name)
    loader = _load_wandb_fn or load_model_from_wandb
    loader(model=model, artifact_ref=artifact_ref, device=device)
    run_id = get_artifact_run_id(artifact_ref) if loader is load_model_from_wandb else None
    return artifact_ref, run_id


def evaluate_captioning_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    vocab: CaptionVocabulary,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[Union[str, torch.device]] = None,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Dict[str, float]:
    """
    Load trained captioner weights (from local checkpoint or W&B artifact)
    and evaluate on `test_loader`.
    """
    cfg = cfg or {}
    cap_cfg = get_section(cfg, "captioning")
    resolved_device = _resolve_captioning_device(cfg, device)
    model.to(resolved_device)
    if criterion is None:
        criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    source_label, source_run_id = _load_captioning_weights(
        model=model,
        cfg=cfg,
        artifact_name=artifact_name,
        device=resolved_device,
        _load_wandb_fn=_load_wandb_fn,
    )
    max_len = int(cap_cfg.get("max_len", 36))
    beam_size = int(cap_cfg.get("beam_size", 1))
    metrics = evaluate_captioning(
        model=model,
        loader=test_loader,
        vocab=vocab,
        criterion=criterion,
        device=resolved_device,
        max_len=max_len,
        beam_size=beam_size,
    )
    print(
        f"Captioning Test ({source_label}) -> "
        f"Loss: {metrics['loss']:.4f} | PPL: {metrics['perplexity']:.2f} | "
        f"BLEU-1: {metrics['bleu1']:.4f} | BLEU-4: {metrics['bleu4']:.4f} | "
        f"ROUGE-L: {metrics['rouge_l']:.4f}"
    )

    tracker_cfg = get_section(cfg, "tracker")
    if bool(tracker_cfg.get("log_test_to_run", True)) and source_run_id:
        if log_summary_to_run(
            cfg=cfg,
            run_id=source_run_id,
            summary_metrics={
                "test/loss": metrics["loss"],
                "test/perplexity": metrics["perplexity"],
                "test/bleu1": metrics["bleu1"],
                "test/bleu4": metrics["bleu4"],
                "test/rouge_l": metrics["rouge_l"],
                "test/source": source_label,
            },
        ):
            print(f"Attached captioning test metrics to W&B training run '{source_run_id}'.")

    return metrics


@torch.no_grad()
def predict_caption_image(
    model: nn.Module,
    image_path: Union[str, Path],
    vocab: CaptionVocabulary,
    output_path: Optional[Union[str, Path]] = None,
    cfg: Optional[Union[Dict[str, Any], DictConfig]] = None,
    artifact_name: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
    load_weights: bool = True,
    _load_wandb_fn: Optional[Callable[..., nn.Module]] = None,
) -> Tuple[str, Optional[Path]]:
    """Generate a caption for a single bird image and optionally save a visual card."""
    cfg = cfg or {}
    cap_cfg = get_section(cfg, "captioning")
    data_cfg = get_section(cfg, "data")
    resolved_device = _resolve_captioning_device(cfg, device)
    model.to(resolved_device)

    if load_weights:
        _, _ = _load_captioning_weights(
            model=model,
            cfg=cfg,
            artifact_name=artifact_name,
            device=resolved_device,
            _load_wandb_fn=_load_wandb_fn,
        )

    image_size = int(data_cfg.get("image_size", 224))
    max_len = int(cap_cfg.get("max_len", 36))
    beam_size = int(cap_cfg.get("beam_size", 1))
    img_tensor, pil_image = load_image_for_captioning(image_path=image_path, image_size=image_size)

    model.eval()
    gen_ids = (
        model.generate(img_tensor.unsqueeze(0).to(resolved_device), max_len=max_len, beam_size=beam_size)[0]
        .cpu()
        .tolist()
    )
    caption = vocab.decode(gen_ids, skip_special_tokens=True, stop_at_eos=True)
    print(f"Predicted Caption ({image_path}): {caption}")

    saved_path: Optional[Path] = None
    if output_path is not None:
        saved_path = save_caption_prediction(
            pil_image=pil_image,
            prediction=caption,
            output_path=output_path,
        )
        print(f"Saved caption prediction card to '{saved_path}'.")

    return caption, saved_path
