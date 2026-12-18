from pathlib import Path
from typing import List, Tuple

from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.captioning import (
    CUB200CaptionDataset,
    CaptionVocabulary,
    get_captioning_transforms,
    make_caption_collate_fn,
)
from src.evaluation.captioning_metrics import evaluate_captioning
from src.models.captioner import (
    LSTMCaptionDecoder,
    build_captioning_model,
)
from src.models.captioner_extensions import (
    CustomCNNCaptionAdapter,
    TransformerCaptionDecoder,
)
from src.tracking.wandb_tracker import build_run_group
from src.training.captioning_trainer import train_captioning
from src.training.optimizer import OptimizerFactory


def _create_dummy_images(tmp_path: Path, count: int = 4) -> Tuple[List[Tuple[Path, int]], dict]:
    samples: List[Tuple[Path, int]] = []
    captions_map = {}
    colors = [(220, 40, 40), (40, 180, 60), (40, 80, 220), (220, 200, 40)]
    descriptions = [
        ["a red bird with black wings", "small red bird with short beak"],
        ["a green bird perched on branch", "bright green bird with yellow belly"],
        ["a blue bird with white breast", "large blue bird with long tail"],
        ["a yellow bird with dark crown", "small yellow bird with pointed bill"],
    ]
    for i in range(count):
        img_path = tmp_path / f"bird_{i}.jpg"
        Image.new("RGB", (64, 64), color=colors[i % len(colors)]).save(img_path)
        samples.append((img_path, i))
        captions_map[img_path.name] = descriptions[i % len(descriptions)]
    return samples, captions_map


@pytest.mark.parametrize("encoder_name", ["mock", "custom_cnn", "feathernext"])
@pytest.mark.parametrize("decoder_type", ["lstm", "transformer"])
def test_captioner_encoders_decoders_and_beam_search(encoder_name: str, decoder_type: str):
    torch.manual_seed(0)
    cfg = {
        "task": "captioning",
        "captioning": {
            "encoder_name": encoder_name,
            "encoder_source": "none",
            "decoder_type": decoder_type,
            "freeze_encoder": True,
            "embed_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ff_dim": 64,
            "dropout": 0.1,
            "beam_size": 3,
        },
    }
    model = build_captioning_model(cfg, vocab_size=40, pad_idx=0, bos_idx=1, eos_idx=2)
    if encoder_name in ("custom_cnn", "feathernext"):
        assert isinstance(model.encoder, CustomCNNCaptionAdapter)
    if decoder_type == "transformer":
        assert isinstance(model.decoder, TransformerCaptionDecoder)
        assert model.decoder.uses_spatial_features is True
    else:
        assert isinstance(model.decoder, LSTMCaptionDecoder)

    assert all(not p.requires_grad for p in model.encoder.parameters())
    model.train()
    assert not model.encoder.training

    images = torch.randn(2, 3, 64, 64)
    tokens = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, 0]], dtype=torch.long)
    logits = model(images, tokens[:, :-1])
    assert logits.shape == (2, 4, 40)

    loss = torch.nn.CrossEntropyLoss(ignore_index=0)(
        logits.reshape(-1, 40), tokens[:, 1:].reshape(-1)
    )
    loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None for p in model.decoder.parameters())

    greedy_ids = model.generate(images, max_len=10, beam_size=1)
    beam_ids = model.generate(images, max_len=10, beam_size=3)
    assert greedy_ids.shape[0] == 2 and 1 <= greedy_ids.shape[1] <= 10
    assert beam_ids.shape[0] == 2 and 1 <= beam_ids.shape[1] <= 10


def test_transformer_captioning_mini_train_and_beam_eval(tmp_path: Path):
    samples, captions_map = _create_dummy_images(tmp_path, count=4)
    all_caps = [c for caps in captions_map.values() for c in caps]
    vocab = CaptionVocabulary.build(all_caps, min_freq=1)
    _, eval_tf = get_captioning_transforms(image_size=64)

    ds = CUB200CaptionDataset(
        samples=samples,
        captions_by_filename=captions_map,
        vocab=vocab,
        transform=eval_tf,
        max_len=14,
        sampling="random",
        is_eval=True,
    )
    loader = DataLoader(ds, batch_size=2, collate_fn=make_caption_collate_fn(vocab.pad_idx))

    cfg = {
        "task": "captioning",
        "data": {"image_size": 64},
        "captioning": {
            "encoder_name": "custom_cnn",
            "encoder_source": "none",
            "decoder_type": "transformer",
            "freeze_encoder": True,
            "embed_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "num_heads": 4,
            "ff_dim": 64,
            "dropout": 0.0,
            "optimizer": "AdamW",
            "lr": 1e-2,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "epochs": 2,
            "max_len": 14,
            "val_beam_size": 1,
            "beam_size": 3,
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "viz_dir": str(tmp_path / "viz"),
            "viz_every": 1,
            "viz_samples": 2,
            "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": 5},
        },
    }
    model = build_captioning_model(
        cfg,
        vocab_size=len(vocab),
        pad_idx=vocab.pad_idx,
        bos_idx=vocab.bos_idx,
        eos_idx=vocab.eos_idx,
    )
    opt = OptimizerFactory.create_optimizer(model=model, cfg=cfg["captioning"])
    history = train_captioning(
        model=model,
        opt=opt,
        train_loader=loader,
        vocab=vocab,
        val_loader=loader,
        cfg=cfg,
        device="cpu",
    )
    assert len(history["train_loss"]) == 2
    assert (tmp_path / "ckpts" / "best_checkpoint.pt").exists()

    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    beam_metrics = evaluate_captioning(
        model=model,
        loader=loader,
        vocab=vocab,
        criterion=criterion,
        device=torch.device("cpu"),
        max_len=14,
        beam_size=3,
    )
    assert 0.0 <= beam_metrics["bleu4"] <= 1.0
    assert 0.0 <= beam_metrics["rouge_l"] <= 1.0
    assert build_run_group(cfg) == "cap-custom_cnn-transformer"
