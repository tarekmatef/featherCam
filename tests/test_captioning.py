from pathlib import Path
from typing import List, Tuple

from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from src.cli import dispatch_run_mode, format_options_help, review_config
from src.data.captioning import (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    CUB200CaptionDataset,
    CaptionVocabulary,
    clean_caption,
    get_captioning_transforms,
    make_caption_collate_fn,
    parse_description_field,
)
from src.evaluation.captioning_metrics import (
    compute_corpus_bleu,
    compute_rouge_l,
    evaluate_captioning,
    peek_captioning_vocab,
    predict_caption_image,
)
from src.models.captioner import (
    ImageCaptioner,
    LSTMCaptionDecoder,
    TransformerCaptionDecoder,
    build_captioning_model,
)
from src.tracking.wandb_tracker import (
    build_run_group,
    build_run_name,
    build_run_tags,
)
from src.training.captioning_trainer import train_captioning
from src.training.optimizer import OptimizerFactory
from src.visualization.captioning_viz import save_captioning_grid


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


def test_clean_and_parse_description_deduplicates():
    raw = (
        "This bird is red-bellied, with a black crown.\n"
        "\n"
        "this bird is red bellied with a black crown!\n"
        "A small bird with white wings.\n"
    )
    parsed = parse_description_field(raw, deduplicate=True)
    assert parsed == [
        "this bird is red bellied with a black crown",
        "a small bird with white wings",
    ]
    assert clean_caption("  Red-Bellied / Bird!  ") == "red bellied bird"


def test_vocabulary_build_encode_decode_roundtrip():
    captions = [
        "a red bird with black wings",
        "a red bird with white wings",
        "rareword bird",
    ]
    vocab = CaptionVocabulary.build(captions, min_freq=2)
    assert vocab.itos[:4] == [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
    assert "red" in vocab.stoi
    assert "rareword" not in vocab.stoi

    encoded = vocab.encode("a red rareword bird", max_len=6, add_special_tokens=True)
    assert encoded[0] == vocab.bos_idx
    assert encoded[-1] == vocab.eos_idx
    assert vocab.unk_idx in encoded

    decoded = vocab.decode(encoded, skip_special_tokens=True, stop_at_eos=True)
    assert decoded == "a red bird"

    restored = CaptionVocabulary.from_dict(vocab.to_dict())
    assert restored.itos == vocab.itos


def test_dataset_sampling_and_collate_padding(tmp_path: Path):
    samples, captions_map = _create_dummy_images(tmp_path, count=4)
    all_caps = [c for caps in captions_map.values() for c in caps]
    vocab = CaptionVocabulary.build(all_caps, min_freq=1)
    _, eval_tf = get_captioning_transforms(image_size=64)

    ds_random = CUB200CaptionDataset(
        samples=samples,
        captions_by_filename=captions_map,
        vocab=vocab,
        transform=eval_tf,
        max_len=16,
        sampling="random",
        is_eval=False,
    )
    ds_all = CUB200CaptionDataset(
        samples=samples,
        captions_by_filename=captions_map,
        vocab=vocab,
        transform=eval_tf,
        max_len=16,
        sampling="all",
        is_eval=False,
    )
    assert len(ds_random) == 4
    assert len(ds_all) == 8

    loader = DataLoader(
        ds_random,
        batch_size=4,
        collate_fn=make_caption_collate_fn(vocab.pad_idx),
    )
    images, padded, lengths, refs = next(iter(loader))
    assert images.shape == (4, 3, 64, 64)
    assert padded.shape[0] == 4
    assert int(lengths.max().item()) == padded.shape[1]
    assert len(refs) == 4 and len(refs[0]) == 2


def test_mock_captioner_freeze_forward_and_greedy_generate():
    cfg = {
        "captioning": {
            "encoder_name": "mock",
            "decoder_type": "lstm",
            "freeze_encoder": True,
            "embed_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "dropout": 0.1,
        }
    }
    model = build_captioning_model(cfg, vocab_size=50, pad_idx=0, bos_idx=1, eos_idx=2)
    assert isinstance(model, ImageCaptioner)
    assert isinstance(model.decoder, LSTMCaptionDecoder)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert any(p.requires_grad for p in model.decoder.parameters())

    model.train()
    assert not model.encoder.training
    assert model.decoder.training

    images = torch.randn(2, 3, 64, 64)
    input_tokens = torch.tensor([[1, 5, 6, 7], [1, 8, 9, 0]], dtype=torch.long)
    logits = model(images, input_tokens)
    assert logits.shape == (2, 4, 50)

    gen = model.generate(images, max_len=10)
    assert gen.ndim == 2
    assert gen.size(0) == 2
    assert 1 <= gen.size(1) <= 10


def test_bleu_and_rouge_l_metrics():
    preds = ["a red bird with black wings", "a blue bird with long tail"]
    refs = [
        ["a red bird with black wings", "small red bird"],
        ["a blue bird with long tail", "large blue bird"],
    ]
    assert compute_corpus_bleu(preds, refs, max_n=1) == pytest.approx(1.0)
    assert compute_corpus_bleu(preds, refs, max_n=4) == pytest.approx(1.0)
    assert compute_rouge_l(preds, refs) == pytest.approx(1.0)

    empty_bleu = compute_corpus_bleu(["", ""], refs, max_n=4)
    assert empty_bleu == 0.0
    assert compute_rouge_l(["", ""], refs) == 0.0


def test_captioning_mini_train_checkpoint_viz_and_predict(tmp_path: Path):
    samples, captions_map = _create_dummy_images(tmp_path, count=4)
    all_caps = [c for caps in captions_map.values() for c in caps]
    vocab = CaptionVocabulary.build(all_caps, min_freq=1)
    _, eval_tf = get_captioning_transforms(image_size=64)

    ds = CUB200CaptionDataset(
        samples=samples,
        captions_by_filename=captions_map,
        vocab=vocab,
        transform=eval_tf,
        max_len=16,
        sampling="random",
        is_eval=True,
    )
    loader = DataLoader(ds, batch_size=2, collate_fn=make_caption_collate_fn(vocab.pad_idx))

    ckpt_dir = tmp_path / "ckpts"
    viz_dir = tmp_path / "viz"
    cfg = {
        "task": "captioning",
        "data": {"image_size": 64},
        "captioning": {
            "encoder_name": "mock",
            "decoder_type": "lstm",
            "freeze_encoder": True,
            "embed_dim": 32,
            "hidden_dim": 64,
            "num_layers": 1,
            "dropout": 0.0,
            "optimizer": "AdamW",
            "lr": 1e-2,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "epochs": 2,
            "max_len": 16,
            "checkpoint_dir": str(ckpt_dir),
            "viz_dir": str(viz_dir),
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
    assert len(history["val_bleu4"]) == 2
    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (ckpt_dir / "best_checkpoint.pt").exists()
    assert (viz_dir / "epoch_001.png").exists()

    # Verify vocab persisted inside checkpoint
    ckpt = torch.load(ckpt_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["vocab"]["itos"] == vocab.itos

    # Verify single-image prediction
    out_card = tmp_path / "pred_card.png"
    caption, saved_path = predict_caption_image(
        model=model,
        image_path=samples[0][0],
        vocab=vocab,
        output_path=out_card,
        cfg=cfg,
        device="cpu",
        load_weights=False,
    )
    assert isinstance(caption, str)
    assert saved_path == out_card and out_card.exists()

    # Verify W&B naming hygiene and CLI help/review
    assert build_run_group(cfg) == "cap-mock-lstm"
    assert build_run_name(cfg, timestamp="20261214-1200").startswith("cap-mock-lstm-frozen")
    assert "captioning" in build_run_tags(cfg)
    assert "captioning.decoder_type" in format_options_help()
    review_config(cfg)


def test_save_captioning_grid_creates_file(tmp_path: Path):
    imgs = torch.zeros(2, 3, 64, 64)
    out = save_captioning_grid(
        images=imgs,
        predictions=["a red bird", "a blue bird"],
        references=[["red bird ref 1", "red bird ref 2"], ["blue bird ref 1"]],
        output_path=tmp_path / "grid.png",
        max_samples=2,
    )
    assert out.exists()


def test_cli_captioning_predict_requires_image_path():
    with pytest.raises(ValueError, match="image_path"):
        dispatch_run_mode({"task": "captioning", "run_mode": "predict"})


def test_peek_captioning_vocab_handles_missing_and_latest(tmp_path: Path):
    missing_cfg = {
        "captioning": {
            "checkpoint_dir": str(tmp_path),
            "resume_from": True,
        }
    }
    assert peek_captioning_vocab(missing_cfg, default_filename="latest_checkpoint.pt") is None

    vocab = CaptionVocabulary.build(["a red bird", "a red bird"], min_freq=1)
    torch.save({"vocab": vocab.to_dict()}, tmp_path / "latest_checkpoint.pt")
    loaded = peek_captioning_vocab(missing_cfg, default_filename="latest_checkpoint.pt")
    assert loaded is not None
    assert loaded.itos == vocab.itos


@pytest.mark.parametrize("encoder_name", ["mock", "custom_cnn"])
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


