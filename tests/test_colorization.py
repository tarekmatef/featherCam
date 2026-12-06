from pathlib import Path

from hydra import compose, initialize
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cli import dispatch_run_mode, review_config
from src.data.color_space import (
    denormalize_lab,
    l_to_encoder_input,
    lab_norm_to_rgb,
    lab_to_rgb,
    normalize_lab,
    rgb_to_lab,
)
from src.data.colorization import (
    create_colorization_dataloaders,
    create_colorization_test_dataloader,
)
from src.data.cub200 import CUB_EXTRACTED_FOLDER
from src.evaluation.colorization_metrics import (
    compute_mae,
    compute_psnr,
    evaluate_colorization_on_test,
    predict_colorization_image,
)
from src.models.colorizer import ColorizationModel, build_colorization_model
from src.training.checkpoint import save_checkpoint
from src.training.colorization_trainer import (
    build_colorization_criterion,
    train_colorization,
)
from src.training.optimizer import OptimizerFactory
from src.visualization.colorization_viz import save_colorized_prediction


def _create_synthetic_cub_dir(root: Path) -> Path:
    cub_dir = root / CUB_EXTRACTED_FOLDER
    img_dir = cub_dir / "images" / "001.Black_footed_Albatross"
    img_dir.mkdir(parents=True)

    images_lines, labels_lines, split_lines, bbox_lines = [], [], [], []
    for i in range(1, 13):
        rel_path = f"001.Black_footed_Albatross/img_{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 15, 110, 170)).save(cub_dir / "images" / rel_path)
        images_lines.append(f"{i} {rel_path}\n")
        class_id = 1 if i <= 5 else (2 if i <= 10 else 1)
        labels_lines.append(f"{i} {class_id}\n")
        split_lines.append(f"{i} {1 if i <= 10 else 0}\n")
        bbox_lines.append(f"{i} 8.0 10.0 40.0 42.0\n")

    (cub_dir / "images.txt").write_text("".join(images_lines), encoding="utf-8")
    (cub_dir / "image_class_labels.txt").write_text("".join(labels_lines), encoding="utf-8")
    (cub_dir / "train_test_split.txt").write_text("".join(split_lines), encoding="utf-8")
    (cub_dir / "bounding_boxes.txt").write_text("".join(bbox_lines), encoding="utf-8")
    return cub_dir


def test_rgb_lab_roundtrip_and_normalization():
    torch.manual_seed(0)
    rgb_3d = torch.rand(3, 16, 16)
    lab_3d = rgb_to_lab(rgb_3d)
    reconstructed_3d = lab_to_rgb(lab_3d)
    assert torch.allclose(rgb_3d, reconstructed_3d, atol=1e-4)

    rgb_4d = torch.rand(2, 3, 16, 16)
    lab_4d = rgb_to_lab(rgb_4d)
    l_norm, ab_norm = normalize_lab(lab_4d)
    assert l_norm.shape == (2, 1, 16, 16)
    assert ab_norm.shape == (2, 2, 16, 16)
    assert l_norm.min() >= 0.0 and l_norm.max() <= 1.0
    assert ab_norm.min() >= -1.0 and ab_norm.max() <= 1.0

    reconstructed_4d = lab_norm_to_rgb(l_norm, ab_norm)
    assert torch.allclose(rgb_4d, reconstructed_4d, atol=1e-4)
    assert torch.allclose(denormalize_lab(l_norm, ab_norm), lab_4d, atol=1e-5)

    enc_in = l_to_encoder_input(l_norm)
    assert enc_in.shape == (2, 3, 16, 16)


def test_colorization_dataloaders_disjoint_splits(tmp_path):
    _create_synthetic_cub_dir(tmp_path)
    cfg = {
        "data": {
            "data_dir": str(tmp_path),
            "image_size": 32,
            "num_workers": 0,
            "download": False,
            "val_split": 0.2,
            "seed": 42,
        },
        "colorization": {"batch_size": 2},
    }

    train_loader, val_loader = create_colorization_dataloaders(cfg)
    test_loader = create_colorization_test_dataloader(cfg)

    assert len(train_loader.dataset) == 8
    assert len(val_loader.dataset) == 2
    assert len(test_loader.dataset) == 2

    train_paths = {p for p, _ in train_loader.dataset.samples}
    val_paths = {p for p, _ in val_loader.dataset.samples}
    test_paths = {p for p, _ in test_loader.dataset.samples}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    l_batch, ab_batch = next(iter(train_loader))
    assert l_batch.shape == (2, 1, 32, 32)
    assert ab_batch.shape == (2, 2, 32, 32)
    assert l_batch.min() >= 0.0 and l_batch.max() <= 1.0
    assert ab_batch.min() >= -1.0 and ab_batch.max() <= 1.0


def test_colorization_model_mock_and_convnext_freeze_behavior():
    mock_model = build_colorization_model(
        {"colorization": {"encoder_name": "mock", "freeze_encoder": True}}
    )
    assert isinstance(mock_model, ColorizationModel)
    mock_model.train()
    assert mock_model.encoder.training is False
    assert all(not p.requires_grad for p in mock_model.encoder.parameters())
    assert all(p.requires_grad for p in mock_model.decoder.parameters())

    out_mock = mock_model(torch.rand(2, 1, 64, 64))
    assert out_mock.shape == (2, 2, 64, 64)
    assert out_mock.min() >= -1.0 and out_mock.max() <= 1.0

    # Unfreezing enables encoder gradients & split optimizer LR groups
    mock_model.set_encoder_frozen(False)
    mock_model.train()
    assert mock_model.encoder.training is True
    assert all(p.requires_grad for p in mock_model.encoder.parameters())
    opt = OptimizerFactory.create_optimizer(
        mock_model,
        {"optimizer": "adamw", "lr": 1e-3, "backbone_lr": 1e-5, "weight_decay": 1e-4},
    )
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-5)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-3)

    # Real ConvNeXt architecture wiring (no weight download)
    convnext_model = build_colorization_model(
        {
            "colorization": {
                "encoder_name": "convnext",
                "encoder_source": "none",
                "freeze_encoder": True,
            }
        }
    )
    convnext_model.eval()
    with torch.no_grad():
        out_convnext = convnext_model(torch.rand(1, 1, 224, 224))
    assert out_convnext.shape == (1, 2, 224, 224)
    assert out_convnext.min() >= -1.0 and out_convnext.max() <= 1.0


def test_train_colorization_and_resume_and_viz(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    viz_dir = tmp_path / "viz"
    train_ds = TensorDataset(torch.rand(6, 1, 32, 32), torch.rand(6, 2, 32, 32) * 2 - 1)
    val_ds = TensorDataset(torch.rand(4, 1, 32, 32), torch.rand(4, 2, 32, 32) * 2 - 1)
    train_loader = DataLoader(train_ds, batch_size=3, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    cfg = {
        "colorization": {
            "encoder_name": "mock",
            "freeze_encoder": True,
            "loss": "l1",
            "optimizer": "adamw",
            "lr": 1e-3,
            "epochs": 2,
            "device": "cpu",
            "checkpoint_dir": str(ckpt_dir),
            "viz_dir": str(viz_dir),
            "viz_every": 1,
            "viz_samples": 2,
            "early_stopping": {"enabled": True, "monitor": "val_psnr", "patience": 5},
        }
    }

    model = build_colorization_model(cfg)
    opt = OptimizerFactory.create_optimizer(model, cfg["colorization"])
    history1 = train_colorization(
        model=model, opt=opt, train_loader=train_loader, val_loader=val_loader, cfg=cfg
    )
    assert len(history1["train_loss"]) == 2
    assert len(history1["val_psnr"]) == 2
    assert len(history1["val_mae"]) == 2
    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (ckpt_dir / "best_checkpoint.pt").exists()
    assert (viz_dir / "epoch_001.png").exists()
    assert (viz_dir / "epoch_002.png").exists()

    cfg_resume = {
        "colorization": {
            **cfg["colorization"],
            "epochs": 3,
            "resume_from": True,
        }
    }
    resumed_model = build_colorization_model(cfg_resume)
    resumed_opt = OptimizerFactory.create_optimizer(resumed_model, cfg_resume["colorization"])
    history2 = train_colorization(
        model=resumed_model,
        opt=resumed_opt,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg_resume,
    )
    assert len(history2["train_loss"]) == 3
    assert history2["train_loss"][:2] == history1["train_loss"]
    assert (viz_dir / "epoch_003.png").exists()

    with pytest.raises(ValueError, match="Unsupported colorization loss"):
        build_colorization_criterion("huber")


def test_colorization_metrics_eval_and_predict(tmp_path):
    img = torch.rand(2, 3, 16, 16)
    assert compute_psnr(img, img) >= 99.0
    assert compute_mae(img, img) == pytest.approx(0.0)

    ckpt_dir = tmp_path / "checkpoints"
    cfg = {
        "data": {"image_size": 64},
        "colorization": {
            "encoder_name": "mock",
            "freeze_encoder": True,
            "optimizer": "adamw",
            "lr": 1e-3,
            "device": "cpu",
            "checkpoint_dir": str(ckpt_dir),
            "resume_from": True,
        },
    }

    trained_model = build_colorization_model(cfg)
    opt = OptimizerFactory.create_optimizer(trained_model, cfg["colorization"])
    save_checkpoint(
        filepath=ckpt_dir / "best_checkpoint.pt",
        model=trained_model,
        optimizer=opt,
        epoch=1,
        history={"train_loss": [0.1], "val_loss": [0.1], "val_psnr": [20.0], "val_mae": [0.05]},
    )

    test_ds = TensorDataset(torch.rand(4, 1, 64, 64), torch.rand(4, 2, 64, 64) * 2 - 1)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)

    fresh_model = build_colorization_model(cfg)
    metrics = evaluate_colorization_on_test(model=fresh_model, test_loader=test_loader, cfg=cfg)
    assert metrics["loss"] >= 0.0
    assert metrics["psnr"] > 0.0
    assert 0.0 <= metrics["mae"] <= 1.0

    # Mocked W&B artifact loading path
    captured = {}

    def _fake_load_wandb(model, artifact_ref, filename="model_weights.pt", device="cpu"):
        captured["artifact_ref"] = artifact_ref
        return model

    wandb_cfg = {
        "tracker": {"entity": "feathercam", "project": "feathercam-cnn"},
        "colorization": {"encoder_name": "mock", "device": "cpu"},
    }
    evaluate_colorization_on_test(
        model=build_colorization_model(wandb_cfg),
        test_loader=test_loader,
        cfg=wandb_cfg,
        _load_wandb_fn=_fake_load_wandb,
    )
    assert captured["artifact_ref"] == "feathercam/feathercam-cnn/colorization-mock-weights:latest"

    # Single-image prediction
    input_img = tmp_path / "bird.png"
    output_img = tmp_path / "out" / "bird_colorized.png"
    Image.new("RGB", (96, 96), color=(120, 140, 160)).save(input_img)

    out_path, comp_path = predict_colorization_image(
        model=build_colorization_model(cfg),
        image_path=input_img,
        output_path=output_img,
        cfg=cfg,
    )
    assert out_path.exists()
    assert comp_path.exists()
    with Image.open(comp_path) as comp_img:
        assert comp_img.width > comp_img.height * 2

    # Verify save_colorized_prediction without target_rgb remains supported
    comp_2panel = tmp_path / "out" / "bird_2panel.png"
    _, comp_2_path = save_colorized_prediction(
        l_norm=torch.rand(1, 32, 32),
        pred_ab=torch.rand(2, 32, 32) * 2 - 1,
        output_path=tmp_path / "out" / "bird_only.png",
        comparison_path=comp_2panel,
    )
    assert comp_2_path.exists()


def test_cli_colorization_review_and_errors(capsys):
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="main", overrides=["task=colorization"])

    review_config(cfg)
    output = capsys.readouterr().out
    assert "Task           : colorization" in output
    assert "Encoder        : convnext" in output
    assert "Colorization Hyperparameters:" in output

    with initialize(version_base=None, config_path="../config"):
        bad_task_cfg = compose(config_name="main", overrides=["task=unknown_task"])
    with pytest.raises(ValueError, match="Unsupported task"):
        dispatch_run_mode(bad_task_cfg)

    with initialize(version_base=None, config_path="../config"):
        bad_mode_cfg = compose(
            config_name="main", overrides=["task=colorization", "run_mode=tune"]
        )
    with pytest.raises(ValueError, match="Unsupported run_mode"):
        dispatch_run_mode(bad_mode_cfg)

    with initialize(version_base=None, config_path="../config"):
        missing_img_cfg = compose(
            config_name="main", overrides=["task=colorization", "run_mode=predict"]
        )
    with pytest.raises(ValueError, match="image_path"):
        dispatch_run_mode(missing_img_cfg)
