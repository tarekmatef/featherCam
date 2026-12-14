from pathlib import Path

from hydra import compose, initialize
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.cli import dispatch_run_mode, format_options_help, review_config
from src.config_utils import (
    get_section,
    resolve_checkpoint_path,
    resolve_device,
)
from src.evaluation.evaluator import evaluate_on_test
from src.models.customcnn import FeatherNext, MockFeatherCam
from src.models.factory import ModelFactory
from src.tracking.wandb_tracker import resolve_artifact_ref
from src.training.checkpoint import save_checkpoint
from src.training.optimizer import OptimizerFactory
from src.training.trainer import evaluate_on_test as trainer_evaluate_on_test


def test_config_utils_helpers():
    assert get_section(None, "training") == {}
    assert get_section({"training": None}, "training", {"a": 1}) == {"a": 1}
    assert get_section({"training": {"lr": 1e-3}}, "training") == {"lr": 1e-3}

    assert resolve_device(device="cpu") == torch.device("cpu")
    assert resolve_device({"training": {"device": "cpu"}}) == torch.device("cpu")
    assert resolve_device({"device": "cpu"}) == torch.device("cpu")

    assert resolve_checkpoint_path(True, "outputs/checkpoints") == Path(
        "outputs/checkpoints/latest_checkpoint.pt"
    )
    assert resolve_checkpoint_path(
        True, "outputs/checkpoints", default_filename="best_checkpoint.pt"
    ) == Path("outputs/checkpoints/best_checkpoint.pt")
    assert resolve_checkpoint_path("custom/ckpt.pt", None) == Path("custom/ckpt.pt")

    with pytest.raises(ValueError, match="checkpoint_dir"):
        resolve_checkpoint_path(True, None)


def test_model_factory_registry_and_lazy_timm(monkeypatch):
    available = ModelFactory.available_models()
    assert {"custom_cnn", "convnext", "mock"}.issubset(set(available))

    assert isinstance(ModelFactory.create_model({"model_name": "custom_cnn"}), FeatherNext)
    assert isinstance(ModelFactory.create_model({"model_name": "mock"}), MockFeatherCam)

    monkeypatch.setattr(ModelFactory, "_MODELS", dict(ModelFactory._MODELS))
    ModelFactory.register("tiny_linear", lambda: nn.Linear(4, 2))
    assert "tiny_linear" in ModelFactory.available_models()
    assert isinstance(ModelFactory.create_model({"model_name": "tiny_linear"}), nn.Linear)

    with pytest.raises(ValueError, match="Unsupported model"):
        ModelFactory.create_model({"model_name": "does_not_exist"})


def test_optimizer_factory_split_lr_and_registry(monkeypatch):
    assert {"adam", "adamw", "sgd", "rmsprop"}.issubset(
        set(OptimizerFactory.available_optimizers())
    )

    model = nn.Module()
    model.backbone = nn.Linear(4, 4)
    model.fc = nn.Linear(4, 2)

    opt = OptimizerFactory.create_optimizer(
        model,
        {"optimizer": "sgd", "lr": 1e-2, "backbone_lr": 1e-4, "weight_decay": 1e-3},
    )
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-2)

    monkeypatch.setattr(OptimizerFactory, "_OPTIMIZERS", dict(OptimizerFactory._OPTIMIZERS))
    OptimizerFactory.register("custom_sgd", torch.optim.SGD)
    custom_opt = OptimizerFactory.create_optimizer(model, {"optimizer": "custom_sgd", "lr": 5e-3})
    assert isinstance(custom_opt, torch.optim.SGD)

    with pytest.raises(ValueError, match="Unsupported optimizer"):
        OptimizerFactory.create_optimizer(model, {"optimizer": "unknown_opt"})


def test_resolve_artifact_ref_variants():
    cfg = {
        "model_name": "custom_cnn",
        "tracker": {"entity": "my-org", "project": "my-proj"},
    }
    assert resolve_artifact_ref(cfg) == "my-org/my-proj/custom_cnn-weights:latest"
    assert resolve_artifact_ref(cfg, "mock") == "my-org/my-proj/mock-weights:latest"
    assert resolve_artifact_ref(cfg, "mock-weights") == "my-org/my-proj/mock-weights:latest"
    assert resolve_artifact_ref(cfg, "mock-weights:v3") == "my-org/my-proj/mock-weights:v3"
    assert (
        resolve_artifact_ref(cfg, "other-org/other-proj/mock-weights:v1")
        == "other-org/other-proj/mock-weights:v1"
    )
    assert (
        resolve_artifact_ref(cfg, "other-org/other-proj/mock-weights")
        == "other-org/other-proj/mock-weights:latest"
    )


def test_evaluate_on_test_from_local_checkpoints(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    cfg = {
        "model_name": "mock",
        "training": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "device": "cpu",
            "checkpoint_dir": str(ckpt_dir),
            "resume_from": True,
        },
    }

    trained_model = ModelFactory.create_model(cfg)
    with torch.no_grad():
        trained_model.fc.weight.fill_(0.0)
        trained_model.fc.bias.fill_(0.0)
        trained_model.fc.bias[3] = 10.0

    opt = OptimizerFactory.create_optimizer(trained_model, cfg["training"])
    best_path = save_checkpoint(
        filepath=ckpt_dir / "best_checkpoint.pt",
        model=trained_model,
        optimizer=opt,
        epoch=1,
        history={"train_loss": [0.1], "train_acc": [1.0], "val_loss": [0.1], "val_acc": [1.0]},
    )

    test_ds = TensorDataset(torch.randn(4, 3, 32, 32), torch.full((4,), 3, dtype=torch.long))
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False)

    fresh_model = ModelFactory.create_model(cfg)
    loss, acc = evaluate_on_test(model=fresh_model, test_loader=test_loader, cfg=cfg)
    assert acc == 1.0
    assert loss >= 0.0

    explicit_cfg = {
        "model_name": "mock",
        "training": {"device": "cpu", "resume_from": str(best_path)},
    }
    fresh_model_2 = ModelFactory.create_model(explicit_cfg)
    loss2, acc2 = trainer_evaluate_on_test(
        model=fresh_model_2, test_loader=test_loader, cfg=explicit_cfg
    )
    assert acc2 == 1.0
    assert loss2 == pytest.approx(loss)


def test_cli_review_config_and_invalid_run_mode(capsys):
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="main")

    review_config(cfg)
    captured = capsys.readouterr().out
    assert "FeatherCam Configuration Review" in captured
    assert "Run Mode       : train" in captured
    assert "Model          : custom_cnn" in captured

    with initialize(version_base=None, config_path="../config"):
        bad_cfg = compose(config_name="main", overrides=["run_mode=invalid_mode"])

    with pytest.raises(ValueError, match="Unsupported run_mode"):
        dispatch_run_mode(bad_cfg)


def test_cli_options_help_and_inline_choices(capsys):
    help_text = format_options_help()
    assert "FeatherCam CLI Options Guide" in help_text
    assert "classification | colorization" in help_text
    assert "custom_cnn | convnext | mock" in help_text
    assert "adam | adamw | sgd | rmsprop" in help_text
    assert "l1 | smooth_l1 | mse" in help_text
    assert "key=value" in help_text

    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="main")

    review_config(cfg)
    captured = capsys.readouterr().out
    assert "[classification | colorization | captioning]" in captured
    assert "[custom_cnn | convnext | mock]" in captured
    assert "--options" in captured
