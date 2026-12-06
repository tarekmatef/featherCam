from types import SimpleNamespace

from hydra import compose, initialize
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cli import _resolve_resume_run_id, format_options_help, review_config
from src.evaluation.colorization_metrics import evaluate_colorization_on_test
from src.evaluation.evaluator import evaluate_on_test
from src.models.colorizer import build_colorization_model
from src.models.factory import ModelFactory
import src.tracking.wandb_tracker as wt
from src.training.checkpoint import peek_checkpoint_run_id, save_checkpoint
from src.training.colorization_trainer import train_colorization
from src.training.optimizer import OptimizerFactory
from src.training.trainer import train


def test_run_name_group_and_tags_generation():
    cls_cfg = {
        "task": "classification",
        "model_name": "convnext",
        "training": {"optimizer": "AdamW", "lr": 0.001, "epochs": 15},
        "tracker": {"tags": ["cub200", "convnext"]},
    }
    assert wt.build_run_name(cls_cfg, timestamp="20261206-2000") == "cls-convnext-adamw-lr1e-3-ep15-20261206-2000"
    assert wt.build_run_group(cls_cfg) == "cls-convnext"
    assert wt.build_run_tags(cls_cfg) == ["classification", "convnext", "adamw", "cub200"]

    color_frozen_cfg = {
        "task": "colorization",
        "colorization": {
            "encoder_name": "convnext",
            "freeze_encoder": True,
            "loss": "l1",
            "optimizer": "AdamW",
            "lr": 0.0005,
            "epochs": 20,
        },
        "tracker": {},
    }
    assert (
        wt.build_run_name(color_frozen_cfg, timestamp="20261206-2000")
        == "color-convnext-frozen-l1-lr5e-4-ep20-20261206-2000"
    )
    assert wt.build_run_group(color_frozen_cfg) == "color-convnext"
    assert wt.build_run_tags(color_frozen_cfg) == [
        "colorization",
        "convnext",
        "adamw",
        "l1",
        "frozen",
    ]

    color_ft_cfg = {
        "task": "colorization",
        "colorization": {
            "encoder_name": "convnext",
            "freeze_encoder": False,
            "loss": "mse",
            "optimizer": "AdamW",
            "lr": 0.001,
            "epochs": 30,
        },
        "tracker": {"run_name": "custom-color-run", "group": "ablations"},
    }
    assert wt.build_run_name(color_ft_cfg) == "custom-color-run"
    assert wt.build_run_group(color_ft_cfg) == "ablations"
    assert "finetune" in wt.build_run_tags(color_ft_cfg)


def test_start_run_passes_hygiene_fields_and_preserves_name_on_resume(monkeypatch):
    calls = []

    class _FakeWandb:
        run = None

        @staticmethod
        def init(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(id="new_id", name=kwargs.get("name"))

    monkeypatch.setattr(wt, "wandb", _FakeWandb)

    cfg = {
        "task": "classification",
        "model_name": "mock",
        "training": {"optimizer": "AdamW", "lr": 1e-3, "epochs": 5},
        "tracker": {
            "entity": "feathercam",
            "project": "feathercam-cnn",
            "notes": "baseline test",
            "tags": ["smoke"],
        },
    }

    wt.start_run(cfg, job_type="train")
    assert len(calls) == 1
    assert calls[0]["group"] == "cls-mock"
    assert calls[0]["notes"] == "baseline test"
    assert "smoke" in calls[0]["tags"]
    assert calls[0]["name"].startswith("cls-mock-adamw-lr1e-3-ep5-")

    wt.start_run(cfg, job_type="train", run_id="orig_run_123")
    assert calls[1]["id"] == "orig_run_123"
    assert calls[1]["resume"] == "allow"
    assert "name" not in calls[1]


def test_checkpoint_persists_and_peeks_wandb_run_id(tmp_path, monkeypatch):
    class _FakeArtifact:
        def __init__(self, name, type, metadata=None):
            self.name = name
            self.type = type
            self.metadata = metadata or {}

        def add_file(self, path, name=None):
            pass

        def wait(self):
            return self

    logged_artifacts = []

    class _FakeRun:
        id = "run_xyz"
        name = "cls-mock-run"

        @staticmethod
        def log_artifact(artifact):
            logged_artifacts.append(artifact)
            return artifact

    class _FakeWandb:
        run = _FakeRun()
        Artifact = _FakeArtifact

        @staticmethod
        def watch(*args, **kwargs):
            pass

        @staticmethod
        def log(*args, **kwargs):
            pass

        @staticmethod
        def Image(path, caption=None):
            return {"path": path, "caption": caption}

    monkeypatch.setattr(wt, "wandb", _FakeWandb)

    # Classification checkpoint persistence
    cls_ckpt_dir = tmp_path / "cls_ckpts"
    cls_cfg = {
        "model_name": "mock",
        "training": {
            "optimizer": "adamw",
            "lr": 1e-2,
            "epochs": 1,
            "batch_size": 4,
            "device": "cpu",
            "checkpoint_dir": str(cls_ckpt_dir),
            "resume_from": None,
        },
    }
    cls_model = ModelFactory.create_model(cls_cfg)
    cls_opt = OptimizerFactory.create_optimizer(cls_model, cls_cfg["training"])
    train_ds = TensorDataset(torch.randn(4, 3, 32, 32), torch.randint(0, 200, (4,)))
    val_ds = TensorDataset(torch.randn(4, 3, 32, 32), torch.randint(0, 200, (4,)))
    train(
        model=cls_model,
        opt=cls_opt,
        train_loader=DataLoader(train_ds, batch_size=2),
        val_loader=DataLoader(val_ds, batch_size=2),
        cfg=cls_cfg,
    )
    assert peek_checkpoint_run_id(cls_ckpt_dir / "latest_checkpoint.pt") == "run_xyz"
    assert peek_checkpoint_run_id(cls_ckpt_dir / "best_checkpoint.pt") == "run_xyz"
    assert (
        _resolve_resume_run_id({**cls_cfg["training"], "resume_from": True}, "outputs/checkpoints")
        == "run_xyz"
    )
    assert peek_checkpoint_run_id(tmp_path / "missing.pt") is None
    assert logged_artifacts[0].metadata["wandb_run_id"] == "run_xyz"

    # Colorization checkpoint persistence
    color_ckpt_dir = tmp_path / "color_ckpts"
    color_cfg = {
        "colorization": {
            "encoder_name": "mock",
            "freeze_encoder": True,
            "loss": "l1",
            "optimizer": "adamw",
            "lr": 1e-3,
            "epochs": 1,
            "device": "cpu",
            "checkpoint_dir": str(color_ckpt_dir),
            "viz_dir": str(tmp_path / "color_viz"),
            "viz_every": 1,
        }
    }
    color_model = build_colorization_model(color_cfg)
    color_opt = OptimizerFactory.create_optimizer(color_model, color_cfg["colorization"])
    c_train = TensorDataset(torch.rand(4, 1, 32, 32), torch.rand(4, 2, 32, 32) * 2 - 1)
    c_val = TensorDataset(torch.rand(2, 1, 32, 32), torch.rand(2, 2, 32, 32) * 2 - 1)
    train_colorization(
        model=color_model,
        opt=color_opt,
        train_loader=DataLoader(c_train, batch_size=2),
        val_loader=DataLoader(c_val, batch_size=2),
        cfg=color_cfg,
    )
    assert peek_checkpoint_run_id(color_ckpt_dir / "latest_checkpoint.pt") == "run_xyz"
    assert peek_checkpoint_run_id(color_ckpt_dir / "best_checkpoint.pt") == "run_xyz"


def test_evaluate_attaches_test_summary_to_training_run(tmp_path, monkeypatch):
    summary_updates = []

    class _FakeApiRun:
        def __init__(self, path):
            self.path = path
            self.summary = {}
            self.updated = False

        def update(self):
            self.updated = True
            summary_updates.append((self.path, dict(self.summary)))

    class _FakeApi:
        @staticmethod
        def run(path):
            return _FakeApiRun(path)

    class _FakeWandb:
        run = None
        Api = _FakeApi

    monkeypatch.setattr(wt, "wandb", _FakeWandb)

    # Classification evaluation attaching test/* to training run
    cls_ckpt_dir = tmp_path / "cls"
    cls_cfg = {
        "model_name": "mock",
        "tracker": {"entity": "feathercam", "project": "feathercam-cnn", "log_test_to_run": True},
        "training": {
            "optimizer": "adamw",
            "lr": 1e-3,
            "device": "cpu",
            "checkpoint_dir": str(cls_ckpt_dir),
            "resume_from": True,
        },
    }
    cls_model = ModelFactory.create_model(cls_cfg)
    cls_opt = OptimizerFactory.create_optimizer(cls_model, cls_cfg["training"])
    save_checkpoint(
        filepath=cls_ckpt_dir / "best_checkpoint.pt",
        model=cls_model,
        optimizer=cls_opt,
        epoch=1,
        history={"train_loss": [0.1], "train_acc": [1.0], "val_loss": [0.1], "val_acc": [1.0]},
        extra_state={"wandb_run_id": "run_train_42"},
    )
    cls_test_loader = DataLoader(
        TensorDataset(torch.randn(4, 3, 32, 32), torch.randint(0, 200, (4,))),
        batch_size=2,
    )
    evaluate_on_test(model=ModelFactory.create_model(cls_cfg), test_loader=cls_test_loader, cfg=cls_cfg)
    assert len(summary_updates) == 1
    assert summary_updates[0][0] == "feathercam/feathercam-cnn/run_train_42"
    assert "test/loss" in summary_updates[0][1]
    assert "test/acc" in summary_updates[0][1]

    # Colorization evaluation attaching test/* to training run
    color_ckpt_dir = tmp_path / "color"
    color_cfg = {
        "tracker": {"entity": "feathercam", "project": "feathercam-cnn", "log_test_to_run": True},
        "colorization": {
            "encoder_name": "mock",
            "optimizer": "adamw",
            "lr": 1e-3,
            "device": "cpu",
            "checkpoint_dir": str(color_ckpt_dir),
            "resume_from": True,
        },
    }
    color_model = build_colorization_model(color_cfg)
    color_opt = OptimizerFactory.create_optimizer(color_model, color_cfg["colorization"])
    save_checkpoint(
        filepath=color_ckpt_dir / "best_checkpoint.pt",
        model=color_model,
        optimizer=color_opt,
        epoch=1,
        history={"train_loss": [0.1], "val_loss": [0.1], "val_psnr": [20.0], "val_mae": [0.05]},
        extra_state={"wandb_run_id": "run_color_99"},
    )
    color_test_loader = DataLoader(
        TensorDataset(torch.rand(4, 1, 32, 32), torch.rand(4, 2, 32, 32) * 2 - 1),
        batch_size=2,
    )
    evaluate_colorization_on_test(
        model=build_colorization_model(color_cfg),
        test_loader=color_test_loader,
        cfg=color_cfg,
    )
    assert len(summary_updates) == 2
    assert summary_updates[1][0] == "feathercam/feathercam-cnn/run_color_99"
    assert "test/psnr" in summary_updates[1][1]
    assert "test/mae" in summary_updates[1][1]

    # Opt-out skips W&B API update
    opt_out_cfg = {
        **cls_cfg,
        "tracker": {**cls_cfg["tracker"], "log_test_to_run": False},
    }
    evaluate_on_test(model=ModelFactory.create_model(opt_out_cfg), test_loader=cls_test_loader, cfg=opt_out_cfg)
    assert len(summary_updates) == 2


def test_cli_review_config_shows_tracker_hygiene_fields(capsys):
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(
            config_name="main",
            overrides=["tracker.tags=[baseline]", "tracker.notes=hygiene check"],
        )

    review_config(cfg)
    output = capsys.readouterr().out
    assert "Run Name     :" in output
    assert "(auto)" in output
    assert "Group        : cls-custom_cnn" in output
    assert "baseline" in output
    assert "Notes        : hygiene check" in output
    assert "Log Test->Run: True" in output

    options_text = format_options_help()
    assert "tracker.run_name" in options_text
    assert "tracker.log_test_to_run" in options_text
