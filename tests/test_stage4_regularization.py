import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.customcnn import FeatherNext, ResNeXtStageBlock
from src.models.factory import ModelFactory
from src.training.optimizer import OptimizerFactory
from src.training.trainer import _build_scheduler, train


def test_feathernext_depth_scaled_group_dropout_schedule():
    model = FeatherNext(
        num_blocks=(2, 2, 2),
        cardinality=4,
        base_width=2,
        base_channels=16,
        num_classes=10,
        group_dropout=0.2,
        head_dropout=0.25,
    )
    rates = [block.group_dropout for stage in model.stages for block in stage]
    assert len(rates) == 6
    assert rates[0] == pytest.approx(0.0)
    assert rates[-1] == pytest.approx(0.2)
    assert rates == sorted(rates)
    assert isinstance(model.head_dropout, torch.nn.Dropout)
    assert model.head_dropout.p == pytest.approx(0.25)


def test_group_dropout_train_vs_eval_and_expectation():
    torch.manual_seed(0)
    block = ResNeXtStageBlock(in_c=16, c_per_group=2, groups=8, out_c=16, group_dropout=0.25)
    x = torch.ones(4, 16, 8, 8)

    # Eval mode must be deterministic and exact identity (marginalization)
    block.eval()
    y_eval_1 = block._apply_group_dropout(x)
    y_eval_2 = block._apply_group_dropout(x)
    assert torch.equal(y_eval_1, x)
    assert torch.equal(y_eval_1, y_eval_2)

    # Train mode drops whole groups and scales by 1/(1-p), preserving expectation
    block.train()
    samples = torch.stack([block._apply_group_dropout(x) for _ in range(200)], dim=0)
    assert not torch.allclose(samples[0], x)
    assert samples.mean().item() == pytest.approx(1.0, abs=0.05)


def test_factory_passes_group_and_head_dropout():
    cfg = {
        "model_name": "custom_cnn",
        "model": {
            "num_blocks": [1, 2],
            "cardinality": 4,
            "base_width": 2,
            "base_channels": 16,
            "num_classes": 10,
            "group_dropout": 0.15,
            "head_dropout": 0.2,
        },
    }
    model = ModelFactory.create_model(cfg)
    assert isinstance(model, FeatherNext)
    assert model.group_dropout == pytest.approx(0.15)
    assert model.stages[0][0].group_dropout == pytest.approx(0.0)
    assert model.stages[-1][-1].group_dropout == pytest.approx(0.15)


def test_cosine_warmup_scheduler_trajectory():
    model = torch.nn.Linear(4, 2)
    opt = OptimizerFactory.create_optimizer(
        model, {"optimizer": "adamw", "lr": 1e-3, "backbone_lr": 1e-3, "weight_decay": 0.01}
    )
    train_cfg = {"scheduler": "cosine", "warmup_epochs": 3, "min_lr": 1e-6}
    sched = _build_scheduler(opt, train_cfg, {}, epochs=10)
    assert sched is not None

    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Warmup increases monotonically up to peak lr at epoch index 3
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3]
    assert lrs[3] == pytest.approx(1e-3, rel=1e-3)
    # Cosine decays after warmup toward min_lr
    assert lrs[-1] < lrs[5] < lrs[3]


def test_train_with_label_smoothing_and_cosine_warmup():
    torch.manual_seed(0)
    model = FeatherNext(
        num_blocks=(1, 1),
        cardinality=2,
        base_width=2,
        base_channels=8,
        num_classes=4,
        group_dropout=0.1,
        head_dropout=0.1,
    )
    opt = OptimizerFactory.create_optimizer(model, {"optimizer": "adamw", "lr": 3e-4, "weight_decay": 0.01})
    x = torch.randn(8, 3, 16, 16)
    y = torch.randint(0, 4, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4)

    cfg = {
        "training": {
            "epochs": 4,
            "label_smoothing": 0.1,
            "scheduler": "cosine",
            "warmup_epochs": 2,
            "min_lr": 1e-6,
            "checkpoint_dir": None,
            "early_stopping": {"enabled": False},
        }
    }
    history = train(model, opt, loader, loader, cfg=cfg, device=torch.device("cpu"))
    assert len(history["train_loss"]) == 4
    assert len(history["val_loss"]) == 4
