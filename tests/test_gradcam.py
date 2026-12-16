from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.customcnn import FeatherNext
from src.visualization.gradcam import (
    GradCAM,
    generate_gradcam_report,
    resolve_target_layer,
    save_gradcam_single,
)


class _TinyConvNet(nn.Module):
    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def test_resolve_target_layer_feathernext():
    model = FeatherNext(
        num_blocks=(1, 1),
        cardinality=2,
        base_width=2,
        base_channels=8,
        num_classes=5,
    )
    target = resolve_target_layer(model)
    assert target is model.stages[-1][-1]


def test_resolve_target_layer_generic_cnn():
    model = _TinyConvNet(num_classes=5)
    target = resolve_target_layer(model)
    assert target is model.features[2]


def test_gradcam_generate_shapes_range_and_hook_cleanup():
    torch.manual_seed(0)
    model = FeatherNext(
        num_blocks=(1, 1),
        cardinality=2,
        base_width=2,
        base_channels=8,
        num_classes=5,
    )
    x = torch.randn(2, 3, 32, 32)
    target_layer = resolve_target_layer(model)

    with GradCAM(model, target_layer=target_layer) as gc:
        cams, preds, probs = gc.generate(x)
        assert cams.shape == (2, 32, 32)
        assert preds.shape == (2,)
        assert probs.shape == (2,)
        assert float(cams.min()) >= 0.0
        assert float(cams.max()) <= 1.0 + 1e-6
        assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0 + 1e-6

        # Explicit target_class override works
        cams_explicit, _, _ = gc.generate(x, target_class=3)
        assert cams_explicit.shape == (2, 32, 32)

    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0


def test_save_gradcam_single_and_report(tmp_path: Path):
    torch.manual_seed(42)
    model = _TinyConvNet(num_classes=4)
    images = torch.randn(12, 3, 32, 32)
    # Craft labels so at least some predictions match and some mismatch
    with torch.no_grad():
        preds = model(images).argmax(dim=1)
    labels = preds.clone()
    labels[:6] = (preds[:6] + 1) % 4  # Force first 6 to be misclassified

    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    class_names = [f"Species {i}" for i in range(4)]

    # Single-image figure
    with GradCAM(model) as gc:
        cams, _, _ = gc.generate(images[:1])
    single_path = save_gradcam_single(
        images[0], cams[0], tmp_path / "single.png", title="Test Bird"
    )
    assert single_path.exists() and single_path.stat().st_size > 0

    # Full correct + wrong report
    report_dir = tmp_path / "report"
    result = generate_gradcam_report(
        model=model,
        dataloader=loader,
        device=torch.device("cpu"),
        output_dir=report_dir,
        class_names=class_names,
        num_correct=2,
        num_wrong=2,
    )
    assert result["correct_count"] == 2
    assert result["wrong_count"] == 2
    assert result["correct_path"].exists()
    assert result["wrong_path"].exists()
    assert result["summary_path"].exists()
