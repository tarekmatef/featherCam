from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.evaluator import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
)


class _DeterministicLogitModel(nn.Module):
    """Returns input tensors directly as logits for exact metric verification."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_compute_classification_metrics_exact_values(tmp_path: Path):
    # 3 classes, 6 samples:
    # True: [0, 0, 1, 1, 2, 2]
    # Pred: [0, 1, 1, 1, 2, 0]
    # Confusion matrix:
    #   class 0: TP=1, FN=1, FP=1 -> P=0.5, R=0.5, F1=0.5
    #   class 1: TP=2, FN=0, FP=1 -> P=2/3, R=1.0, F1=0.8
    #   class 2: TP=1, FN=1, FP=0 -> P=1.0, R=0.5, F1=2/3
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0],  # pred 0 (true 0)
            [0.0, 5.0, 0.0],  # pred 1 (true 0) -> error
            [0.0, 5.0, 0.0],  # pred 1 (true 1)
            [0.0, 5.0, 0.0],  # pred 1 (true 1)
            [0.0, 0.0, 5.0],  # pred 2 (true 2)
            [5.0, 0.0, 0.0],  # pred 0 (true 2) -> error
        ]
    )
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=3)

    metrics = compute_classification_metrics(
        model=_DeterministicLogitModel(),
        dataloader=loader,
        device=torch.device("cpu"),
    )

    assert metrics["top1_acc"] == pytest.approx(4 / 6)
    assert metrics["top5_acc"] == pytest.approx(1.0)
    assert metrics["macro_precision"] == pytest.approx((0.5 + 2 / 3 + 1.0) / 3)
    assert metrics["macro_recall"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert metrics["confusion_matrix"].shape == (3, 3)
    assert len(metrics["top_confusions"]) == 2

    cm_plot = save_confusion_matrix_plot(
        confusion_matrix=metrics["confusion_matrix"],
        output_path=tmp_path / "cm.png",
        top_confusions=metrics["top_confusions"],
        class_names=["Robin", "Sparrow", "Finch"],
        title="Test CM",
    )
    assert cm_plot.exists() and cm_plot.stat().st_size > 0
