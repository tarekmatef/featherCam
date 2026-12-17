from typing import Optional, Sequence

import torch
from torch import nn

class ResNeXtStageBlock(nn.Module):
    def __init__(
        self,
        in_c,
        c_per_group,
        groups,
        out_c,
        stride=1,
        group_dropout: float = 0.0,
    ):
        super().__init__()
        if not (0.0 <= float(group_dropout) < 1.0):
            raise ValueError(f"group_dropout must be in [0.0, 1.0), got {group_dropout!r}")

        self.groups = int(groups)
        self.c_per_group = int(c_per_group)
        self.group_dropout = float(group_dropout)
        mid_c = self.c_per_group * self.groups

        self.conv1 = nn.Conv2d(in_c, mid_c, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_c)

        # Downsampling stride applied at the 3x3 grouped convolution
        self.conv2 = nn.Conv2d(
            mid_c, mid_c, kernel_size=3, stride=stride, padding=1,
            groups=self.groups, bias=False
        )
        self.bn2 = nn.BatchNorm2d(mid_c)

        self.conv3 = nn.Conv2d(mid_c, out_c, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c)

        self.act = nn.GELU()

        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def _apply_group_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """Randomly drop entire grouped-conv paths during training with inverted scaling."""
        if not self.training or self.group_dropout <= 0.0:
            return x
        keep_prob = 1.0 - self.group_dropout
        mask = (
            torch.rand(
                (x.size(0), self.groups, 1, 1, 1),
                device=x.device,
                dtype=x.dtype,
            )
            < keep_prob
        ).to(x.dtype) / keep_prob
        return (
            x.view(x.size(0), self.groups, self.c_per_group, x.size(2), x.size(3)) * mask
        ).reshape_as(x)

    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)))
        out = self._apply_group_dropout(out)
        out = self.bn3(self.conv3(out))
        return self.act(out + res)


class FeatherNext(nn.Module):
    def __init__(
        self,
        num_blocks: Sequence[int] = (2, 3, 4, 6, 4, 3),
        cardinality: int = 8,
        base_width: int = 4,
        base_channels: int = 64,
        num_classes: int = 200,
        groups: Optional[int] = None,
        group_dropout: float = 0.0,
        head_dropout: float = 0.0,
    ):
        super().__init__()
        if groups is not None:
            cardinality = groups

        blocks_per_stage = tuple(int(b) for b in num_blocks)
        if not blocks_per_stage or any(b <= 0 for b in blocks_per_stage):
            raise ValueError(
                f"num_blocks must be a non-empty sequence of positive integers, got {num_blocks!r}"
            )
        if cardinality <= 0:
            raise ValueError(f"cardinality must be positive, got {cardinality!r}")
        if base_width <= 0:
            raise ValueError(f"base_width must be positive, got {base_width!r}")
        if base_channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels!r}")
        if not (0.0 <= float(group_dropout) < 1.0):
            raise ValueError(f"group_dropout must be in [0.0, 1.0), got {group_dropout!r}")
        if not (0.0 <= float(head_dropout) < 1.0):
            raise ValueError(f"head_dropout must be in [0.0, 1.0), got {head_dropout!r}")

        self.num_blocks = blocks_per_stage
        self.cardinality = int(cardinality)
        self.base_width = int(base_width)
        self.base_channels = int(base_channels)
        self.group_dropout = float(group_dropout)
        self.head_dropout_p = float(head_dropout)
        self.in_channels = self.base_channels

        # Stem: Keep 224x224 intact for fine texture capture
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.base_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(self.base_channels),
            nn.GELU(),
        )

        # Build stages dynamically from num_blocks with linearly depth-scaled group_dropout
        # (0.0 at block 0 up to `group_dropout` at the final block).
        total_blocks = sum(self.num_blocks)
        block_offset = 0
        self.stages = nn.ModuleList()
        for stage_idx, stage_blocks in enumerate(self.num_blocks):
            scale = 2 ** stage_idx
            out_channels = self.base_channels * scale
            c_per_group = self.base_width * scale
            stride = 1 if stage_idx == 0 else 2
            stage_drop_rates = [
                self.group_dropout * ((block_offset + b_idx) / max(total_blocks - 1, 1))
                for b_idx in range(stage_blocks)
            ]
            block_offset += stage_blocks
            self.stages.append(
                self.make_layer(
                    num_blocks=stage_blocks,
                    out_channels=out_channels,
                    c_per_group=c_per_group,
                    stride=stride,
                    group_dropouts=stage_drop_rates,
                )
            )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_dropout = nn.Dropout(p=self.head_dropout_p) if self.head_dropout_p > 0.0 else nn.Identity()
        self.fc = nn.Linear(self.in_channels, num_classes)

    def make_layer(
        self,
        num_blocks: int,
        out_channels: int,
        c_per_group: int,
        stride: int = 1,
        group_dropouts: Optional[Sequence[float]] = None,
    ) -> nn.Sequential:
        layers = []
        for b_idx in range(num_blocks):
            block_stride = stride if b_idx == 0 else 1
            block_gd = float(group_dropouts[b_idx]) if group_dropouts is not None else 0.0
            layers.append(
                ResNeXtStageBlock(
                    in_c=self.in_channels,
                    c_per_group=c_per_group,
                    groups=self.cardinality,
                    out_c=out_channels,
                    stride=block_stride,
                    group_dropout=block_gd,
                )
            )
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.pool(x).flatten(1)
        x = self.head_dropout(x)
        return self.fc(x)

class FeatherCam(nn.Module):
    def __init__(self, num_classes=200):
        super().__init__()

        # Stage 1: 3x224x224 -> 32x112x112 (2 Convs: 3->32, 32->32)
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

        # Stage 2: 32x112x112 -> 64x56x56 (2 Convs: 32->64, 64->64)
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

        # Stage 3: 64x56x56 -> 128x28x28 (1 Conv: 64->128)
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

        # Stage 4: 128x28x28 -> 256x14x14 (1 Conv: 128->256)
        self.stage4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

class MockFeatherCam(nn.Module):
    """
    Lightweight mock module for unit tests and factory validation.
    Accepts (B, C, H, W) and outputs (B, num_classes).
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 200):
        super().__init__()
        self.num_classes = num_classes
        # Pools any spatial dimension (e.g., 224x224, 64x64) down to (1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, C, 1, 1)
        x = self.pool(x)
        # Flatten: (B, C, 1, 1) -> (B, C)
        x = torch.flatten(x, 1)
        # Output logits: (B, num_classes)
        return self.fc(x)
