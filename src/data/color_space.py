from typing import Tuple

import torch

from src.data.cub200 import IMAGENET_MEAN, IMAGENET_STD

_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)

_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)

_D65_WHITE = (0.95047, 1.00000, 1.08883)
_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA_CUBED = _LAB_DELTA**3
_LAB_LINEAR_SCALE = 1.0 / (3.0 * (_LAB_DELTA**2))
_LAB_OFFSET = 4.0 / 29.0


def _apply_color_matrix(tensor: torch.Tensor, matrix: Tuple[Tuple[float, ...], ...]) -> torch.Tensor:
    """Apply a 3x3 channel transform along dim=-3 for `(3, H, W)` or `(B, 3, H, W)` tensors."""
    mat = torch.tensor(matrix, dtype=tensor.dtype, device=tensor.device)
    return torch.einsum("ij,...jhw->...ihw", mat, tensor)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """
    Convert an sRGB tensor in `[0, 1]` of shape `(3, H, W)` or `(B, 3, H, W)`
    to CIE Lab (`L` in `[0, 100]`, `a, b` in `[-128, 127]`).
    """
    if rgb.ndim not in (3, 4) or rgb.shape[-3] != 3:
        raise ValueError(f"Expected tensor of shape (3, H, W) or (B, 3, H, W), got {tuple(rgb.shape)}.")

    rgb_clamped = rgb.clamp(0.0, 1.0)
    linear_rgb = torch.where(
        rgb_clamped <= 0.04045,
        rgb_clamped / 12.92,
        ((rgb_clamped.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4,
    )

    xyz = _apply_color_matrix(linear_rgb, _RGB_TO_XYZ)
    white = torch.tensor(_D65_WHITE, dtype=xyz.dtype, device=xyz.device).view(*((1,) * (xyz.ndim - 3)), 3, 1, 1)
    xyz_scaled = xyz / white

    f_xyz = torch.where(
        xyz_scaled > _LAB_DELTA_CUBED,
        xyz_scaled.clamp(min=_LAB_DELTA_CUBED) ** (1.0 / 3.0),
        _LAB_LINEAR_SCALE * xyz_scaled + _LAB_OFFSET,
    )

    fx = f_xyz[..., 0, :, :]
    fy = f_xyz[..., 1, :, :]
    fz = f_xyz[..., 2, :, :]

    l_chan = 116.0 * fy - 16.0
    a_chan = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return torch.stack((l_chan, a_chan, b_chan), dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """
    Convert a CIE Lab tensor of shape `(3, H, W)` or `(B, 3, H, W)`
    back to sRGB clamped to `[0, 1]`.
    """
    if lab.ndim not in (3, 4) or lab.shape[-3] != 3:
        raise ValueError(f"Expected tensor of shape (3, H, W) or (B, 3, H, W), got {tuple(lab.shape)}.")

    l_chan = lab[..., 0, :, :]
    a_chan = lab[..., 1, :, :]
    b_chan = lab[..., 2, :, :]

    fy = (l_chan + 16.0) / 116.0
    fx = a_chan / 500.0 + fy
    fz = fy - b_chan / 200.0
    f_xyz = torch.stack((fx, fy, fz), dim=-3)

    xyz_scaled = torch.where(
        f_xyz > _LAB_DELTA,
        f_xyz**3,
        3.0 * (_LAB_DELTA**2) * (f_xyz - _LAB_OFFSET),
    )
    white = torch.tensor(_D65_WHITE, dtype=lab.dtype, device=lab.device).view(*((1,) * (lab.ndim - 3)), 3, 1, 1)
    xyz = xyz_scaled * white

    linear_rgb = _apply_color_matrix(xyz, _XYZ_TO_RGB).clamp(0.0, 1.0)
    srgb = torch.where(
        linear_rgb <= 0.0031308,
        12.92 * linear_rgb,
        1.055 * (linear_rgb.clamp(min=0.0031308) ** (1.0 / 2.4)) - 0.055,
    )
    return srgb.clamp(0.0, 1.0)


def normalize_lab(lab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split CIE Lab tensor into normalized `(l_norm, ab_norm)`:
      - `l_norm`: `(..., 1, H, W)` scaled to `[0, 1]`
      - `ab_norm`: `(..., 2, H, W)` scaled to `[-1, 1]`
    """
    l_norm = lab[..., :1, :, :] / 100.0
    ab_norm = lab[..., 1:3, :, :] / 128.0
    return l_norm, ab_norm


def denormalize_lab(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """Reconstruct unnormalized CIE Lab tensor from `(l_norm, ab_norm)`."""
    return torch.cat((l_norm * 100.0, ab_norm * 128.0), dim=-3)


def lab_norm_to_rgb(l_norm: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """Convert normalized `(l_norm, ab_norm)` directly to sRGB in `[0, 1]`."""
    return lab_to_rgb(denormalize_lab(l_norm, ab_norm))


def l_to_encoder_input(l_norm: torch.Tensor) -> torch.Tensor:
    """
    Expand normalized `L` channel `(..., 1, H, W)` in `[0, 1]` to a 3-channel
    ImageNet-normalized tensor suitable for RGB-pretrained vision encoders.
    """
    if l_norm.ndim not in (3, 4) or l_norm.shape[-3] != 1:
        raise ValueError(f"Expected l_norm of shape (1, H, W) or (B, 1, H, W), got {tuple(l_norm.shape)}.")

    prefix_shape = l_norm.shape[:-3]
    repeated = l_norm.expand(*prefix_shape, 3, l_norm.shape[-2], l_norm.shape[-1])
    view_shape = (*((1,) * len(prefix_shape)), 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=l_norm.dtype, device=l_norm.device).view(*view_shape)
    std = torch.tensor(IMAGENET_STD, dtype=l_norm.dtype, device=l_norm.device).view(*view_shape)
    return (repeated - mean) / std
