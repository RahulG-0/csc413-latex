"""Fixed sinusoidal positional encodings (no parameters).

The only component that differs between the two models in the ablation:
  - GridPE2D: [PE_{d/2}(row) ; PE_{d/2}(col)]
  - GridPE1D: PE_d(k) with k = row * w_i + col  (each image's own grid flattened row by row)
"""
import math

import torch
import torch.nn as nn


def sinusoidal(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Map integer positions of shape (...) to encodings of shape (..., dim).

    PE(p)[2m] = sin(p / 10000^(2m/dim)), PE(p)[2m+1] = cos(p / 10000^(2m/dim)).
    """
    if dim % 2 != 0:
        raise ValueError(f"encoding dimension must be even, got {dim}")
    pos = positions.to(torch.float32).unsqueeze(-1)  # (..., 1)
    m = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
    freq = torch.exp(-math.log(10000.0) * m / dim)  # (dim/2,)
    angles = pos * freq  # (..., dim/2)
    pe = torch.zeros(*positions.shape, dim, device=positions.device)
    pe[..., 0::2] = torch.sin(angles)
    pe[..., 1::2] = torch.cos(angles)
    return pe


class GridPE2D(nn.Module):
    """Adds [PE(row) ; PE(col)] (each d/2 wide) to a (B, H, W, d) feature grid."""

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        _, h, w, d = grid.shape
        rows = sinusoidal(torch.arange(h, device=grid.device), d // 2)  # (H, d/2)
        cols = sinusoidal(torch.arange(w, device=grid.device), d // 2)  # (W, d/2)
        pe = torch.cat(
            [rows[:, None, :].expand(h, w, d // 2), cols[None, :, :].expand(h, w, d // 2)],
            dim=-1,
        )  # (H, W, d)
        return grid + pe.to(grid.dtype)


class GridPE1D(nn.Module):
    """Adds PE_d(k), k = row * w_i + col, to a (B, H, W, d) feature grid.

    w_i is each image's own (unpadded) grid width, so an image gets the same positions
    whatever it is batched with. Without `widths`, every image is assumed to fill the
    grid (w_i = W). Padded columns get overlapping positions but are masked out of
    cross-attention.
    """

    def forward(self, grid: torch.Tensor, widths: torch.Tensor | None = None) -> torch.Tensor:
        b, h, w, d = grid.shape
        if widths is None:
            widths = torch.full((b,), w, device=grid.device, dtype=torch.long)
        rows = torch.arange(h, device=grid.device)[None, :, None]
        cols = torch.arange(w, device=grid.device)[None, None, :]
        k = rows * widths.to(grid.device, torch.long)[:, None, None] + cols  # (B, H, W)
        return grid + sinusoidal(k, d).to(grid.dtype)


def make_grid_pe(kind: str) -> nn.Module:
    kind = kind.lower()
    if kind == "2d":
        return GridPE2D()
    if kind == "1d":
        return GridPE1D()
    raise ValueError(f"pe must be '1d' or '2d', got {kind!r}")
