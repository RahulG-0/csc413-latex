"""CNN encoder: image (B, 1, H, W) -> feature grid (B, H', W', d).

conv_padding=True  : 3x3 convs use padding=1, so each block only halves the map (H/8 x W/8).
conv_padding=False : 3x3 convs are "valid" (no padding); each conv trims 1 px per side, so
                     the grid is smaller (e.g. 64x256 -> 4x28) and border context is lost.
"""
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@contextmanager
def preserve_batch_norm_buffers(block):
    """Recompute with temporary running statistics so each batch updates them once."""
    buffers = []
    for norm in (block.bn1, block.bn2):
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            value = getattr(norm, name)
            buffers.append((norm, name, value))
            setattr(norm, name, value.clone())
    try:
        yield
    finally:
        for norm, name, value in buffers:
            setattr(norm, name, value)


class ROCmBatchNorm2d(nn.BatchNorm2d):
    """Standard BatchNorm, using native GPU kernels on ROCm for variable widths.

    MIOpen's shape-specific BatchNorm setup is expensive for each new image width.
    Parameter names, running statistics and the BatchNorm definition stay unchanged.
    Low-precision activations are normalized in FP32, then returned in their original
    dtype, avoiding reduced-precision affine gradients in the native BF16 kernel.
    Only this synchronous forward's backend selection is changed; convolutions keep MIOpen.
    """

    def forward(self, x):
        if x.is_cuda and torch.version.hip:
            enabled = torch.backends.cudnn.enabled
            try:
                torch.backends.cudnn.enabled = False
                compute_x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
                return super().forward(compute_x).to(x.dtype)
            finally:
                torch.backends.cudnn.enabled = enabled
        return super().forward(x)


class ResBlock(nn.Module):
    """Two 3x3 conv layers with BatchNorm + ReLU, a 1x1 skip, then 2x2 max-pool."""

    def __init__(self, in_ch: int, out_ch: int, padding: bool = True,
                 pool_size: tuple[int, int] = (2, 2)):
        super().__init__()
        pad = 1 if padding else 0
        self.padding = padding
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=pad, bias=False)
        self.bn1 = ROCmBatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=pad, bias=False)
        self.bn2 = ROCmBatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.pool = nn.MaxPool2d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        skip = self.skip(x)
        if not self.padding:  # two valid 3x3 convs trim 2 px per side; crop the skip to match
            skip = skip[..., 2:-2, 2:-2]
        out = F.relu(out + skip)
        return self.pool(out)


class CNNEncoder(nn.Module):
    def __init__(self, channels=(64, 128, 256), in_channels: int = 1, conv_padding: bool = True,
                 pool_sizes=None):
        super().__init__()
        self.conv_padding = conv_padding
        self.checkpoint_blocks = False
        chans = [in_channels, *channels]
        self.pool_sizes = tuple(map(tuple, pool_sizes)) if pool_sizes is not None else ((2, 2),) * len(channels)
        if len(self.pool_sizes) != len(channels) or any(
            len(size) != 2 or any(type(n) is not int or n < 1 for n in size)
            for size in self.pool_sizes
        ):
            raise ValueError("pool_sizes must contain one positive (height, width) pair per CNN block")
        self.blocks = nn.Sequential(
            *[ResBlock(chans[i], chans[i + 1], conv_padding, size)
              for i, size in enumerate(self.pool_sizes)]
        )
        self.out_dim = channels[-1]
        # Smallest input side that still yields a >=1 cell grid.
        self.min_height = self.min_width = 1
        trim = 0 if conv_padding else 4
        for ph, pw in reversed(self.pool_sizes):
            self.min_height = ph * self.min_height + trim
            self.min_width = pw * self.min_width + trim
        self.min_input = max(self.min_height, self.min_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
            feats = x
            for block in self.blocks:
                feats = checkpoint(block, feats, use_reentrant=False,
                                   context_fn=lambda block=block: (
                                       nullcontext(), preserve_batch_norm_buffers(block)))
        else:
            feats = self.blocks(x)  # (B, d, H', W')
        return feats.permute(0, 2, 3, 1).contiguous()  # (B, H', W', d)

    def downsample_mask(self, col_mask: torch.Tensor) -> torch.Tensor:
        """(B, W) bool column mask (True = real) -> (B, W') bool mask over grid columns."""
        m = col_mask[:, None].float()
        for _, pool_width in self.pool_sizes:
            if not self.conv_padding:
                m = m[:, :, 2:-2]
            m = F.max_pool1d(m, pool_width)
        return m[:, 0] > 0
