"""CNN encoder: image (B, 1, H, W) -> feature grid (B, H', W', d).

conv_padding=True  : 3x3 convs use padding=1, so each block only halves the map (H/8 x W/8).
conv_padding=False : 3x3 convs are "valid" (no padding); each conv trims 1 px per side, so
                     the grid is smaller (e.g. 64x256 -> 4x28) and border context is lost.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Two 3x3 conv layers with BatchNorm + ReLU, a 1x1 skip, then 2x2 max-pool."""

    def __init__(self, in_ch: int, out_ch: int, padding: bool = True, pool_size: tuple[int, int] = (2, 2)):
        super().__init__()
        pad = 1 if padding else 0
        self.padding = padding
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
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
    def __init__(self, channels=(64, 128, 256), in_channels: int = 1, conv_padding: bool = True, pool_sizes: tuple[tuple[int, int], ...] | None = None, ):
        super().__init__()
        self.conv_padding = conv_padding
        if pool_sizes is None:
            pool_sizes = ((2, 2),) * len(channels)
        chans = [in_channels, *channels]
        self.blocks = nn.Sequential(
            *[ResBlock(chans[i], chans[i + 1], conv_padding, pool_sizes[i]) for i in range(len(channels))]
        )
        self.out_dim = channels[-1]
        need_h, need_w = 1, 1
        for ph, pw in reversed(pool_sizes):
            need_h = ph * need_h + (0 if conv_padding else 4)
            need_w = pw * need_w + (0 if conv_padding else 4)
        self.min_input = max(need_h, need_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.blocks(x)  # (B, d, H', W')
        return feats.permute(0, 2, 3, 1).contiguous()  # (B, H', W', d)

    def downsample_mask(self, col_mask: torch.Tensor) -> torch.Tensor:
        """(B, W) bool column mask (True = real) -> (B, W') bool mask over grid columns."""
        m = col_mask[:, None].float()
        for _ in self.blocks:
            if not self.conv_padding:
                m = m[:, :, 2:-2]
            m = F.max_pool1d(m, 2)
        return m[:, 0] > 0
