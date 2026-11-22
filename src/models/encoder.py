"""CNN encoder: image (B, 1, H, W) -> feature grid (B, H/8, W/8, d)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Two 3x3 conv layers with BatchNorm + ReLU, a 1x1 skip, then 2x2 max-pool."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + self.skip(x))
        return self.pool(out)


class CNNEncoder(nn.Module):
    def __init__(self, channels=(64, 128, 256), in_channels: int = 1):
        super().__init__()
        chans = [in_channels, *channels]
        self.blocks = nn.Sequential(
            *[ResBlock(chans[i], chans[i + 1]) for i in range(len(channels))]
        )
        self.out_dim = channels[-1]
        self.stride = 2 ** len(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.blocks(x)  # (B, d, H', W')
        return feats.permute(0, 2, 3, 1).contiguous()  # (B, H', W', d)
