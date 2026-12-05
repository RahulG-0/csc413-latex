"""Full image-to-LaTeX model.

Ablation switches: `pe` ('1d' | '2d') and `conv_padding` (True | False).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import LatexDecoder
from .encoder import CNNEncoder
from .posenc import make_grid_pe


class ImageToLatex(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pe: str = "2d",
        d_model: int = 256,
        encoder_channels=(64, 128, 256),
        decoder_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        pad_idx: int = 0,
        conv_padding: bool = True,
    ):
        super().__init__()
        if encoder_channels[-1] != d_model:
            raise ValueError("last encoder channel count must equal d_model")
        self.pe_kind = pe
        self.conv_padding = conv_padding
        self.encoder = CNNEncoder(encoder_channels, conv_padding=conv_padding)
        self.grid_pe = make_grid_pe(pe)
        self.decoder = LatexDecoder(
            vocab_size, d_model, decoder_layers, num_heads, ffn_dim, dropout, pad_idx
        )

    @classmethod
    def from_config(
        cls,
        cfg: dict,
        vocab_size: int,
        pad_idx: int = 0,
        pe: str | None = None,
        conv_padding: bool | None = None,
    ):
        m = cfg["model"]
        return cls(
            vocab_size=vocab_size,
            pe=pe or m["pe"],
            d_model=m["d_model"],
            encoder_channels=tuple(m["encoder_channels"]),
            decoder_layers=m["decoder_layers"],
            num_heads=m["num_heads"],
            ffn_dim=m["ffn_dim"],
            dropout=m["dropout"],
            pad_idx=pad_idx,
            conv_padding=m.get("conv_padding", True) if conv_padding is None else conv_padding,
        )

    def encode(self, images: torch.Tensor, col_mask: torch.Tensor | None = None):
        """images (B,1,H,W) -> memory (B, H'*W', d) and key-padding mask (B, H'*W') or None.

        col_mask: (B, W) bool, True for real (non-padded) image columns.
        """
        h, w = images.shape[-2:]
        need = self.encoder.min_input
        if h < need:
            raise ValueError(f"image height {h} is below the encoder minimum {need}")
        if w < need:  # very narrow batch: right-pad with white so the encoder has enough width
            extra = need - w
            images = F.pad(images, (0, extra), value=1.0)
            if col_mask is not None:
                col_mask = F.pad(col_mask, (0, extra), value=False)
        feats = self.encoder(images)  # (B, H', W', d)
        b, gh, gw, d = feats.shape
        valid = None
        if col_mask is not None:
            valid = self.encoder.downsample_mask(col_mask)[:, :gw]  # (B, W')
            valid[:, 0] |= ~valid.any(dim=1)  # never mask every key (very narrow images)
        if self.pe_kind == "1d":
            # Flatten each image by its own grid width, not the padded batch width.
            widths = valid.sum(dim=1) if valid is not None else None
            grid = self.grid_pe(feats, widths)
        else:
            grid = self.grid_pe(feats)
        memory = grid.reshape(b, gh * gw, d)
        if valid is None:
            return memory, None
        key_padding = ~valid[:, None, :].expand(b, gh, gw).reshape(b, gh * gw)
        return memory, key_padding

    def forward(self, images, tokens, col_mask=None):
        """Teacher-forced logits (B, T, vocab) for decoder inputs `tokens`."""
        memory, key_padding = self.encode(images, col_mask)
        return self.decoder(tokens, memory, key_padding)

    @torch.no_grad()
    def greedy_decode(self, images, bos_idx, eos_idx, max_len=300, col_mask=None):
        """Greedy decoding. Returns (B, <=max_len) token ids (without <bos>)."""
        was_training = self.training
        self.eval()
        memory, key_padding = self.encode(images, col_mask)
        b = images.size(0)
        seq = torch.full((b, 1), bos_idx, dtype=torch.long, device=images.device)
        done = torch.zeros(b, dtype=torch.bool, device=images.device)
        for _ in range(max_len):
            logits = self.decoder(seq, memory, key_padding)[:, -1]
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.decoder.pad_idx), nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            done |= nxt == eos_idx
            if done.all():
                break
        self.train(was_training)
        return seq[:, 1:]
