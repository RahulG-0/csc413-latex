"""Full image-to-LaTeX model. `pe` ('1d' | '2d') is the only ablated variable."""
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
    ):
        super().__init__()
        if encoder_channels[-1] != d_model:
            raise ValueError("last encoder channel count must equal d_model")
        self.pe_kind = pe
        self.encoder = CNNEncoder(encoder_channels)
        self.grid_pe = make_grid_pe(pe)
        self.decoder = LatexDecoder(
            vocab_size, d_model, decoder_layers, num_heads, ffn_dim, dropout, pad_idx
        )

    @classmethod
    def from_config(cls, cfg: dict, vocab_size: int, pad_idx: int = 0, pe: str | None = None):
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
        )

    def encode(self, images: torch.Tensor, col_mask: torch.Tensor | None = None):
        """images (B,1,H,W) -> memory (B, H'*W', d) and key-padding mask (B, H'*W') or None.

        col_mask: (B, W) bool, True for real (non-padded) image columns.
        """
        grid = self.grid_pe(self.encoder(images))  # (B, H', W', d)
        b, h, w, d = grid.shape
        memory = grid.reshape(b, h * w, d)
        if col_mask is None:
            return memory, None
        valid = F.max_pool1d(col_mask[:, None].float(), self.encoder.stride)[:, 0] > 0  # (B, W')
        valid = valid[:, :w]
        key_padding = ~valid[:, None, :].expand(b, h, w).reshape(b, h * w)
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
