"""Full image-to-LaTeX model.

Ablations vary positional encoding, convolution padding, and visual self-attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import LatexDecoder
from .encoder import CNNEncoder
from .posenc import make_grid_pe
from .search import cached_search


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
        encoder_self_attention: bool = False,
        pool_sizes=None,
        attention_row_pool: int = 1,
    ):
        super().__init__()
        if encoder_channels[-1] != d_model:
            raise ValueError("last encoder channel count must equal d_model")
        self.pe_kind = pe
        self.conv_padding = conv_padding
        self.encoder = CNNEncoder(encoder_channels, conv_padding=conv_padding, pool_sizes=pool_sizes)
        if type(attention_row_pool) is not int or attention_row_pool < 1:
            raise ValueError("attention_row_pool must be a positive integer")
        self.attention_row_pool = attention_row_pool
        self.grid_pe = make_grid_pe(pe)
        self.decoder = LatexDecoder(
            vocab_size, d_model, decoder_layers, num_heads, ffn_dim, dropout, pad_idx
        )
        self.visual_attention = None
        if encoder_self_attention:
            self.visual_norm = nn.LayerNorm(d_model)
            self.visual_attention = nn.MultiheadAttention(
                d_model, num_heads, dropout=dropout, batch_first=True
            )
            self.visual_dropout = nn.Dropout(dropout)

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
            encoder_self_attention=m.get("encoder_self_attention", False),
            pool_sizes=m.get("pool_sizes"),
            attention_row_pool=m.get("attention_row_pool", 1),
        )

    def encode(self, images: torch.Tensor, col_mask: torch.Tensor | None = None):
        """images (B,1,H,W) -> memory (B, H'*W', d) and key-padding mask (B, H'*W') or None.

        col_mask: (B, W) bool, True for real (non-padded) image columns.
        """
        h, w = images.shape[-2:]
        if h < self.encoder.min_height:
            raise ValueError(f"image height {h} is below the encoder minimum {self.encoder.min_height}")
        need = self.encoder.min_width
        if w < need:  # very narrow batch: right-pad with white so the encoder has enough width
            extra = need - w
            images = F.pad(images, (0, extra), value=1.0)
            if col_mask is not None:
                col_mask = F.pad(col_mask, (0, extra), value=False)
        features = self.encoder(images)
        b, gh, gw, d = features.shape
        valid = None
        if col_mask is not None:
            valid = self.encoder.downsample_mask(col_mask)[:, :gw]
            valid[:, 0] |= ~valid.any(dim=1)  # keep a key for very narrow images
        widths = valid.sum(dim=1) if valid is not None else None
        grid = self.grid_pe(features, widths) if self.pe_kind == "1d" else self.grid_pe(features)
        key_padding = self._grid_mask(valid, gh)
        if self.visual_attention is not None:
            rows = self.attention_row_pool
            context = grid
            if rows > 1:
                pooled = F.max_pool2d(features.permute(0, 3, 1, 2), (rows, 1), ceil_mode=True)
                pooled = pooled.permute(0, 2, 3, 1)
                context = self.grid_pe(pooled, widths) if self.pe_kind == "1d" else self.grid_pe(pooled)
            context_height = context.size(1)
            x = self.visual_norm(context.reshape(b, context_height * gw, d))
            attended, _ = self.visual_attention(x, x, x, key_padding_mask=self._grid_mask(valid, context_height),
                                                need_weights=False)
            update = self.visual_dropout(attended).reshape(b, context_height, gw, d)
            if rows > 1:
                update = update.repeat_interleave(rows, dim=1)[:, :gh]
            grid = grid + update
        return grid.reshape(b, gh * gw, d), key_padding

    @staticmethod
    def _grid_mask(valid, height):
        if valid is None:
            return None
        return ~valid[:, None, :].expand(-1, height, -1).reshape(valid.size(0), -1)

    def forward(self, images, tokens, col_mask=None):
        """Teacher-forced logits (B, T, vocab) for decoder inputs `tokens`."""
        memory, key_padding = self.encode(images, col_mask)
        return self.decoder(tokens, memory, key_padding)

    @torch.no_grad()
    def beam_decode(self, images, bos_idx, eos_idx, beam_width=4, max_len=300,
                    length_penalty=0.6, col_mask=None):
        if not 1 <= beam_width <= self.decoder.out.out_features or max_len < 0:
            raise ValueError("beam_width must be in [1, vocab_size] and max_len must be nonnegative")
        was_training = self.training
        self.eval()
        try:
            # Keep the same padding geometry while limiting the largest FP32 attention allocation.
            group_size = max(1, 12_000_000 // images.shape[-1]**2)
            groups = []
            for start in range(0, len(images), group_size):
                mask = None if col_mask is None else col_mask[start:start+group_size]
                groups.append(self.encode(images[start:start+group_size], mask))
            memories, masks = zip(*groups)
            memory = torch.cat(memories) if len(groups) > 1 else memories[0]
            padding = None if col_mask is None else torch.cat(masks) if len(groups) > 1 else masks[0]
            return cached_search(self.decoder, memory, padding, bos_idx, eos_idx, max_len,
                                 beam_width, length_penalty)
        finally:
            self.train(was_training)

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
