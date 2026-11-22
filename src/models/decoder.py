"""Transformer decoder over LaTeX tokens with cross-attention to the image memory."""
import math

import torch
import torch.nn as nn

from .posenc import sinusoidal


class LatexDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.layers = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        tokens: torch.Tensor,  # (B, T) token ids (teacher-forced inputs)
        memory: torch.Tensor,  # (B, S, d) flattened image memory
        memory_key_padding_mask: torch.Tensor | None = None,  # (B, S), True = ignore
    ) -> torch.Tensor:
        b, t = tokens.shape
        x = self.embed(tokens) * math.sqrt(self.d_model)
        x = x + sinusoidal(torch.arange(t, device=tokens.device), self.d_model)  # 1D token PE
        x = self.dropout(x)
        causal = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        h = self.layers(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=(tokens == self.pad_idx),
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.out(h)  # (B, T, vocab)
