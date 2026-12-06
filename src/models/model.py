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
        pool_sizes: tuple[tuple[int, int], ...] | None = None,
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
        self.encoder = CNNEncoder(encoder_channels, conv_padding=conv_padding, pool_sizes=pool_sizes)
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
        raw_pools = m.get("pool_sizes")
        pool_sizes = tuple(tuple(p) for p in raw_pools) if raw_pools is not None else None
        return cls(
            vocab_size=vocab_size,
            pe=pe or m["pe"],
            d_model=m["d_model"],
            encoder_channels=tuple(m["encoder_channels"]),
            pool_sizes=pool_sizes,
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
        grid = self.grid_pe(self.encoder(images))  # (B, H', W', d)
        b, gh, gw, d = grid.shape
        memory = grid.reshape(b, gh * gw, d)
        if col_mask is None:
            return memory, None
        valid = self.encoder.downsample_mask(col_mask)[:, :gw]  # (B, W')
        valid[:, 0] |= ~valid.any(dim=1)  # never mask every key (very narrow images)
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

    @torch.no_grad()
    def beam_decode(self, images, bos_idx, eos_idx, beam_width=4, max_len=300, length_penalty=0.6, col_mask=None):
        """Beam search decoding. Returns (B, <=max_len) best token ids (without <bos>)."""
        was_training = self.training
        self.eval()
        device = images.device
        pad_id = self.decoder.pad_idx
        memory, key_padding = self.encode(images, col_mask)

        results = []
        for i in range(images.size(0)):
            beams = [(0.0, [bos_idx])]
            finished = []

            for _ in range(max_len):
                beam_seqs = []
                for b in beams:
                    beam_seqs.append(b[1])
                seq_tensor = torch.tensor(beam_seqs, dtype=torch.long, device=device)

                mem_i = memory[i : i + 1].expand(len(beams), -1, -1)
                if key_padding is not None:
                    kp_i = key_padding[i : i + 1].expand(len(beams), -1)
                else:
                    kp_i = None

                logits = self.decoder(seq_tensor, mem_i, kp_i)[:, -1]
                log_probabilities = F.log_softmax(logits, dim=-1)

                candidates = []
                for beam_id, (score, tokens) in enumerate(beams):
                    top_probabilities, top_tokens = log_probabilities[beam_id].topk(beam_width)
                    for probability, token in zip(top_probabilities.tolist(), top_tokens.tolist()):
                        candidates.append((score + probability, tokens + [token]))

                candidates.sort(key=lambda x: x[0], reverse=True)
                beams = []
                for score, tokens in candidates[:beam_width]:
                    if tokens[-1] == eos_idx:
                        seq_no_special = tokens[1:-1]
                        seq_len = max(len(seq_no_special), 1)
                        norm_score = score / (seq_len ** length_penalty)
                        finished.append((norm_score, seq_no_special))
                    else:
                        beams.append((score, tokens))

                if not beams or len(finished) >= beam_width:
                    break

            if finished:
                best_pair = max(finished, key=lambda x: x[0])
                best_tokens = best_pair[1]
            else:
                best_tokens = beams[0][1][1:]

            results.append(torch.tensor(best_tokens, dtype=torch.long, device=device))

        self.train(was_training)

        max_out = 1
        for r in results:
            if r.size(0) > max_out:
                max_out = r.size(0)

        out = torch.full((images.size(0), max_out), pad_id, dtype=torch.long, device=device)
        for i, r in enumerate(results):
            out[i, : r.size(0)] = r
        return out