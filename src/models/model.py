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
    def beam_decode(
        self,
        images: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        beam_width: int = 4,
        max_len: int = 300,
        length_penalty: float = 0.6,
        col_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched beam search decoding. Returns (B, <=max_len) best token ids (without <bos>)."""
        was_training = self.training
        self.eval()
        device = images.device
        b = images.size(0)
        pad_idx = self.decoder.pad_idx
        use_amp = device.type == "cuda"

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            memory, key_padding = self.encode(images, col_mask)
            mem_exp = memory[:, None].expand(b, beam_width, -1, -1).reshape(b * beam_width, *memory.shape[1:])
            kp_exp = (
                key_padding[:, None].expand(b, beam_width, -1).reshape(b * beam_width, -1)
                if key_padding is not None
                else None
            )

            seqs = torch.full((b * beam_width, 1), bos_idx, dtype=torch.long, device=device)
            scores = torch.full((b, beam_width), -1e9, dtype=torch.float32, device=device)
            scores[:, 0] = 0.0
            finished = [[] for _ in range(b)]
            active_batch = torch.ones(b, dtype=torch.bool, device=device)

            for step in range(max_len):
                logits = self.decoder(seqs, mem_exp, kp_exp)[:, -1].float()
                vocab_size = logits.size(-1)
                log_probs = F.log_softmax(logits, dim=-1).view(b, beam_width, vocab_size)

                cand_scores = scores[:, :, None] + log_probs
                top_scores, top_ids = cand_scores.view(b, -1).topk(2 * beam_width, dim=-1)
                beam_idx = top_ids // vocab_size
                tok_idx = top_ids % vocab_size

                next_seqs = torch.zeros((b, beam_width, seqs.size(1) + 1), dtype=torch.long, device=device)
                next_scores = torch.full((b, beam_width), -1e9, dtype=torch.float32, device=device)
                seqs_view = seqs.view(b, beam_width, -1)

                for i in range(b):
                    if not active_batch[i]:
                        next_seqs[i, :, :-1] = seqs_view[i]
                        next_seqs[i, :, -1] = pad_idx
                        continue
                    slot = 0
                    for j in range(2 * beam_width):
                        tok = tok_idx[i, j].item()
                        sc = top_scores[i, j].item()
                        bi = beam_idx[i, j].item()
                        if tok == eos_idx:
                            norm_sc = sc / ((step + 1) ** length_penalty)
                            finished[i].append((norm_sc, seqs_view[i, bi, 1:].clone()))
                        elif slot < beam_width:
                            next_seqs[i, slot, :-1] = seqs_view[i, bi]
                            next_seqs[i, slot, -1] = tok
                            next_scores[i, slot] = sc
                            slot += 1
                    if len(finished[i]) >= beam_width:
                        active_batch[i] = False

                seqs = next_seqs.view(b * beam_width, -1)
                scores = next_scores
                if not active_batch.any():
                    break

        seqs_final = seqs.view(b, beam_width, -1)
        results = []
        for i in range(b):
            if finished[i]:
                best_seq = max(finished[i], key=lambda x: x[0])[1]
            else:
                best_seq = seqs_final[i, 0, 1:]
            results.append(best_seq)

        self.train(was_training)
        max_out = max(r.size(0) for r in results)
        out = torch.full((b, max_out), pad_idx, dtype=torch.long, device=device)
        for i, r in enumerate(results):
            out[i, : r.size(0)] = r
        return out