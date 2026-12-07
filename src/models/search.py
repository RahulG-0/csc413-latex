"""Batched inference with decoder key/value caches."""
import math

import torch
from torch.nn import functional as F

from .posenc import sinusoidal


class DecoderCache:
    def __init__(self, decoder, memory, padding, beams, max_len):
        self.decoder = decoder
        self.beams = beams
        self.batch, _, self.dim = memory.shape
        self.heads = decoder.layers.layers[0].self_attn.num_heads
        self.head_dim = self.dim // self.heads
        self.source_valid = None if padding is None else (~padding)[:, None, None, :]
        self.positions = sinusoidal(torch.arange(max_len, device=memory.device), self.dim)
        self.valid = torch.empty(self.batch * beams, 1, 1, max_len, device=memory.device, dtype=torch.bool)
        shape = (self.batch * beams, self.heads, max_len, self.head_dim)
        self.layers = []
        for block in decoder.layers.layers:
            attn = block.multihead_attn
            key, value = F.linear(memory, attn.in_proj_weight[self.dim:], attn.in_proj_bias[self.dim:]).chunk(2, -1)
            self.layers.append((block, self.split(key), self.split(value),
                                memory.new_empty(shape), memory.new_empty(shape)))

    def split(self, tensor):
        return tensor.reshape(tensor.size(0), -1, self.heads, self.head_dim).transpose(1, 2)

    def step(self, token, position):
        token = token.reshape(-1, 1)
        self.valid[..., position] = (token != self.decoder.pad_idx)[:, :, None]
        x = self.decoder.embed(token) * math.sqrt(self.dim) + self.positions[position]
        end = position + 1
        for block, cross_key, cross_value, self_key, self_value in self.layers:
            attn = block.self_attn
            q, k, v = map(self.split, F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1))
            self_key[:, :, position:end].copy_(k)
            self_value[:, :, position:end].copy_(v)
            context = F.scaled_dot_product_attention(
                q, self_key[:, :, :end], self_value[:, :, :end], self.valid[..., :end])
            x = block.norm1(x + attn.out_proj(context.reshape(-1, 1, self.dim)))
            attn = block.multihead_attn
            q = self.split(F.linear(x.reshape(self.batch, self.beams, self.dim),
                                    attn.in_proj_weight[:self.dim], attn.in_proj_bias[:self.dim]))
            context = F.scaled_dot_product_attention(q, cross_key, cross_value, self.source_valid)
            context = context.transpose(1, 2).reshape(-1, 1, self.dim)
            x = block.norm2(x + attn.out_proj(context))
            x = block.norm3(x + block.linear2(block.activation(block.linear1(x))))
        return self.decoder.out(x).reshape(self.batch, self.beams, -1)

    def reorder(self, parents, end):
        sources = (parents + torch.arange(self.batch, device=parents.device)[:, None] * self.beams).flatten()
        self.valid[..., :end] = self.valid[..., :end].index_select(0, sources)
        for _, _, _, key, value in self.layers:
            key[:, :, :end] = key[:, :, :end].index_select(0, sources)
            value[:, :, :end] = value[:, :, :end].index_select(0, sources)


def cached_search(decoder, memory, padding, bos, eos, max_len, beam_width, length_penalty):
    b = len(memory)
    pad = decoder.pad_idx
    token = torch.full((b, beam_width), bos, dtype=torch.long, device=memory.device)
    sequences = token.new_full((b, beam_width, max_len), pad)
    if max_len == 0:
        return sequences[:, 0]
    cache = DecoderCache(decoder, memory, padding, beam_width, max_len)
    if beam_width == 1:
        done = torch.zeros_like(token, dtype=torch.bool)
        for t in range(max_len):
            token = torch.where(done, pad, cache.step(token, t).argmax(-1))
            sequences[..., t] = token
            done |= token == eos
            if done.all():
                break
        return sequences[:, 0, :t+1]

    # Preserve the branch's search: prune by raw score and rank completed sequences
    # by length-normalized score. Finished hypotheses do not consume future slots.
    scores = memory.new_full((b, beam_width), -torch.inf, dtype=torch.float32)
    scores[:, 0] = 0
    best_score = scores[:, 1].clone()
    finished = torch.zeros(b, dtype=torch.long, device=memory.device)
    best = sequences[:, 0].clone()
    rows = torch.arange(b, device=memory.device)
    for t in range(max_len):
        logits = cache.step(token, t)
        log_probs = logits.float().log_softmax(-1)
        vocab = log_probs.shape[-1]
        candidates = scores[..., None] + log_probs
        raw, ids = candidates.flatten(1).topk(beam_width)
        parents, token = ids // vocab, ids % vocab
        sequences = sequences.gather(1, parents[..., None].expand_as(sequences))
        sequences[..., t] = token
        newly_finished = (token == eos) & raw.isfinite()
        normalized = (raw / (t + 1)**length_penalty).masked_fill(~newly_finished, -torch.inf)
        step_best, index = normalized.max(1)
        best = torch.where((step_best > best_score)[:, None], sequences[rows, index], best)
        best_score = torch.maximum(best_score, step_best)
        finished += newly_finished.sum(1)
        scores = raw.masked_fill(newly_finished | (finished >= beam_width)[:, None], -torch.inf)
        if not scores.isfinite().any():
            break
        cache.reorder(parents, t+1)
    return torch.where(best_score.isfinite()[:, None], best, sequences[:, 0])[:, :t+1]
