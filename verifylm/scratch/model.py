"""A small causal decoder. All tensors use batch-first layout."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRA(nn.Module):
    def __init__(self, linear, rank=4, alpha=8):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Parameter(linear.weight.new_empty(rank, linear.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # Zero B preserves the pretrained function on the first step.
        self.B = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    @torch.no_grad()
    def merged(self):
        layer = copy.deepcopy(self.base)
        layer.weight.add_(self.scale * (self.B @ self.A))
        return layer


def rope(x, offset=0):
    # Rotate adjacent feature pairs by a position-dependent angle.
    t, d = x.shape[-2:]
    freq = 10000 ** (-torch.arange(0, d, 2, device=x.device).float() / d)
    angle = torch.outer(torch.arange(offset, offset + t, device=x.device).float(), freq)
    c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads=4, groups=2):
        super().__init__()
        assert width % (2 * heads) == 0 and heads % groups == 0
        self.d = width // heads
        self.repeat = heads // groups
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, groups * self.d, bias=False)
        self.v = nn.Linear(width, groups * self.d, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, cache=None):
        b, t, w = x.shape

        def split(y):
            return y.reshape(b, t, -1, self.d).transpose(1, 2)

        offset = 0 if not cache else cache["k"].size(-2)
        q = rope(split(self.q(x)), offset)
        k = rope(split(self.k(x)), offset)
        v = split(self.v(x))
        if cache is not None:
            if offset:
                k = torch.cat([cache["k"], k], dim=-2)
                v = torch.cat([cache["v"], v], dim=-2)
            cache.update(k=k, v=v)
        k = k.repeat_interleave(self.repeat, dim=1)
        v = v.repeat_interleave(self.repeat, dim=1)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.d)
        future = torch.ones(t, t + offset, dtype=torch.bool, device=x.device).triu(
            1 + offset
        )
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, t, w))


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(w), nn.RMSNorm(w)
        self.attn = Attention(w)
        self.up = nn.Linear(w, 4 * w, bias=False)
        self.down = nn.Linear(2 * w, w, bias=False)

    def forward(self, x, cache=None):
        x = x + self.attn(self.norm1(x), cache)
        gate, value = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Decoder(nn.Module):
    def __init__(self, vocab=22, width=48, depth=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(depth)))
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens, cache=None):
        x = self.embed(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, None if cache is None else cache.setdefault(i, {}))
        return self.head(self.norm(x))

    @torch.no_grad()
    def generate(self, tokens, steps, temperature=1.0, top_p=0.9):
        if temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Expected temperature > 0 and 0 < top_p <= 1")
        cache = {}
        current = tokens
        for _ in range(steps):
            logits = self(current, cache)[:, -1] / temperature
            probs, order = logits.softmax(-1).sort(descending=True)
            probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
            current = order.gather(1, torch.multinomial(probs, 1))
            tokens = torch.cat([tokens, current], 1)
        return tokens

    def adapt(self, rank=4):
        self.requires_grad_(False)
        for block in self.blocks:
            a = block.attn
            a.q, a.v = LoRA(a.q, rank), LoRA(a.v, rank)
        return self
