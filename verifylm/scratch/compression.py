"""CPU precision study of the scratch verifier, including actual packed 4-bit storage."""

import copy
import io
import json
import time

import torch
from torch import nn
from torch.nn import functional as F

from verifylm.qwen.study import summarize
from verifylm.scratch.model import Decoder
from verifylm.scratch.train import dataset, logits


class Packed4(nn.Module):
    def __init__(self, layer):
        super().__init__()
        assert layer.bias is None and layer.in_features % 2 == 0
        w = layer.weight.detach()
        scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7
        q = (w / scale).round().clamp(-7, 7).to(torch.int16) + 8
        self.register_buffer("scale", scale)
        self.register_buffer("packed", (q[:, ::2] * 16 + q[:, 1::2]).byte())

    def forward(self, x):
        q = torch.stack([self.packed >> 4, self.packed & 15], -1).flatten(1)
        return F.linear(x, (q.float() - 8) * self.scale)


def pack(net):
    for name, layer in net.named_children():
        if isinstance(layer, nn.Linear):
            setattr(net, name, Packed4(layer))
        else:
            pack(layer)
    return net


@torch.no_grad()
def measure(net, x, y):
    stream = io.BytesIO()
    torch.save(net.state_dict(), stream)
    p = logits(net, x).softmax(-1)
    result = summarize(p, y)
    times = []
    for i in range(110):
        start = time.perf_counter_ns()
        logits(net, x[i : i + 1])
        if i >= 10:
            times.append((time.perf_counter_ns() - start) / 1e6)
    t = torch.tensor(times)
    result.update(
        bytes=len(stream.getbuffer()),
        p50_ms=t.median().item(),
        p95_ms=t.quantile(0.95).item(),
    )
    return result


def main():
    torch.set_num_threads(1)
    net = Decoder().eval()
    net.load_state_dict(torch.load("base.pt", map_location="cpu", weights_only=True))
    net.adapt()
    net.load_state_dict(
        {
            **net.state_dict(),
            **torch.load("adapter.pt", map_location="cpu", weights_only=True),
        }
    )
    x, y = dataset(2000, 3, 2, "cpu")
    x, y = x[5250:], y[5250:]
    results = {"adapter": measure(net, x, y)}
    ref = logits(net, x).detach()
    for block in net.blocks:
        block.attn.q = block.attn.q.merged()
        block.attn.v = block.attn.v.merged()
    torch.testing.assert_close(logits(net, x), ref, atol=1e-5, rtol=1e-4)
    results["merged"] = measure(net, x, y)
    results["int8"] = measure(
        torch.ao.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8),
        x,
        y,
    )
    results["packed4"] = measure(pack(copy.deepcopy(net)), x, y)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
