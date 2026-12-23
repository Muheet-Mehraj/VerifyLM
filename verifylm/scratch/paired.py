"""Diagnose value binding on the original validation split."""

import copy

import torch

from verifylm.scratch.model import Decoder
from verifylm.scratch.train import dataset, fit, logits


def main():
    torch.set_num_threads(2)
    x, y = dataset(2000, 3, 2, "cpu")
    base = Decoder()
    base.load_state_dict(torch.load("base.pt", weights_only=True, map_location="cpu"))
    for name in ["full", "lora"]:
        m = copy.deepcopy(base)
        torch.manual_seed(7)
        if name == "lora":
            m.adapt()
        torch.manual_seed(7)
        fit(m, (x[:4500], y[:4500]), 600, 0.005 if name == "lora" else 0.003)
        with torch.no_grad():
            right = logits(m, x[4500:5250]).argmax(1) == y[4500:5250]
            print(
                name,
                "accuracy",
                right.float().mean().item(),
                "paired",
                right.view(-1, 3)[:, :2].all(1).sum().item(),
                flush=True,
            )


if __name__ == "__main__":
    main()
