"""A structured control tests if an explicit key-value inductive bias helps."""

import math

import torch
from torch import nn

from verifylm.scratch.train import dataset


class Memory(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.key = nn.Embedding(8, width)
        self.value = nn.Embedding(8, width)
        self.null = nn.Parameter(torch.zeros(1))
        self.classifier = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 3))

    def forward(self, x):
        keys = self.key(x[:, :-4:2])
        values = self.value(x[:, 1:-4:2] - 8)
        q = self.key(x[:, -3])
        proposed = self.value(x[:, -2] - 8)
        scores = (keys * q[:, None]).sum(-1) / math.sqrt(keys.shape[-1])
        attention = torch.cat([scores, self.null.expand(len(x), 1)], 1).softmax(-1)
        recalled = (attention[:, :-1, None] * values).sum(1)
        match = (recalled * proposed).mean(1)
        return self.classifier(torch.stack([attention[:, -1], match], 1))


def main():
    torch.set_num_threads(1)
    # Generate a longer stream so all original 2000 documents are excluded from fresh evaluation.
    x, y = dataset(3000, 3, 2, "cpu")
    for seed in [7, 19, 42]:
        torch.manual_seed(seed)
        model = Memory()
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        for _ in range(600):
            i = torch.randint(4500, (64,))
            loss = nn.functional.cross_entropy(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for name, s in [
                ("validation", slice(4500, 5250)),
                ("fresh", slice(6000, None)),
            ]:
                right = model(x[s]).argmax(1) == y[s]
                print(
                    seed,
                    name,
                    "accuracy",
                    round(float(right.float().mean()), 4),
                    "paired",
                    int(right.view(-1, 3)[:, :2].all(1).sum()),
                    "of",
                    len(right) // 3,
                )


if __name__ == "__main__":
    main()
