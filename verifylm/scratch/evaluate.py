"""Evaluate the saved adapter on document-disjoint triples."""

import torch

from verifylm.scratch.model import Decoder
from verifylm.scratch.train import dataset, logits


def metrics(pred, labels):
    matrix = torch.bincount(3 * labels + pred, minlength=9).reshape(3, 3)
    tp = matrix.diag()
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return matrix, float(tp.sum() / matrix.sum()), float(f1.mean())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model = Decoder()
    model.load_state_dict(torch.load("base.pt", weights_only=True, map_location="cpu"))
    model.eval()
    x, y = dataset(2000, 3, 2, "cpu")
    x, y = x[5250:], y[5250:]

    def report(name, pred):
        matrix, accuracy, macro = metrics(pred, y)
        print(f"{name} | accuracy {accuracy:.4f} | macro-F1 {macro:.4f}")
        print(matrix.tolist())

    # Shortcut control checks only whether the claim entity occurs.
    present = (x[:, :6:2] == x[:, 7:8]).any(dim=1)
    report("Entity presence", (~present).long() * 2)
    report("Base", logits(model, x).argmax(1))
    model.adapt()
    adapter = torch.load("adapter.pt", weights_only=True, map_location="cpu")
    if set(adapter) != {k for k, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Unexpected or missing adapter parameters")
    model.load_state_dict({**model.state_dict(), **adapter})
    pred = logits(model, x).argmax(1)
    report("LoRA", pred)
    pairs = pred.reshape(-1, 3)
    correct = (pairs[:, 0] == 0) & (pairs[:, 1] == 1)
    print(f"Both supported and contradicted correct: {correct.sum()}/{len(pairs)}")


if __name__ == "__main__":
    main()
