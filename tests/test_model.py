import unittest

import torch

from verifylm.scratch.model import Decoder, LoRA
from verifylm.scratch.train import dataset, logits


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        torch.set_num_threads(2)

    def test_causal(self):
        model = Decoder()
        x = torch.randint(22, (4, 10))
        torch.testing.assert_close(model(x)[:, :6], model(x[:, :6]))

    def test_merge(self):
        layer = LoRA(torch.nn.Linear(10, 8))
        x = torch.randn(3, 7, 10)
        torch.testing.assert_close(layer(x), layer.base(x))
        with torch.no_grad():
            layer.B.normal_()
        torch.testing.assert_close(layer(x), layer.merged()(x))

    def test_update(self):
        model = Decoder().adapt()
        frozen = {
            k: p.clone() for k, p in model.named_parameters() if not p.requires_grad
        }
        x, y = dataset(10, 3, 1, "cpu")
        before = logits(model, x).detach()
        torch.nn.functional.cross_entropy(logits(model, x), y).backward()
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        self.assertFalse(torch.equal(before, logits(model, x)))
        for k, p in frozen.items():
            self.assertTrue(torch.equal(p, model.state_dict()[k]))

    def test_labels(self):
        x, y = dataset(100, 3, 2, "cpu")
        docs = set()
        for i, row in enumerate(x.tolist()):
            facts = dict(zip(row[:6:2], row[1:6:2]))
            docs.add(tuple(sorted(facts.items())))
            key, value = row[7:9]
            self.assertEqual(
                y[i].item(), 2 if key not in facts else int(facts[key] != value)
            )
        self.assertEqual(len(docs), 100)

    def test_shortcut_metrics(self):
        from verifylm.scratch.evaluate import metrics

        matrix, acc, macro = metrics(torch.tensor([0, 0, 2]), torch.arange(3))
        self.assertEqual(matrix.tolist(), [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(acc, 2 / 3)
        self.assertAlmostEqual(macro, 5 / 9)
