import unittest
from pathlib import Path

import torch
from torch import nn

from verifylm.qwen.evidence import prepare, prompt
from verifylm.qwen.study import dpo, experiment, rank_metrics
from verifylm.scratch.model import Decoder, LoRA


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        torch.set_num_threads(1)

    def test_cache(self):
        net = Decoder().eval()
        x = torch.randint(22, (2, 9))
        cache = {}
        actual = torch.cat([net(v, cache) for v in x.split([4, 3, 2], 1)], 1)
        torch.testing.assert_close(actual, net(x))
        self.assertEqual(cache[0]["k"].shape, (2, 2, 9, 12))
        self.assertEqual(net.generate(x, 3).shape, (2, 12))

    def test_dpo(self):
        ref = torch.randn(2, 3)
        logits = ref.clone().requires_grad_(True)
        loss = dpo(logits, ref, torch.tensor([0, 0]), torch.tensor([1, 1]))
        self.assertAlmostEqual(float(loss.detach()), 0.69314718)
        loss.backward()
        self.assertTrue((logits.grad[:, 0] < 0).all() and (logits.grad[:, 1] > 0).all())

    def test_pair_order(self):
        row = dict(context="X", question="Y", options=["red", "green"])
        self.assertIn("A. green", prompt(row, True))
        self.assertIn("B. green", prompt(row))

    @unittest.skipUnless(Path("runs/dev.json").exists(), "SQuAD cache absent")
    def test_split(self):
        parts = prepare(24)
        for field in ["article", "id", "context"]:
            groups = [{r[field] for r in rows} for rows in parts.values()]
            self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))

    def test_no_test_label_leakage(self):
        d = dict(
            n=6,
            x=torch.randn(24, 2, 3, 12),
            y=torch.arange(24) % 3,
            w=torch.randn(3, 12),
            precision="native",
            ids=list(range(24)),
        )
        a, state = experiment(d, 7)
        d["y"][-6:] = (d["y"][-6:] + 1) % 3
        b, new = experiment(d, 7)
        self.assertEqual(state.pop("precision"), new.pop("precision"))
        torch.testing.assert_close(state, new)
        self.assertEqual(
            [v["final"] for v in a["predictions"]],
            [v["final"] for v in b["predictions"]],
        )
        self.assertEqual(
            rank_metrics(torch.tensor([0.2, 0.2]), torch.tensor([0.0, 1.0]))["auroc"],
            0.5,
        )

    def test_peft(self):
        try:
            from peft.tuners.lora.layer import Linear
        except ModuleNotFoundError as e:
            if e.name == "peft":
                self.skipTest("Install research dependencies")
            raise
        custom = LoRA(nn.Linear(12, 8), 4, 8)
        other = Linear(custom.base, "default", r=4, lora_alpha=8, lora_dropout=0.0)
        with torch.no_grad():
            custom.B.normal_()
            other.lora_A["default"].weight.copy_(custom.A)
            other.lora_B["default"].weight.copy_(custom.B)
        x = torch.randn(5, 12)
        torch.testing.assert_close(custom(x), other(x))

    def test_attention_training(self):
        try:
            from transformers import Qwen2Config, Qwen2Model

            from verifylm.qwen.attention_fit import attach, score
        except ModuleNotFoundError as e:
            if e.name in {"transformers", "peft"}:
                self.skipTest("Install research dependencies")
            raise
        net = Qwen2Model(
            Qwen2Config(
                vocab_size=30,
                hidden_size=16,
                intermediate_size=24,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
            )
        )
        x = dict(input_ids=torch.randint(30, (2, 6)))
        w = torch.randn(3, 16)
        ref = score(net, w, x)
        m = attach(net, 4, ["q_proj", "v_proj"])
        torch.testing.assert_close(ref, score(m, w, x))
        score(m, w, x).sum().backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
        )

    def test_packed_weights(self):
        from verifylm.scratch.compression import Packed4

        layer = nn.Linear(16, 8, bias=False)
        packed = Packed4(layer)
        self.assertEqual(packed.packed.numel(), 64)
        self.assertTrue(
            (
                (packed(torch.eye(16)) - layer(torch.eye(16))).abs()
                <= packed.scale.T / 2 + 1e-6
            ).all()
        )

    def test_online_call_count(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        try:
            from verifylm.app.serve import Assistant
        except ModuleNotFoundError as e:
            if e.name == "transformers":
                self.skipTest("Install research dependencies")
            raise
        app = Assistant.__new__(Assistant)
        app.tok = SimpleNamespace(encode=lambda x: [1])
        app.net = None
        app.policy = dict(
            w=torch.ones(4), b=0.0, threshold=0.0, heads=torch.zeros(5, 3, 4)
        )
        app.policy["heads"][:, 0] = 1.0
        with patch(
            "verifylm.app.serve.features", return_value=torch.ones(1, 3, 4)
        ) as f:
            self.assertEqual(
                app.answer("X", "Y", "red", "blue", "never")["answer"], "red"
            )
            self.assertEqual(f.call_count, 1)
            self.assertEqual(app.answer("X", "Y", "red", "blue")["answer"], "blue")
            self.assertEqual(f.call_count, 3)

    def test_precision_identity(self):
        from verifylm.analysis.transfer import compare

        d = dict(
            n=8,
            x=torch.randn(32, 2, 3, 12),
            y=torch.arange(32) % 3,
            w=torch.randn(3, 12),
            precision="native",
            ids=list(range(32)),
            digest="synthetic",
        )
        for row in compare(d, d):
            self.assertEqual(row["native"]["confusion"], row["transfer"]["confusion"])
            self.assertEqual(row["frozen_probe"], row["refit_probe"])

    def test_crossfit(self):
        from verifylm.analysis.sensitivity import crossfit

        x = torch.eye(4)
        err = torch.tensor([0.0, 0.0, 1.0, 1.0])
        groups = torch.tensor([0, 0, 1, 1])
        self.assertEqual(float(crossfit(x, err, groups)), 0.0)
        with self.assertRaises(ValueError):
            crossfit(x, err, groups * 0)
