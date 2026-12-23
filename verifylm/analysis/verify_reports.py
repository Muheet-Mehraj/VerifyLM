"""Check frozen report rows against the dataset and recompute online accuracy."""

import json
from pathlib import Path

from verifylm.qwen.evidence import prepare


def check(folder):
    test = prepare(24)["test"]
    for name in ("native", "int8"):
        report = json.loads((folder / f"report-{name}-24.json").read_text())
        for run in report["results"]:
            rows = run["predictions"]
            assert [p["id"] for p in rows] == [r["id"] for r in test]
            assert all(p["truth"] == r["label"] for p, r in zip(rows, test))
            assert sum(p["routed"] for p in rows) == run["online_calls"]
            assert all(
                p["final"] == (p["second"] if p["routed"] else p["initial"])
                for p in rows
            )
            for key, field in [
                ("online", "final"),
                ("always", "second"),
                ("dpo", "initial"),
            ]:
                correct = sum(p[field] == p["truth"] for p in rows)
                assert abs(correct / len(rows) - run["metrics"][key]["acc"]) < 1e-6
        bench = json.loads((folder / f"bench-{name}-24.json").read_text())
        assert len(bench["rows"]) == len(test)
        correct = sum(
            p["choice"] == "ABC"[r["label"]] for p, r in zip(bench["rows"], test)
        )
        calls = sum(p["second_pass"] for p in bench["rows"])
        assert calls == bench["adaptive_calls"]
        print(
            name, correct, "correct out of", len(test), "in", calls + len(test), "calls"
        )


if __name__ == "__main__":
    check(Path("reports"))
