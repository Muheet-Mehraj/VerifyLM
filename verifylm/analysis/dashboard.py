"""Build a self-contained browser report. No remote scripts or API calls."""

import json
from pathlib import Path

from verifylm.qwen.evidence import prepare


def build(folder=Path("reports")):
    files = sorted(folder.glob("report-*-24.json"))
    payload = {
        json.loads(p.read_text())["precision"]: json.loads(p.read_text())["results"]
        for p in files
    }
    rows = prepare(24)["test"]
    assert all(
        [r["id"] for r in rows] == [v["id"] for v in results[0]["predictions"]]
        for results in payload.values()
    )
    source = Path(__file__).with_name("dashboard.template").read_text()
    data = json.dumps([rows, payload]).replace("<", r"\u003c")
    (folder / "dashboard.html").write_text(source.replace("DATA_HERE", data))


if __name__ == "__main__":
    build()
