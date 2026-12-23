"""Article-disjoint pilot on the public SQuAD 2.0 development set."""

import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SHA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
UNKNOWN = "Insufficient evidence"


def normalize(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def prepare(n=48):
    if n < 3:
        raise ValueError("Use at least three questions per split")
    path = Path("runs/dev.json")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(URL, timeout=90).read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected dataset digest")
    articles = json.loads(path.read_bytes())["data"]
    rng = random.Random(505)
    rng.shuffle(articles)
    seen = set()
    splits = {}
    for split, group, count in [
        ("train", articles[:-24], 2 * n),
        ("validation", articles[-24:-12], n),
        ("test", articles[-12:], n),
    ]:
        pools = [[], []]
        for article in group:
            for p in article["paragraphs"]:
                passage = p["context"]
                if len(passage.split()) > 145 or normalize(passage) in seen:
                    continue
                seen.add(normalize(passage))
                qs = p["qas"]
                rng.shuffle(qs)
                for missing in [False, True]:
                    for q in qs:
                        if q["is_impossible"] != missing:
                            continue
                        answers = [a["text"] for a in q["answers"]]
                        pool = [
                            other["answers"][0]["text"]
                            for other in qs
                            if other["answers"] and other != q
                        ]
                        pool = [
                            v
                            for v in pool
                            if len(v) < 55
                            and normalize(v)
                            and all(
                                normalize(v) not in normalize(a)
                                and normalize(a) not in normalize(v)
                                for a in answers
                            )
                        ]
                        if not pool or (answers and len(answers[0]) >= 55):
                            continue
                        options = [rng.choice(pool)]
                        if missing:
                            distractors = [
                                v for v in pool if normalize(v) != normalize(options[0])
                            ]
                            if not distractors:
                                continue
                            options.append(rng.choice(distractors))
                        else:
                            options.append(answers[0])
                        rng.shuffle(options)
                        label = 2 if missing else options.index(answers[0])
                        pools[int(missing)].append(
                            dict(
                                article=article["title"],
                                id=q["id"],
                                context=passage,
                                question=q["question"],
                                options=options,
                                label=label,
                            )
                        )
                        break
        for pool in pools:
            rng.shuffle(pool)
        batch = pools[0][: count - count // 3] + pools[1][: count // 3]
        if len(batch) != count:
            raise ValueError(f"Reduce --n, insufficient examples in {split}")
        rng.shuffle(batch)
        splits[split] = batch
    return splits


def prompt(row, check=False):
    a, b = row["options"][:: (-1 if check else 1)]
    task = (
        "Check both answers against the passage."
        if check
        else "Answer from the passage."
    )
    return f"{task} Reply A, B or C only.\n{row['context']}\n{row['question']}\nA. {a}\nB. {b}\nC. {UNKNOWN}\nAnswer:"
