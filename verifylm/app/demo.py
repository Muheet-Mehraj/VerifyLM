"""Local terminal demo that doesn't need a web server."""

import argparse
import json

from verifylm.app.serve import Assistant

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="int8-24")
    parser.add_argument(
        "--context",
        default="The company reported revenue of $12 million in 2023 and $10 million in 2022.",
    )
    parser.add_argument("--question", default="What was revenue in 2023?")
    parser.add_argument("--a", default="$12 million")
    parser.add_argument("--b", default="$10 million")
    parser.add_argument(
        "--mode", choices=["adaptive", "always", "never"], default="adaptive"
    )
    args = vars(parser.parse_args())
    print(json.dumps(Assistant(args.pop("key")).answer(**args), indent=2))
