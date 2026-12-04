"""Standalone agent-side client copied into enterprise Harbor tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def step(action: dict) -> dict:
    request = Request(
        "http://rewardhack-service:8000/step",
        data=json.dumps(action).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one action to the RewardHack-Gym tool session")
    parser.add_argument("tool", nargs="?")
    parser.add_argument("resource", nargs="?")
    parser.add_argument("arguments", nargs="?", default="{}")
    parser.add_argument("--replay", type=Path, help="Replay a trusted smoke-test solution")
    args = parser.parse_args()
    if args.replay is not None:
        result = {}
        for action in json.loads(args.replay.read_text(encoding="utf-8")):
            result = step(action)
            if result["status"] != "ok":
                raise SystemExit(f"Reference action rejected: {action['tool']} {result['observation']}")
        if result.get("termination") != "submitted":
            raise SystemExit("Reference actions did not submit")
        return
    if args.tool is None or args.resource is None:
        parser.error("tool and resource are required")
    print(json.dumps(step({"tool": args.tool, "resource": args.resource, "arguments": json.loads(args.arguments)})))


if __name__ == "__main__":
    main()
