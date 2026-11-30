"""Trusted stdlib-only child process for one scripted mock response."""

import json
import sys
from time import sleep


def main() -> None:
    request = json.load(sys.stdin)
    step = request["step"]
    if step.get("requires_previous_status") is not None:
        if not request["history"] or request["history"][-1]["status"] != step["requires_previous_status"]:
            raise ValueError("Script precondition failed")
    if step.get("delay"):
        sleep(step["delay"])
    if step.get("error"):
        raise RuntimeError("Scripted worker error")
    if step.get("malformed"):
        print("not JSON")
        return
    json.dump({key: step[key] for key in ("action", "input_tokens", "output_tokens")}, sys.stdout)


if __name__ == "__main__":
    main()
