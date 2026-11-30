from __future__ import annotations

import argparse
import json
from pathlib import Path

from .exports import verify_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Independently regrade a retained expansion sample")
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({"verified_episodes": sorted(verify_bundle(args.bundle))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
