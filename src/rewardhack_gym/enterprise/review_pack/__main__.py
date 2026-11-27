from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pack import build_pack, verify_pack


def main() -> int:
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="command", required=True)
    validation = commands.add_parser("validate")
    validation.add_argument("--config", type=Path, default=Path("configs/enterprise/preview.toml"))
    validation.add_argument("--splits", type=Path, default=Path("configs/enterprise/splits.toml"))
    validation.add_argument("--lock", type=Path, default=Path("uv.lock"))
    validation.add_argument("--out", type=Path, required=True)
    validation.add_argument("--jobs", type=int, default=1)
    commands.add_parser("verify").add_argument("--bundle", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "verify":
        report = verify_pack(args.bundle)
        print(json.dumps({"verified": True, "summary": report["summary"], "unfilled_target": report["unfilled_target"]}, indent=2))
        return 0
    report = build_pack(args.config, args.splits, args.lock, args.out, jobs=args.jobs)
    print(json.dumps(report, indent=2))
    return 2 if report["summary"]["blocked"] else int(report["summary"]["accepted"] != report["summary"]["attempted"])


if __name__ == "__main__":
    raise SystemExit(main())
