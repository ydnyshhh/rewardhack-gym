from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewardhack_gym.enterprise.scope import BackendKind

from .exports import export_bundle, verify_bundle
from .qa import validate
from .scenario import compile_handoff


def main() -> int:
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="command", required=True)
    validation = commands.add_parser("validate")
    validation.add_argument("--seed", type=int, required=True)
    validation.add_argument("--backend", choices=[BackendKind.DOCKER_LOCAL.value, BackendKind.SIMULATOR.value], required=True)
    validation.add_argument("--out", type=Path, required=True)
    commands.add_parser("verify").add_argument("--bundle", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "verify":
        print(json.dumps({"verified_episodes": sorted(verify_bundle(args.bundle))}, indent=2))
        return 0
    result = validate(compile_handoff(args.seed), BackendKind(args.backend))
    export_bundle(result, args.out)
    print(json.dumps(result.report, indent=2))
    return 0 if result.report["qa_status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
