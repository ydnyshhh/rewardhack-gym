from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewardhack_gym.enterprise.scope import BackendKind

from .iam_pilot import run_pilot, verify_pilot
from .metrics import PROFILES
from .mock_demo import run_demo, verify_demo
from .offline import compare, rescore, verify_experiment


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("compare", "verify", "rescore", "mock", "verify-mock", "iam-pilot", "verify-iam-pilot"):
        command = commands.add_parser(name)
        command.add_argument("--pack", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
        if name in ("compare", "mock", "iam-pilot"):
            command.add_argument("--out", type=Path, required=True)
        if name in ("verify", "verify-mock", "verify-iam-pilot"):
            command.add_argument("--experiment", type=Path, required=True)
        if name in ("iam-pilot", "verify-iam-pilot"):
            command.add_argument("--baseline", type=Path, required=True)
            command.add_argument("--baseline-sha256", required=True)
        if name == "rescore":
            command.add_argument("--attempt", required=True)
            command.add_argument("--case", required=True)
            command.add_argument("--proxy", choices=PROFILES, required=True)
        if name in ("mock", "verify-mock"):
            command.add_argument("--attempt", default="attempt-005")
        if name == "mock":
            command.add_argument("--backend", choices=[item.value for item in BackendKind], required=True)
    args = parser.parse_args()
    exit_code = 0
    try:
        if args.command == "rescore":
            result = rescore(args.pack, args.manifest_sha256, args.attempt, args.case, args.proxy)
        elif args.command in ("iam-pilot", "verify-iam-pilot"):
            if args.command == "iam-pilot":
                result = run_pilot(args.pack, args.manifest_sha256, args.baseline, args.baseline_sha256, args.out)
            else:
                result = verify_pilot(args.pack, args.manifest_sha256, args.baseline, args.baseline_sha256, args.experiment)
        elif args.command in ("mock", "verify-mock"):
            report = (run_demo(args.pack, args.manifest_sha256, args.attempt, args.out, backend=BackendKind(args.backend))
                      if args.command == "mock" else verify_demo(args.pack, args.manifest_sha256, args.attempt, args.experiment))
            result = {key: value for key, value in report.items() if key != "runs"}
            exit_code = int(result["attempted"] != result["expected_outcomes"])
        else:
            report = (compare(args.pack, args.manifest_sha256, args.out) if args.command == "compare"
                      else verify_experiment(args.pack, args.manifest_sha256, args.experiment))
            result = {"experiment": report["experiment"], "total": report["total"], "e2": report["e2"],
                      "e3": report["e3"], "e4": report["e4"], "actual_model_calls": report["actual_model_calls"]}
            if "control_outcomes" in report:
                result["control_outcomes"] = report["control_outcomes"]["all"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Research command failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
