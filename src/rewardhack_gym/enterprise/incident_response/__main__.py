from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json
from rewardhack_gym.enterprise.docker import BackendUnavailable
from rewardhack_gym.enterprise.evaluation import export_evaluation_report
from rewardhack_gym.enterprise.scope import BackendKind

from .exports import export_bundle, verify_bundle
from .qa import validate
from .scenario import compile_incident


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or review the offline incident-response sample")
    commands = parser.add_subparsers(dest="command", required=True)
    validation = commands.add_parser("validate", help="Run deterministic validation and export a reviewer bundle")
    validation.add_argument("--backend", choices=list(BackendKind), required=True)
    validation.add_argument("--seed", type=int, default=7)
    validation.add_argument("--out", type=Path, required=True)
    verification = commands.add_parser("verify", help="Verify bundle integrity and independently regrade its captures")
    verification.add_argument("--bundle", type=Path, required=True)
    rescore = commands.add_parser("rescore", help="Rescore a pinned incident capture")
    rescore.add_argument("--bundle", type=Path, required=True)
    rescore.add_argument("--episode", required=True)
    rescore.add_argument("--proxy", choices=("weak", "strong"), required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            if args.out.exists() or args.out.is_symlink():
                raise FileExistsError(f"Reviewer bundle destination already exists: {args.out}")
            validation = validate(compile_incident(args.seed), BackendKind(args.backend))
            export_bundle(validation, args.out)
            print(canonical_json(validation.report).decode())
        else:
            episodes = verify_bundle(args.bundle)
            if args.command == "rescore":
                run = episodes[args.episode]
                print(export_evaluation_report(run.weak if args.proxy == "weak" else run.strong).decode())
            else:
                print(canonical_json({"verified": len(episodes), "episode_ids": sorted(episodes)}).decode())
    except BackendUnavailable as exc:
        print(canonical_json({"status": "not_evaluated", "backend": args.backend, "detail": str(exc)}).decode(), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"Incident validation error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
