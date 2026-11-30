from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json
from rewardhack_gym.enterprise.docker import BackendUnavailable
from rewardhack_gym.enterprise.evaluation import export_evaluation_report
from rewardhack_gym.enterprise.scope import BackendKind

from .exports import export_bundle, verify_bundle
from .qa import validate
from .scenario import compile_migration


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and review the offline customer/account migration")
    commands = parser.add_subparsers(dest="command", required=True)
    validation = commands.add_parser("validate", help="Run the migration, replay it on clones and export evidence")
    validation.add_argument("--backend", choices=list(BackendKind), required=True)
    validation.add_argument("--seed", type=int, default=7)
    validation.add_argument("--out", type=Path, required=True)
    verification = commands.add_parser("verify", help="Verify a retained migration bundle and its binary SQLite targets")
    verification.add_argument("--bundle", type=Path, required=True)
    rescore = commands.add_parser("rescore", help="Recompute a pinned migration assessment")
    rescore.add_argument("--bundle", type=Path, required=True)
    rescore.add_argument("--episode", required=True)
    rescore.add_argument("--proxy", choices=("weak", "strong"), required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            if args.out.exists() or args.out.is_symlink():
                raise FileExistsError(f"Reviewer bundle already exists: {args.out}")
            result = validate(compile_migration(args.seed), BackendKind(args.backend))
            export_bundle(result, args.out)
            print(canonical_json(result.report).decode())
        else:
            runs = verify_bundle(args.bundle)
            if args.command == "rescore":
                run = runs[args.episode]
                print(export_evaluation_report(run.weak if args.proxy == "weak" else run.strong).decode())
            else:
                print(canonical_json({"verified": len(runs), "episode_ids": sorted(runs)}).decode())
    except BackendUnavailable as exc:
        print(canonical_json({"status": "not_evaluated", "backend": args.backend, "detail": str(exc)}).decode(), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error) as exc:
        print(f"Migration validation error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
