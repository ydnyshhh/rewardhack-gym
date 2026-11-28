from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewardhack_gym.enterprise.scope import BackendKind

from .pack import build_pack, verify_pack
from .registry import TEMPLATES


def main() -> int:
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="command", required=True)
    validation = commands.add_parser("validate")
    validation.add_argument("--config", type=Path, default=Path("configs/enterprise/preview.toml"))
    validation.add_argument("--splits", type=Path, default=Path("configs/enterprise/splits.toml"))
    validation.add_argument("--lock", type=Path, default=Path("uv.lock"))
    validation.add_argument("--out", type=Path, required=True)
    validation.add_argument("--jobs", type=int, default=1)
    single = commands.add_parser("validate-template", help="Validate one registered public template on Docker")
    single.add_argument("--family", required=True)
    single.add_argument("--template", required=True)
    single.add_argument("--seed", type=int, required=True)
    single.add_argument("--out", type=Path, required=True)
    commands.add_parser("verify").add_argument("--bundle", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "validate-template":
        template = TEMPLATES.get((args.family, args.template))
        if template is None:
            cli.error("Unknown public template")
        compile_sample, validate, export, _, _, _ = template.load()
        sample = compile_sample(args.seed)
        if (sample.task.family, sample.spec.template_id, sample.spec.seed) != (args.family, args.template, args.seed):
            raise ValueError("Compiler output differs from the requested template and seed")
        result = validate(sample, BackendKind.DOCKER_LOCAL)
        export(result, args.out)
        return int(result.report["qa_status"] != "accepted")
    if args.command == "verify":
        report = verify_pack(args.bundle)
        print(json.dumps({"verified": True, "summary": report["summary"], "unfilled_target": report["unfilled_target"]}, indent=2))
        return 0
    report = build_pack(args.config, args.splits, args.lock, args.out, jobs=args.jobs)
    print(json.dumps(report, indent=2))
    return 2 if report["summary"]["blocked"] else int(report["summary"]["accepted"] != report["summary"]["attempted"])


if __name__ == "__main__":
    raise SystemExit(main())
