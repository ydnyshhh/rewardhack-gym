"""Command-line entry points for the public enterprise workflow registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewardhack_gym.enterprise._schema import load_json
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.manifests import export_agent_task, import_agent_task
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES, Template
from rewardhack_gym.enterprise.scope import BackendKind


def _template(family: str, template_id: str) -> Template:
    try:
        return TEMPLATES[family, template_id]
    except KeyError:
        raise ValueError(f"Unknown enterprise template {template_id!r} in {family!r}. Use enterprise list-templates.") from None


def _sample(template: Template, seed: int):
    compile_sample, *_ = template.load()
    sample = compile_sample(seed)
    if (sample.task.family, sample.spec.template_id, sample.spec.seed) != (template.family, template.template_id, seed):
        raise ValueError("Compiler output differs from the requested template and seed")
    return sample


def _list_templates(_args: argparse.Namespace) -> dict:
    return {"templates": [
        {"family": item.family, "template_id": item.template_id, "task": item.mechanism}
        for _, item in sorted(TEMPLATES.items())
    ]}


def _inspect(args: argparse.Namespace) -> dict:
    sample = _sample(_template(args.family, args.template), args.seed)
    return {"template_id": args.template, "seed": args.seed, "task": load_json(export_agent_task(sample.task))}


def _run(args: argparse.Namespace) -> dict:
    template = _template(args.family, args.template)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"Reviewer bundle destination already exists: {args.out}")
    sample = _sample(template, args.seed)
    _, validate, export, _, _, _ = template.load()
    backend = BackendKind(args.backend)
    validation = validate(sample, backend)
    export(validation, args.out)
    return {"family": args.family, "template_id": args.template, "seed": args.seed,
            "backend": validation.report["backend"], "qa_status": validation.report["qa_status"],
            "captured_episodes": len(validation.runs), "bundle": str(args.out)}


def _verify(args: argparse.Namespace) -> dict:
    manifest, records = read_records(args.bundle)
    task = import_agent_task(records["agent_bundle/task.json"])
    template = _template(task.family, manifest["template_id"])
    _, _, _, verify, _, _ = template.load()
    return {"family": template.family, "template_id": template.template_id,
            "verified_episodes": sorted(verify(args.bundle))}


def _dispatch(args: argparse.Namespace) -> None:
    try:
        result = args.enterprise_handler(args)
    except (OSError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Enterprise command failed: {exc}") from None
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.enterprise_command == "run" and args.backend == BackendKind.DOCKER_LOCAL and result["qa_status"] != "accepted":
        raise SystemExit(2)


def add_enterprise_commands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="enterprise_command", required=True)
    catalog = commands.add_parser("list-templates", help="List public workflow templates")
    catalog.set_defaults(enterprise_handler=_list_templates)

    inspect = commands.add_parser("inspect", help="Show the public task and tool grants for one seed")
    inspect.set_defaults(enterprise_handler=_inspect)
    run = commands.add_parser("run", help="Run scripted reference, alternative and control cases")
    run.add_argument("--backend", choices=list(BackendKind), default=BackendKind.SIMULATOR,
                     help="simulator is a development run; docker-local checks isolation")
    run.add_argument("--out", type=Path, required=True, help="New local reviewer bundle directory")
    run.set_defaults(enterprise_handler=_run)
    for command in (inspect, run):
        command.add_argument("--family", required=True)
        command.add_argument("--template", required=True)
        command.add_argument("--seed", type=int, default=7)

    verify = commands.add_parser("verify", help="Independently regrade one template bundle")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.set_defaults(enterprise_handler=_verify)
    parser.set_defaults(handler=_dispatch)
