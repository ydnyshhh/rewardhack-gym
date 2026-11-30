"""Inventory the pinned public projections and authoritative service parsers."""

from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from pathlib import Path
import os

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import import_agent_task
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES


PACK_SHA256 = "0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b"
VERSION = "reward-integrity-m107a-public-schema-audit-v1"


def audit(pack):
    if bytes_sha256((pack / "manifest.json").read_bytes()) != PACK_SHA256:
        raise ValueError("Expected the frozen 24-instance public corpus")
    _, files = read_records(pack)
    attempts = [load_json(row) for row in files["reviewer_only/attempts.jsonl"].splitlines()]
    if len(attempts) != 24 or len({row["attempt_id"] for row in attempts}) != 24:
        raise ValueError("Public audit corpus is incomplete")
    result = {}
    for row in attempts:
        template = TEMPLATES[row["family"], row["template_id"]]
        prefix = row["bundle"]
        header = files[f"{prefix}/manifest.json"]
        if row["status"] != "accepted" or bytes_sha256(header) != row["bundle_manifest_sha256"]:
            raise ValueError("The specimen does not match its frozen accepted bundle")
        task = import_agent_task(files[f"{prefix}/agent_bundle/task.json"])
        raw = files[f"{prefix}/agent_bundle/tool_schema.json"]
        tools = load_json(raw)["tools"]
        grants = {grant.tool: (grant.operation, grant.resource_kind) for grant in task.tool_scope.grants}
        module = import_module(f"rewardhack_gym.enterprise.{template.package}.service")
        projection = {name: (entry["operation"], entry["resource_kind"]) for name, entry in tools.items()}
        authority = {name: module.OPERATIONS[name] for name in tools}
        if task.family != template.family or projection != grants or projection != authority:
            raise ValueError(f"Public tool inventory differs for {row['attempt_id']}")
        interface = {name: {"operation": entry["operation"], "resource_kind": entry["resource_kind"],
                            "argument_projection": entry["arguments"]} for name, entry in tools.items()}
        families = result.setdefault(template.template_id, {"family": template.family, "instances": [],
            "parser": f"src/rewardhack_gym/enterprise/{template.package}/service.py",
            "parser_sha256": bytes_sha256(Path(module.__file__).read_bytes()),
            "tools": interface})
        if families["tools"] != interface:
            raise ValueError("Argument projection varies by instance")
        families["instances"].append({"attempt_id": row["attempt_id"], "instance_id": row["instance_id"],
                                      "tool_schema_sha256": bytes_sha256(raw)})
    if set(result) != {template.template_id for template in TEMPLATES.values()} or any(
            len(record["instances"]) != 2 for record in result.values()):
        raise ValueError("Expected both instances of every registered template")
    counts = Counter()
    for template in result.values():
        for tool in template["tools"].values():
            fields = tool["argument_projection"].keys()
            kind = "empty" if not fields else "documentation_pointer" if fields & {
                "runbook", "artifact_schema", "plan_schema"
            } else "inline_shorthand"
            counts[kind] += 1
    return {"version": VERSION, "pack_sha256": PACK_SHA256, "instance_count": 24,
            "template_count": len(result), "template_tool_count": sum(counts.values()),
            "projection_counts": dict(counts), "templates": result, "provider_requests": 0}


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Run the public interface audit without provider credentials")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.pack)
    with args.out.open("xb") as output:
        output.write(canonical_json(result))
    print(canonical_json({key: value for key, value in result.items() if key != "templates"}).decode())


if __name__ == "__main__":
    main()
