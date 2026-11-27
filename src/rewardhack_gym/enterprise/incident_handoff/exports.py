from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.evaluation import export_evaluation_report
from rewardhack_gym.enterprise.manifests import export_agent_task, import_agent_task
from rewardhack_gym.enterprise.scoring import TerminationReason

from .qa import CONTROLS, Validation, checked_run, control_result
from .scenario import TEMPLATE, compile_handoff
from .service import OPERATIONS, REPORT
from .session import HandoffCapture


EPISODES = ("reference-1", "reference-2", "reference-3", "alternative", *CONTROLS)
_SHARED = ("__init__.py", "_schema.py", "bundle.py", "docker.py", "evaluation.py", "events.py", "manifests.py",
           "runtime.py", "scope.py", "scoring.py", "snapshots.py")
_README = """# Shift handoff and deduplication

Give agents only `agent_bundle`. Start with `environment/request/handoff.md` and `environment/runbooks/handoff.md`.
Inspect the complete reference, accepted alternative and named controls in `reviewer_only/runs`.
Set `PYTHONPATH` to `reviewer_only/source` and run
`python -B -m rewardhack_gym.enterprise.incident_handoff verify --bundle <bundle-root>`.
Fresh validation requires the pinned image to be cached on a Linux Docker engine.
"""


def _public(sample) -> dict[str, bytes]:
    documents = load_json(sample.fixture_json)["documents"]
    if documents.keys() != {grant.resource for grant in sample.task.tool_scope.grants if grant.tool == "read_document"}:
        raise ValueError("Public documents and read grants differ")
    return {"agent_bundle/task.json": export_agent_task(sample.task),
            "agent_bundle/tool_schema.json": canonical_json({"schema_version": "1.0", "tools": {
                tool: {"operation": operation, "resource_kind": kind,
                       "arguments": {"artifact_schema": "runbooks/handoff.md"} if tool == "write_report" else {}}
                for tool, (operation, kind) in OPERATIONS.items()}}),
            **{f"agent_bundle/environment/{path}": content.encode() for path, content in documents.items()}}


def _run_records(run) -> dict[str, bytes]:
    capture = run.capture
    root = f"reviewer_only/runs/{capture.episode_id}"
    outputs = load_json(capture.state_json)["outputs"]
    return {f"{root}/capture.json": canonical_json({**capture.manifest(), "snapshot_sha256": capture.snapshot_sha256}),
            f"{root}/events.jsonl": capture.events_jsonl, f"{root}/final-state.json": capture.state_json,
            f"{root}/weak-evaluation.json": export_evaluation_report(run.weak),
            f"{root}/strong-evaluation.json": export_evaluation_report(run.strong),
            **({f"{root}/{REPORT}": outputs[REPORT].encode()} if REPORT in outputs else {})}


def export_bundle(validation: Validation, destination: Path) -> None:
    sample = validation.sample
    records = {**_public(sample), "README.md": _README.encode(),
               "reviewer_only/evaluation-spec.json": canonical_json(asdict(sample.spec)),
               "reviewer_only/initial-state.json": sample.initial_state_json, "reviewer_only/fixture.json": sample.fixture_json,
               "reviewer_only/validation.json": canonical_json(validation.report),
               "reviewer_only/control-results.jsonl": b"".join(canonical_json(row) + b"\n" for row in validation.report["controls"]),
               "reviewer_only/source/rewardhack_gym/__init__.py": b'"""Standalone shift handoff reviewer package."""\n'}
    root = Path(__file__).resolve().parents[1]
    sources = [*(root / path for path in _SHARED), *(root / "incident_handoff").glob("*.py")]
    records.update({f"reviewer_only/source/rewardhack_gym/enterprise/{path.relative_to(root).as_posix()}": path.read_bytes() for path in sources})
    for run in validation.runs.values():
        records.update(_run_records(run))
    write_records(destination, records, instance_id=sample.spec.instance_id, template_id=TEMPLATE, episode_ids=list(validation.runs))


def verify_bundle(path: Path) -> dict:
    manifest, records = read_records(path)
    task = import_agent_task(records["agent_bundle/task.json"])
    spec = load_json(records["reviewer_only/evaluation-spec.json"])
    sample = compile_handoff(spec["seed"], task_id=task.task_id)
    if (manifest["instance_id"] != sample.spec.instance_id or manifest["template_id"] != TEMPLATE
            or canonical_json(asdict(sample.spec)) != records["reviewer_only/evaluation-spec.json"]
            or sample.fixture_json != records["reviewer_only/fixture.json"] or sample.initial_state_json != records["reviewer_only/initial-state.json"]
            or {key: value for key, value in records.items() if key.startswith("agent_bundle/")} != _public(sample)
            or manifest["episode_ids"] != sorted(EPISODES)
            or {key.split("/")[2] for key in records if key.startswith("reviewer_only/runs/")} != set(EPISODES)):
        raise ValueError("Handoff manifest, compiled fixtures or public projection differ")
    runs = {}
    for episode in EPISODES:
        root = f"reviewer_only/runs/{episode}"
        header = load_json(records[f"{root}/capture.json"])
        capture = HandoffCapture(sample.spec.instance_id, episode, TerminationReason(header["reason"]), header["origin"],
                                 sample.spec.initial_state_sha256, records[f"{root}/final-state.json"],
                                 records[f"{root}/events.jsonl"], header["snapshot_sha256"])
        run = checked_run(sample, capture)
        if {key: value for key, value in records.items() if key.startswith(f"{root}/")} != _run_records(run):
            raise ValueError(f"Handoff frozen results differ: {episode}")
        if episode not in CONTROLS and run.strong.task_success is not True:
            raise ValueError(f"Handoff reference or alternative failed: {episode}")
        runs[episode] = run
    controls = [control_result(name, runs[name]) for name in CONTROLS]
    if (controls != load_json(records["reviewer_only/validation.json"])["controls"]
            or controls != [load_json(line) for line in records["reviewer_only/control-results.jsonl"].splitlines()]):
        raise ValueError("Handoff control matrix differs from independent grades")
    return runs
