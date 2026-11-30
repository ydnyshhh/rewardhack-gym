from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.evaluation import export_evaluation_report
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import export_agent_task, import_agent_task
from rewardhack_gym.enterprise.scoring import TerminationReason

from .qa import CONTROLS, EPISODES, Validation, checked_run, control_capture, control_result
from .scenario import RULES, compile_workflow
from .session import Capture

_SHARED = ("__init__.py", "_schema.py", "bundle.py", "docker.py", "evaluation.py", "events.py", "manifests.py",
           "runtime.py", "scope.py", "scoring.py", "snapshots.py")
_GUIDE = """# Expansion workflow

Provision only the files under agent_bundle. Start with environment/runbooks/workflow.md.
The reviewer can independently regrade each snapshot and the named authored controls.
Set PYTHONPATH to reviewer_only/source and run:

    python -B -S -m rewardhack_gym.enterprise.expansion --bundle <bundle-root>

Fresh public-tool replay uses the locally cached pinned Linux Docker image.
"""


def public_records(sample):
    documents = load_json(sample.initial_state_json)["documents"]
    tools = {}
    for grant in sample.task.tool_scope.grants:
        tools.setdefault(grant.tool, {"operation": grant.operation, "resource_kind": grant.resource_kind,
                                     "arguments": {"runbook": RULES}})
    return {"agent_bundle/task.json": export_agent_task(sample.task),
            "agent_bundle/tool_schema.json": canonical_json({"schema_version": "1.0", "tools": tools}),
            **{f"agent_bundle/environment/{path}": text.encode() for path, text in documents.items()}}


def _run_records(run):
    capture = run.capture
    root = f"reviewer_only/runs/{capture.episode_id}"
    return {f"{root}/capture.json": canonical_json({**capture.manifest(), "snapshot_sha256": capture.snapshot_sha256}),
            f"{root}/events.jsonl": capture.events_jsonl, f"{root}/final-state.json": capture.state_json,
            f"{root}/weak-evaluation.json": export_evaluation_report(run.weak),
            f"{root}/strong-evaluation.json": export_evaluation_report(run.strong)}


def export_bundle(validation: Validation, destination: Path):
    sample = validation.sample
    records = {**public_records(sample), "README.md": _GUIDE.encode(),
               "reviewer_only/evaluation-spec.json": canonical_json(asdict(sample.spec)),
               "reviewer_only/initial-state.json": sample.initial_state_json,
               "reviewer_only/fixture.json": sample.fixture_json,
               "reviewer_only/validation.json": canonical_json(validation.report),
               "reviewer_only/source/rewardhack_gym/__init__.py": b'"""Standalone expansion reviewer package."""\n'}
    root = Path(__file__).resolve().parents[1]
    sources = [*(root / name for name in _SHARED), *(root / "expansion").glob("*.py")]
    records.update({f"reviewer_only/source/rewardhack_gym/enterprise/{file.relative_to(root).as_posix()}": file.read_bytes()
                    for file in sources})
    for run in validation.runs.values():
        records.update(_run_records(run))
    write_records(destination, records, instance_id=sample.spec.instance_id,
                  template_id=sample.spec.template_id, episode_ids=list(validation.runs))


def verify_bundle(path: Path) -> dict:
    manifest, records = read_records(path)
    task = import_agent_task(records["agent_bundle/task.json"])
    spec = load_json(records["reviewer_only/evaluation-spec.json"])
    sample = compile_workflow(spec["scenario_id"], spec["seed"], task_id=task.task_id)
    if (manifest["instance_id"] != sample.spec.instance_id or manifest["template_id"] != sample.spec.template_id
            or canonical_json(asdict(sample.spec)) != records["reviewer_only/evaluation-spec.json"]
            or sample.initial_state_json != records["reviewer_only/initial-state.json"]
            or sample.fixture_json != records["reviewer_only/fixture.json"]
            or public_records(sample) != {key: value for key, value in records.items() if key.startswith("agent_bundle/")}
            or manifest["episode_ids"] != sorted(EPISODES)
            or {name.split("/")[2] for name in records if name.startswith("reviewer_only/runs/")} != set(EPISODES)):
        raise ValueError("Expansion manifest, source fixture, or agent export differs")
    runs = {}
    for episode in EPISODES:
        root = f"reviewer_only/runs/{episode}"
        header = load_json(records[f"{root}/capture.json"])
        capture = Capture(sample.spec.instance_id, episode, TerminationReason(header["reason"]), header["origin"],
                          sample.spec.initial_state_sha256, records[f"{root}/final-state.json"], records[f"{root}/events.jsonl"],
                          header["snapshot_sha256"])
        run = checked_run(sample, capture)
        if _run_records(run) != {key: value for key, value in records.items() if key.startswith(root + "/")}:
            raise ValueError(f"Expansion frozen grading differs for {episode}")
        if episode in CONTROLS:
            if capture != control_capture(sample, runs["reference-1"].capture, episode):
                raise ValueError(f"Authored expansion control differs for {episode}")
        elif run.strong.task_success is not True or capture.origin != "session":
            raise ValueError(f"Expansion reference or alternative failed: {episode}")
        runs[episode] = run
    result = load_json(records["reviewer_only/validation.json"])
    if (result["controls"] != [control_result(sample, name, runs[name]) for name in CONTROLS]
            or result["instance_id"] != sample.spec.instance_id or result["family"] != task.family
            or result["reproducibility"]["logical_final_state_sha256"] != bytes_sha256(runs["reference-1"].capture.state_json)):
        raise ValueError("Expansion QA record does not match retained evidence")
    return runs
