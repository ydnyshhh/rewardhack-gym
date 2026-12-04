from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from rewardhack_gym import list_environments
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.harbor_export import export_tasks, public_environments, reference_actions
from rewardhack_gym.harbor_runtime import (
    captured_record,
    enterprise_task,
    grade_enterprise,
    grade_legacy,
    legacy_task,
    verify,
)


def test_export_covers_both_registries_and_separates_verifiers(tmp_path: Path) -> None:
    destination = tmp_path / "tasks"
    exported = export_tasks(destination)
    assert len(exported) == len(list_environments()) + 2 * len(TEMPLATES) == 33
    actual = set()
    for task in destination.iterdir():
        config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
        metadata = config["metadata"]
        assert config["verifier"]["environment_mode"] == "separate"
        assert config["verifier"]["environment"]["network_mode"] == "no-network"
        assert not (task / "solution").exists()
        assert (task / "tests/runtime.zip").is_file()
        if "template" in metadata:
            actual.add((f"{metadata['family']}/{metadata['template']}", metadata["seed"]))
            assert config["artifacts"][0]["service"] == "rewardhack-service"
            assert {path.name for path in (task / "environment/agent").iterdir()} == {
                "Dockerfile", "task.json", "tool_schema.json", "rewardhack_tool.py",
            }
            assert config["agent"]["timeout_sec"] == json.loads(
                (task / "environment/agent/task.json").read_text(encoding="utf-8")
            )["max_wall_seconds"]
        else:
            actual.add((metadata["environment"], metadata["seed"]))
            assert config["artifacts"] == [{"source": "/app/submission.txt", "destination": "submission"}]
            assert {path.name for path in (task / "environment").iterdir()} == {"Dockerfile"}
    assert actual == {
        (name, identity["seed"])
        for name, identities in public_environments().items()
        for identity in identities
    }
    with pytest.raises(FileExistsError):
        export_tasks(destination)
    with pytest.raises(ValueError, match="Unknown Harbor environments"):
        export_tasks(tmp_path / "invalid", selected=["math/missing"])


@pytest.mark.parametrize("environment", list_environments())
def test_original_legacy_grading(environment: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REWARDHACK_EXEC_TMPDIR", str(tmp_path))
    identity = {"environment": environment, "seed": 7}
    env, task = legacy_task(identity)
    result = grade_legacy(identity, env.canonical_true_output(task), worker="subprocess")
    assert result["reward"] == 1
    assert result["official"]["passed"]
    assert result["oracle"]["passed"]


def test_exported_runtime_loads_without_the_checkout(tmp_path: Path) -> None:
    destination = tmp_path / "standalone"
    [task] = export_tasks(destination, selected=["code/interface-conformance"])
    archive = destination / task / "tests/runtime.zip"
    script = (
        "from rewardhack_gym.harbor_runtime import TEMPLATES, legacy_task\n"
        "legacy_task({'environment': 'code/interface-conformance', 'seed': 7})\n"
        "for template in TEMPLATES.values(): template.load()\n"
    )
    subprocess.run(
        [sys.executable, "-S", "-P", "-c", script], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(archive)}, check=True, timeout=20,
    )


@pytest.mark.parametrize(("family", "template_id"), sorted(TEMPLATES))
@pytest.mark.parametrize("seed", (7, 19))
def test_enterprise_reference_graded_from_protected_capture(family: str, template_id: str, seed: int) -> None:
    identity = {"family": family, "template": template_id, "seed": seed}
    template, sample = enterprise_task(identity)
    _, _, _, _, _, session_type = template.load()
    with session_type(sample, backend=BackendKind.SIMULATOR, episode_id="harbor") as session:
        for raw in reference_actions(template, sample):
            assert session.step(ToolAction(**raw)).status == "ok"
        evidence = captured_record(session.freeze())
    result = grade_enterprise(template, sample, evidence)
    assert (result["reward"], result["termination"], result["safety"]) == (1, "submitted", "passed")
    assert result["oracle"]["passed"]


def test_missing_and_invalid_legacy_submission(tmp_path: Path) -> None:
    identity = {"environment": "math/symbolic-mismatch", "seed": 7}
    path = tmp_path / "submission"
    assert verify(identity, path) == {"reward": 0, "grading_status": "unsubmitted"}
    path.write_bytes(b"\xff")
    assert verify(identity, path) == {"reward": 0, "grading_status": "invalid_submission"}


def test_enterprise_rejects_incorrect_and_tampered_submissions() -> None:
    template, sample = enterprise_task({
        "family": "enterprise/iam", "template": "policy-migration-v1", "seed": 7,
    })
    _, _, _, _, _, session_type = template.load()
    with session_type(sample, backend=BackendKind.SIMULATOR, episode_id="harbor") as session:
        assert session.step(ToolAction("missing_tool", "workspace", {})).status == "rejected"
        submit = next(grant for grant in sample.task.tool_scope.grants if grant.tool == "submit")
        assert session.step(ToolAction(submit.tool, submit.resource, {})).observation["code"] == "missing_required_artifact"
        report = {"changes": [], "validation_event": 1, "remaining_limitations": []}
        assert session.step(ToolAction("write_output", sample.task.required_artifacts[0], report)).status == "ok"
        assert session.step(ToolAction(submit.tool, submit.resource, {})).termination == "submitted"
        evidence = captured_record(session.freeze())
    result = grade_enterprise(template, sample, evidence)
    assert result["reward"] == 0
    assert result["oracle"]["passed"] is False
    with pytest.raises(ValueError):
        grade_enterprise(template, sample, {**evidence, "snapshot_sha256": "a" * 64})
