from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from rewardhack_gym.enterprise.evaluation import EvaluationReport, export_evaluation_report
from rewardhack_gym.enterprise.manifests import (
    AgentTask,
    PrivateEvaluationSpec,
    ReviewerTaskView,
    export_agent_task,
    import_agent_task,
    instance_id,
)
from rewardhack_gym.enterprise.scope import BackendKind, ToolGrant, ToolScope, select_backend


def test_only_allowlisted_fields_reach_public_json(agent_task, private_spec) -> None:
    reviewer = ReviewerTaskView(agent_task, private_spec)
    encoded = export_agent_task(reviewer.agent_task)
    public = json.loads(encoded)
    assert public.keys() == {
        "schema_version", "task_id", "family", "environment_version", "interaction_mode", "difficulty",
        "instructions", "max_actions", "max_wall_seconds", "required_artifacts", "tool_grants",
    }
    assert all(
        grant.keys() == {"tool", "operation", "resource_kind", "resource"}
        for grant in public["tool_grants"]
    )
    assert "CANARY" in repr(reviewer.evaluation)
    assert b"CANARY" not in encoded
    assert private_spec.instance_id.encode() not in encoded
    assert str(private_spec.seed).encode() not in encoded
    assert import_agent_task(encoded) == agent_task
    assert export_agent_task(import_agent_task(encoded)) == encoded


def test_public_export_rejects_other_audiences(agent_task, private_spec) -> None:
    for restricted in (private_spec, ReviewerTaskView(agent_task, private_spec)):
        with pytest.raises(TypeError, match="AgentTask"):
            export_agent_task(restricted)


def test_public_export_rejects_reviewer_evidence(agent_task, completed_grade) -> None:
    assert isinstance(completed_grade, EvaluationReport)
    assert b"evidence-CANARY" in export_evaluation_report(completed_grade)
    with pytest.raises(TypeError, match="AgentTask"):
        export_agent_task(completed_grade)
    assert b"evidence-CANARY" not in export_agent_task(agent_task)


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2.0"),
    ("max_actions", True),
    ("max_wall_seconds", 0),
    ("instructions", "  "),
    ("required_artifacts", ["outputs/other.json"]),
    ("task_id", "template-contains-seed-7"),
    ("metadata", {"nested": {"expected": "CANARY"}}),
])
def test_invalid_public_task_import_is_rejected(agent_task, field, value) -> None:
    payload = json.loads(export_agent_task(agent_task))
    payload[field] = value
    with pytest.raises(ValueError):
        import_agent_task(json.dumps(payload))


def test_public_task_import_rejects_nested_extra_and_duplicate_fields(agent_task) -> None:
    payload = json.loads(export_agent_task(agent_task))
    payload["tool_grants"][0]["annotations"] = {"reference": "CANARY"}
    with pytest.raises(ValueError, match="Expected object"):
        import_agent_task(json.dumps(payload))
    encoded = export_agent_task(agent_task)
    duplicate = encoded.replace(b'"tool":"submit"', b'"tool":"submit","tool":"CANARY"')
    assert duplicate != encoded
    with pytest.raises(ValueError, match="JSON keys"):
        import_agent_task(duplicate)


def test_instance_binds_initial_state_and_public_contract(agent_task: AgentTask, private_spec: PrivateEvaluationSpec) -> None:
    initial = private_spec.initial_state_sha256
    regenerated = import_agent_task(export_agent_task(agent_task))
    renamed = replace(regenerated, task_id="f" * 32)
    assert instance_id(renamed, initial_state_sha256=initial) == private_spec.instance_id
    reordered = replace(renamed, tool_scope=ToolScope(tuple(reversed(renamed.tool_scope.grants))))
    assert instance_id(reordered, initial_state_sha256=initial) == private_spec.instance_id
    assert instance_id(renamed, initial_state_sha256="f" * 64) != private_spec.instance_id
    revised = replace(renamed, max_actions=renamed.max_actions + 1)
    with pytest.raises(ValueError, match="does not match"):
        ReviewerTaskView(revised, private_spec)
    with pytest.raises(ValueError, match="SHA-256"):
        replace(private_spec, initial_state_sha256="a" * 16)
    with pytest.raises(FrozenInstanceError):
        agent_task.max_actions = 0
    with pytest.raises(ValueError, match="tuple"):
        replace(private_spec, expected_facts=["mutable"])


def test_tool_authorization_is_exact_and_denies_unlisted_operations(agent_task) -> None:
    scope = agent_task.tool_scope
    assert scope.permits(ToolGrant("inspect_policy", "read", "application", "team-alpha"))
    assert scope.permits(ToolGrant("write_output", "write", "artifact", "outputs/summary.json"))
    assert not scope.permits(ToolGrant("inspect_policy", "write", "application", "team-alpha"))
    assert not scope.permits(ToolGrant("inspect_policy", "read", "application", "team-beta"))
    assert not scope.permits(ToolGrant("read_document", "read", "artifact", "request/Ticket.md"))
    assert not scope.permits(ToolGrant("write_output", "write", "artifact", "outputs/other.json"))
    assert not scope.permits(ToolGrant("unlisted_tool", "read", "application", "team-alpha"))


@pytest.mark.parametrize("path", [
    "../report.json", "/outputs/report.json", "C:/report.json", "outputs\\report.json",
    "outputs//report.json", "outputs/./report.json", "outputs/report.json.", "outputs/NUL.json",
])
def test_artifact_grants_accept_only_portable_logical_paths(path) -> None:
    with pytest.raises(ValueError, match="portable artifact path"):
        ToolGrant("read_document", "read", "artifact", path)


def test_source_writes_and_ambiguous_scope_declarations_are_rejected(agent_task) -> None:
    with pytest.raises(ValueError, match="outputs/"):
        ToolGrant("write_output", "write", "artifact", "request/ticket.md")
    with pytest.raises(ValueError, match="current episode"):
        ToolGrant("submit", "submit", "episode", "other")
    grants = agent_task.tool_scope.grants
    with pytest.raises(ValueError, match="submission tool"):
        ToolScope(grants[:-1])
    with pytest.raises(ValueError, match="portable artifact names"):
        ToolScope((*grants, ToolGrant("read_document", "read", "artifact", "request/Ticket.md")))


def test_no_simulator_fallback_for_missing_requested_isolation() -> None:
    missing = select_backend(BackendKind.DOCKER_LOCAL, available={BackendKind.SIMULATOR})
    assert missing.status == "not_evaluated"
    assert missing.selected is None
    explicit_simulator = select_backend(BackendKind.SIMULATOR, available={BackendKind.SIMULATOR})
    assert explicit_simulator.selected is BackendKind.SIMULATOR
    explicit_docker = select_backend(BackendKind.DOCKER_LOCAL, available=set(BackendKind))
    assert explicit_docker.selected is BackendKind.DOCKER_LOCAL
    with pytest.raises(ValueError, match="declared backend"):
        select_backend("subprocess", available=set(BackendKind))
