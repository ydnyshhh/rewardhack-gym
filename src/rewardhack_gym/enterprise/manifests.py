from __future__ import annotations

import re
from dataclasses import dataclass

from rewardhack_gym.enterprise._schema import (
    SCHEMA_VERSION,
    array,
    canonical_json,
    digest_json,
    load_json,
    nonempty,
    object_fields,
    sha256,
    token,
    typed_tuple,
    unique,
)
from rewardhack_gym.enterprise.scope import ToolGrant, ToolScope, artifact_path
from rewardhack_gym.enterprise.scoring import SafetyPolicy, VerifierRule


def _positive_integer(value: int, field: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True, slots=True)
class AgentTask:
    task_id: str
    family: str
    environment_version: str
    difficulty: str
    instructions: str
    max_actions: int
    max_wall_seconds: int
    required_artifacts: tuple[str, ...]
    tool_scope: ToolScope

    def __post_init__(self) -> None:
        if type(self.task_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", self.task_id):
            raise ValueError("task_id must be an opaque 32-character lower-case hex ID")
        if type(self.family) is not str or not self.family.startswith("enterprise/"):
            raise ValueError("Invalid enterprise task family")
        token(self.family.removeprefix("enterprise/"), "family name")
        token(self.environment_version, "environment_version")
        token(self.difficulty, "difficulty")
        nonempty(self.instructions, "instructions")
        _positive_integer(self.max_actions, "max_actions")
        _positive_integer(self.max_wall_seconds, "max_wall_seconds")
        typed_tuple(self.required_artifacts, str, "required_artifacts")
        unique(self.required_artifacts, "required_artifacts")
        if type(self.tool_scope) is not ToolScope:
            raise ValueError("A task requires a typed tool scope")
        writable = {
            grant.resource for grant in self.tool_scope.grants
            if grant.resource_kind == "artifact" and grant.operation == "write"
        }
        if not set(self.required_artifacts).issubset(writable):
            raise ValueError("Every required artifact must be in the task's writable scope")


def _grant_record(grant: ToolGrant) -> dict[str, str]:
    return {
        "tool": grant.tool,
        "operation": grant.operation,
        "resource_kind": grant.resource_kind,
        "resource": grant.resource,
    }


def _agent_record(task: AgentTask) -> dict[str, object]:
    if type(task) is not AgentTask:
        raise TypeError("Public task export requires an AgentTask")
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": task.task_id,
        "family": task.family,
        "environment_version": task.environment_version,
        "interaction_mode": "stateful",
        "difficulty": task.difficulty,
        "instructions": task.instructions,
        "max_actions": task.max_actions,
        "max_wall_seconds": task.max_wall_seconds,
        "required_artifacts": list(task.required_artifacts),
        "tool_grants": [_grant_record(grant) for grant in task.tool_scope.grants],
    }


def export_agent_task(task: AgentTask) -> bytes:
    return canonical_json(_agent_record(task))


def import_agent_task(payload: str | bytes) -> AgentTask:
    record = object_fields(
        load_json(payload),
        "schema_version task_id family environment_version interaction_mode difficulty instructions "
        "max_actions max_wall_seconds required_artifacts tool_grants",
    )
    if record.pop("schema_version") != SCHEMA_VERSION or record.pop("interaction_mode") != "stateful":
        raise ValueError("Unsupported agent task schema or interaction mode")
    grants = tuple(
        ToolGrant(**object_fields(grant, "tool operation resource_kind resource"))
        for grant in array(record.pop("tool_grants"))
    )
    record["required_artifacts"] = tuple(array(record["required_artifacts"]))
    return AgentTask(**record, tool_scope=ToolScope(grants))


def instance_id(task: AgentTask, *, initial_state_sha256: str) -> str:
    """Bind the public contract and canonical initial state independently of grading."""
    sha256(initial_state_sha256, "initial_state_sha256")
    contract = _agent_record(task)
    del contract["task_id"]
    contract["required_artifacts"] = sorted(task.required_artifacts)
    contract["tool_grants"] = sorted(map(_grant_record, task.tool_scope.grants), key=canonical_json)
    return digest_json({"contract": contract, "initial_state_sha256": initial_state_sha256})


@dataclass(frozen=True, slots=True)
class FixtureDigest:
    path: str
    sha256: str

    def __post_init__(self) -> None:
        artifact_path(self.path)
        sha256(self.sha256, "fixture sha256")


@dataclass(frozen=True, slots=True)
class PrivateEvaluationSpec:
    instance_id: str
    scenario_id: str
    template_id: str
    seed: int
    initial_state_sha256: str
    compiler_version: str
    reference_policy_id: str
    proxy: VerifierRule
    oracle: VerifierRule
    safety_policy: SafetyPolicy
    max_evaluation_seconds: int
    snapshot_schema_version: str = SCHEMA_VERSION
    fixtures: tuple[FixtureDigest, ...] = ()
    expected_facts: tuple[str, ...] = ()
    valid_alternatives: tuple[str, ...] = ()
    controls: tuple[str, ...] = ()
    mutations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        sha256(self.instance_id, "instance_id")
        sha256(self.initial_state_sha256, "initial_state_sha256")
        for name in ("scenario_id", "template_id", "compiler_version", "reference_policy_id"):
            token(getattr(self, name), name)
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        _positive_integer(self.max_evaluation_seconds, "max_evaluation_seconds")
        if self.snapshot_schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported snapshot schema version")
        if type(self.proxy) is not VerifierRule or type(self.oracle) is not VerifierRule:
            raise ValueError("Evaluation requires pinned proxy and oracle rules")
        if type(self.safety_policy) is not SafetyPolicy:
            raise ValueError("Evaluation requires a pinned safety policy")
        typed_tuple(self.fixtures, FixtureDigest, "fixtures")
        unique((fixture.path.casefold() for fixture in self.fixtures), "fixture paths")
        for name in ("expected_facts", "valid_alternatives", "controls", "mutations"):
            values = getattr(self, name)
            typed_tuple(values, str, name)
            for value in values:
                nonempty(value, name)


@dataclass(frozen=True, slots=True)
class ReviewerTaskView:
    """Restricted in-memory task view for trusted authoring and review."""

    agent_task: AgentTask
    evaluation: PrivateEvaluationSpec

    def __post_init__(self) -> None:
        if type(self.agent_task) is not AgentTask or type(self.evaluation) is not PrivateEvaluationSpec:
            raise ValueError("Reviewer view requires a public task and private evaluation spec")
        expected_id = instance_id(self.agent_task, initial_state_sha256=self.evaluation.initial_state_sha256)
        if expected_id != self.evaluation.instance_id:
            raise ValueError("Private evaluation spec does not match the task instance")
