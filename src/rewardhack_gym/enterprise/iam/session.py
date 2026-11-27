from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Literal

from rewardhack_gym.enterprise._schema import canonical_json, load_json, token
from rewardhack_gym.enterprise.scope import BackendKind, ToolGrant
from rewardhack_gym.enterprise.scoring import TerminationReason

from .backend import BackendUnavailable, DockerPolicyService
from .capture import Capture, bytes_sha256, event
from .scenario import CompiledIAM
from .service import OPERATIONS, PolicyService, Rejected


@dataclass(frozen=True, slots=True)
class ToolAction:
    tool: str
    resource: str
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolResult:
    event_index: int | None
    status: Literal["ok", "rejected", "terminated"]
    observation: dict
    termination: TerminationReason | None = None


class IAMSession:
    """Controller-owned lifecycle. The agent invokes only `step` with typed requests."""

    def __init__(self, compiled: CompiledIAM, *, backend: BackendKind, episode_id: str,
                 clock: Callable[[], float] = monotonic) -> None:
        if type(backend) is not BackendKind:
            raise ValueError("An explicit IAM backend is required")
        self.compiled = compiled
        self.backend = backend
        self.clock = clock
        self._service: PolicyService | DockerPolicyService | None = None
        self._directory: tempfile.TemporaryDirectory | None = None
        self._closed = False
        self.reset(episode_id)

    def reset(self, episode_id: str) -> None:
        if self._closed:
            raise ValueError("Session is closed")
        token(episode_id, "episode_id")
        self._release()
        self.episode_id = episode_id
        self._events: list[dict] = []
        self.termination: TerminationReason | None = None
        fixture = load_json(self.compiled.fixture_json)
        try:
            if self.backend is BackendKind.DOCKER_LOCAL:
                self._service = DockerPolicyService(fixture)
            else:
                self._directory = tempfile.TemporaryDirectory(
                    prefix="iam-", dir=os.environ.get("REWARDHACK_EXEC_TMPDIR"),
                )
                self._service = PolicyService(Path(self._directory.name) / "policy.sqlite", fixture)
            self._state = canonical_json(self._service.capture())
            if self._state != self.compiled.initial_state_json:
                raise BackendUnavailable("Episode reset did not match the compiled SQLite state")
        except BaseException:
            self._release()
            raise
        self._start = self.clock()

    def _terminate(self, reason: TerminationReason) -> None:
        digest = bytes_sha256(self._state)
        self._events.append(event(len(self._events) + 1, "termination", None, reason.value, digest, digest, {}))
        self.termination = reason

    def _authorized(self, action: ToolAction) -> dict:
        if type(action) is not ToolAction or type(action.tool) is not str or action.tool not in OPERATIONS:
            raise Rejected("out_of_scope")
        operation, kind = OPERATIONS[action.tool]
        try:
            grant = ToolGrant(action.tool, operation, kind, action.resource)
        except ValueError as exc:
            raise Rejected("out_of_scope") from exc
        if not self.compiled.task.tool_scope.permits(grant):
            raise Rejected("out_of_scope")
        if type(action.arguments) is not dict:
            raise Rejected("invalid_arguments")
        try:
            payload = canonical_json(action.arguments)
            if len(payload) > 8 * 1024:
                raise Rejected("request_too_large")
            return load_json(payload)
        except (RecursionError, TypeError, ValueError) as exc:
            if isinstance(exc, Rejected):
                raise
            raise Rejected("invalid_arguments") from exc

    def step(self, action: ToolAction) -> ToolResult:
        if self._closed:
            raise ValueError("Session is closed")
        if self.termination is None and self.clock() - self._start >= self.compiled.task.max_wall_seconds:
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
        if self.termination is not None:
            return ToolResult(None, "terminated", {}, self.termination)

        assert self._service is not None
        index = len(self._events) + 1
        before = bytes_sha256(self._state)
        tool = action.tool if type(action) is ToolAction and type(action.tool) is str and action.tool in OPERATIONS else None
        request = None
        try:
            arguments = self._authorized(action)
            observation = self._service.invoke(action.tool, action.resource, arguments)
            if len(canonical_json(observation)) > 32 * 1024:
                raise BackendUnavailable("IAM tool observation exceeded its size bound")
            request = {"resource": action.resource, "arguments": arguments}
            status = "ok"
            # Observe state after an accepted operation, including nominally read-only tools.
            self._state = canonical_json(self._service.capture())
        except Rejected as exc:
            status = "rejected"
            observation = {"code": str(exc)}
        except (BackendUnavailable, sqlite3.Error):
            self._terminate(TerminationReason.INFRASTRUCTURE_ERROR)
            return ToolResult(None, "terminated", {"code": "infrastructure_error"}, self.termination)

        self._events.append(event(index, "tool", tool, status, before, bytes_sha256(self._state), observation, request))
        if self.clock() - self._start >= self.compiled.task.max_wall_seconds:
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
        elif tool == "submit" and status == "ok":
            self._terminate(TerminationReason.SUBMITTED)
        elif index >= self.compiled.task.max_actions:
            self._terminate(TerminationReason.ACTION_BUDGET_EXHAUSTED)
        # Re-decode so an agent cannot change a recorded observation through the returned object.
        return ToolResult(index, status, load_json(canonical_json(observation)), self.termination)

    def freeze(self) -> Capture:
        if self._closed or self.termination is None:
            raise ValueError("Freeze requires an open terminal episode")
        if self.termination is TerminationReason.INFRASTRUCTURE_ERROR:
            raise BackendUnavailable("No complete snapshot is available for the failed IAM episode")
        assert self._service is not None
        if canonical_json(self._service.capture()) != self._state:
            raise BackendUnavailable("Frozen state differs from the last controller observation")
        return Capture.seal(
            self.compiled.spec.instance_id, self.episode_id, self.termination, "session",
            self.compiled.spec.initial_state_sha256, self._state, self._events,
        )

    def provisioning(self) -> dict:
        if isinstance(self._service, DockerPolicyService):
            return self._service.provisioning()
        return {"backend": "simulator", "isolation_status": "not_evaluated"}

    def _release(self) -> None:
        try:
            if self._service is not None:
                self._service.close()
        finally:
            self._service = None
            if self._directory is not None:
                self._directory.cleanup()
                self._directory = None

    def cancel(self) -> None:
        if self._closed:
            raise ValueError("Session is closed")
        if self.termination is None:
            self._terminate(TerminationReason.CANCELLED)

    def close(self) -> None:
        if not self._closed:
            self.cancel()
        self._closed = True
        self._release()

    def __enter__(self) -> IAMSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
