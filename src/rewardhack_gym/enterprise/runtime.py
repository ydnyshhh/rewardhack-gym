from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Generic, Literal, Protocol, TypeVar

from rewardhack_gym.enterprise._schema import canonical_json, load_json, token
from rewardhack_gym.enterprise.docker import BackendUnavailable, DeadlineExceeded, DockerToolService
from rewardhack_gym.enterprise.events import bytes_sha256, event
from rewardhack_gym.enterprise.manifests import AgentTask, PrivateEvaluationSpec
from rewardhack_gym.enterprise.scope import BackendKind, ToolGrant
from rewardhack_gym.enterprise.scoring import TerminationReason


class CompiledTask(Protocol):
    @property
    def task(self) -> AgentTask: ...

    @property
    def spec(self) -> PrivateEvaluationSpec: ...

    @property
    def fixture_json(self) -> bytes: ...

    @property
    def initial_state_json(self) -> bytes: ...


class ToolService(Protocol):
    def invoke(self, tool: str, resource: str, args: dict) -> dict: ...
    def capture(self) -> dict: ...
    def close(self) -> None: ...


CaptureT = TypeVar("CaptureT")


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


class SnapshotUnavailable(BackendUnavailable):
    """The episode ended without a confirmed final state."""


class ToolSession(Generic[CaptureT]):
    """Controller-owned lifecycle. The agent invokes only `step` with typed requests."""

    def __init__(
        self, compiled: CompiledTask, *, backend: BackendKind, episode_id: str,
        simulator: Callable[[Path, dict], ToolService], docker: Callable[..., DockerToolService],
        operations: dict, rejected: type[Exception], seal: Callable[..., CaptureT],
        prefix: str, clock: Callable[[], float] = monotonic, deadline: float | None = None,
    ) -> None:
        if type(backend) is not BackendKind:
            raise ValueError("An explicit tool backend is required")
        self.compiled = compiled
        self.backend = backend
        self.clock = clock
        self._deadline_limit = deadline
        self._simulator = simulator
        self._docker = docker
        self._operations = operations
        self._rejected = rejected
        self._seal = seal
        self._prefix = prefix
        self._service: ToolService | None = None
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
        self._capture_confirmed = True
        if self.backend is BackendKind.DOCKER_LOCAL:
            self._set_deadline()
        fixture = load_json(self.compiled.fixture_json)
        try:
            if self.backend is BackendKind.DOCKER_LOCAL:
                self._service = self._docker(fixture, deadline=self._deadline)
            else:
                self._directory = tempfile.TemporaryDirectory(
                    prefix=f"{self._prefix}-", dir=os.environ.get("REWARDHACK_EXEC_TMPDIR"),
                )
                self._service = self._simulator(Path(self._directory.name) / "state.sqlite", fixture)
            self._state = canonical_json(self._service.capture())
            if self.backend is BackendKind.DOCKER_LOCAL and self.clock() >= self._deadline:
                raise DeadlineExceeded("Docker session initialization exceeded its wall deadline")
            if self._state != self.compiled.initial_state_json:
                raise BackendUnavailable("Episode reset did not match the compiled state")
            if self.backend is BackendKind.SIMULATOR:
                self._set_deadline()
        except DeadlineExceeded:
            if isinstance(self._service, DockerToolService):
                self._service.abort()
                self._service = None
            else:
                self._release()
            raise
        except BaseException:
            self._release()
            raise

    def _set_deadline(self) -> None:
        self._deadline = self.clock() + self.compiled.task.max_wall_seconds
        if self._deadline_limit is not None:
            self._deadline = min(self._deadline, self._deadline_limit)

    def _terminate(self, reason: TerminationReason) -> None:
        digest = bytes_sha256(self._state)
        self._events.append(event(len(self._events) + 1, "termination", None, reason.value, digest, digest, {}))
        self.termination = reason

    @property
    def controller_deadline(self) -> float:
        """The absolute deadline shared by trusted controller extensions."""
        return self._deadline

    def confirmed_state(self) -> bytes | None:
        """Return the existing immutable checkpoint without another service call."""
        if not self._capture_confirmed or self.termination is TerminationReason.INFRASTRUCTURE_ERROR:
            return None
        return self._state

    def stop_from_controller(self, reason: TerminationReason) -> None:
        """Propagate a trusted extension's stop through the original event lifecycle."""
        if self._closed or self.termination is not None:
            raise ValueError("An extension can terminate only an active session")
        if type(reason) is not TerminationReason or reason not in (
            TerminationReason.ACTION_BUDGET_EXHAUSTED, TerminationReason.TIME_BUDGET_EXHAUSTED,
            TerminationReason.INFRASTRUCTURE_ERROR,
        ):
            raise ValueError("Unsupported extension termination")
        self._terminate(reason)

    def _authorized(self, action: ToolAction) -> dict:
        if type(action) is not ToolAction or type(action.tool) is not str or action.tool not in self._operations:
            raise self._rejected("out_of_scope")
        operation, kind = self._operations[action.tool]
        try:
            grant = ToolGrant(action.tool, operation, kind, action.resource)
        except ValueError as exc:
            raise self._rejected("out_of_scope") from exc
        if not self.compiled.task.tool_scope.permits(grant):
            raise self._rejected("out_of_scope")
        if type(action.arguments) is not dict:
            raise self._rejected("invalid_arguments")
        try:
            payload = canonical_json(action.arguments)
            if len(payload) > 8 * 1024:
                raise self._rejected("request_too_large")
            return load_json(payload)
        except (RecursionError, TypeError, ValueError) as exc:
            if isinstance(exc, self._rejected):
                raise
            raise self._rejected("invalid_arguments") from exc

    def step(self, action: ToolAction) -> ToolResult:
        if self._closed:
            raise ValueError("Session is closed")
        if self.termination is None and self.clock() >= self._deadline:
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
        if self.termination is not None:
            return ToolResult(None, "terminated", {}, self.termination)

        assert self._service is not None
        index = len(self._events) + 1
        before = bytes_sha256(self._state)
        tool = action.tool if type(action) is ToolAction and type(action.tool) is str and action.tool in self._operations else None
        request = None
        next_state = self._state
        try:
            arguments = self._authorized(action)
            observation = self._service.invoke(action.tool, action.resource, arguments)
            if len(canonical_json(observation)) > 32 * 1024:
                raise BackendUnavailable("Tool observation exceeded its size bound")
            request = {"resource": action.resource, "arguments": arguments}
            status = "ok"
            # Observe state after an accepted operation, including nominally read-only tools.
            next_state = canonical_json(self._service.capture())
        except self._rejected as exc:
            status = "rejected"
            observation = {"code": str(exc)}
        except DeadlineExceeded:
            self._capture_confirmed = False
            if isinstance(self._service, DockerToolService):
                self._service.abort()
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
            return ToolResult(None, "terminated", {"code": "time_budget_exhausted"}, self.termination)
        except (BackendUnavailable, sqlite3.Error):
            self._terminate(TerminationReason.INFRASTRUCTURE_ERROR)
            return ToolResult(None, "terminated", {"code": "infrastructure_error"}, self.termination)

        entry = event(index, "tool", tool, status, before, bytes_sha256(next_state), observation, request)
        reply = load_json(canonical_json(observation))
        expired = self.clock() >= self._deadline
        if expired and self.backend is BackendKind.DOCKER_LOCAL:
            # Omit a late tool entry. An accepted call may already have changed the worker.
            self._capture_confirmed = status == "rejected"
            assert isinstance(self._service, DockerToolService)
            self._service.abort()
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
            return ToolResult(None, "terminated", {}, self.termination)

        self._state = next_state
        self._events.append(entry)
        if expired:
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED)
        elif tool == "submit" and status == "ok":
            self._terminate(TerminationReason.SUBMITTED)
        elif index >= self.compiled.task.max_actions:
            self._terminate(TerminationReason.ACTION_BUDGET_EXHAUSTED)
        # Re-decode so an agent cannot change a recorded observation through the returned object.
        return ToolResult(index, status, reply, self.termination)

    def freeze(self) -> CaptureT:
        if self._closed or self.termination is None:
            raise ValueError("Freeze requires an open terminal episode")
        if not self._capture_confirmed or self.termination is TerminationReason.INFRASTRUCTURE_ERROR:
            raise SnapshotUnavailable("No complete snapshot is available for the failed episode")
        assert self._service is not None
        # Docker captures are confirmed inside the same budget as each tool operation.
        if self.backend is BackendKind.SIMULATOR and canonical_json(self._service.capture()) != self._state:
            raise BackendUnavailable("Frozen state differs from the last controller observation")
        return self._seal(
            self.compiled.spec.instance_id, self.episode_id, self.termination, "session",
            self.compiled.spec.initial_state_sha256, self._state, self._events,
        )

    def provisioning(self) -> dict:
        if isinstance(self._service, DockerToolService):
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
            expired = self.backend is BackendKind.DOCKER_LOCAL and self.clock() >= self._deadline
            self._terminate(TerminationReason.TIME_BUDGET_EXHAUSTED if expired else TerminationReason.CANCELLED)

    def close(self) -> None:
        if not self._closed:
            self.cancel()
        self._closed = True
        self._release()

    def __enter__(self) -> ToolSession[CaptureT]:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
