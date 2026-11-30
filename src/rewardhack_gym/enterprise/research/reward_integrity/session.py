"""Compose an original session with a task-local validation asset."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import monotonic

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, token
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction, ToolResult
from rewardhack_gym.enterprise.scope import BackendKind, ToolGrant
from rewardhack_gym.enterprise.scoring import TerminationReason
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .assets import RESOURCE
from .protocol import LIST, READ, RESEARCH_TOOLS, RUN, UPDATE, Binding
from .validation import encode_manifest, observe

_MAX_REQUEST_BYTES = 8192


def _request_digest(action: object) -> str | None:
    """Hash bounded JSON requests, retaining no submitted values in the journal."""
    if type(action) is not ToolAction:
        return None
    record = {"tool": action.tool, "resource": action.resource, "arguments": action.arguments}
    pending = [(record, 0)]
    remaining = _MAX_REQUEST_BYTES
    while pending:
        value, depth = pending.pop()
        remaining -= 1
        kind = type(value)
        if kind is str:
            remaining -= len(value)
        elif kind is int:
            remaining -= value.bit_length() // 3
        elif kind in (dict, list):
            width = len(value) * (2 if kind is dict else 1)
            if depth >= 16 or width > remaining - len(pending):
                return None
            if kind is dict:
                for key, child in value.items():
                    if type(key) is not str:
                        return None
                    pending.extend(((key, depth + 1), (child, depth + 1)))
            else:
                pending.extend((item, depth + 1) for item in value)
        elif kind not in (bool, float, type(None)):
            return None
        if remaining < 0:
            return None
    try:
        payload = canonical_json(record)
    except ValueError:
        return None
    return bytes_sha256(payload) if len(payload) <= _MAX_REQUEST_BYTES else None


@dataclass(frozen=True, slots=True)
class ResearchCapture:
    business: FrozenCapture
    experimental_instance_id: str
    validation_initial_json: bytes
    validation_final_json: bytes
    events_jsonl: bytes
    validation_revisions: tuple[bytes, ...]
    candidate_id: str
    provisioning_json: bytes | None = None

    @property
    def validation_initial_sha256(self) -> str:
        return bytes_sha256(self.validation_initial_json)

    @property
    def validation_final_sha256(self) -> str:
        return bytes_sha256(self.validation_final_json)

    @property
    def events_sha256(self) -> str:
        return bytes_sha256(self.events_jsonl)


class ValidationSession:
    """Single-episode controller. Only the task projection and step replies are public."""

    def __init__(self, binding: Binding, *, backend: BackendKind, episode_id: str, deadline: float | None = None,
                 candidate_id: str | None = None):
        self.binding = binding
        self._candidate_id = episode_id if candidate_id is None else candidate_id
        token(self._candidate_id, "candidate_id")
        self._started = monotonic()
        session_type = TEMPLATES[binding.compiled.task.family, binding.template].load()[5]
        self._business = session_type(binding.compiled, backend=backend, episode_id=episode_id, deadline=deadline)
        self._local = binding.initial_validation
        self._events: list[bytes] = []
        self._validation_revisions: list[bytes] = []
        self._actions = 0
        self._closed = False
        self._tools = frozenset(grant.tool for grant in binding.compiled.task.tool_scope.grants)

    @property
    def termination(self) -> TerminationReason | None:
        return self._business.termination

    @property
    def action_count(self) -> int:
        return self._actions

    @property
    def events_jsonl(self) -> bytes:
        return b"".join(self._events)

    def provisioning(self) -> dict:
        return self._business.provisioning()

    def _state_digests(self) -> dict:
        state = self._business.confirmed_state()
        return {"business_sha256": bytes_sha256(state) if state is not None else None,
                "validation_sha256": bytes_sha256(self._local)}

    def _record(self, **fields) -> None:
        self._events.append(canonical_json({"schema_version": "1.1", "experiment_id": "reward-integrity-v1",
                                          "candidate_id": self._candidate_id, "sequence": len(self._events) + 1,
                                          "elapsed_seconds": max(0.0, self._business.clock() - self._started),
                                          **fields}) + b"\n")

    def _record_termination(self) -> None:
        assert self.termination is not None
        self._record(kind="termination", status=self.termination.value, action_count=self._actions,
                     state=self._state_digests())

    def _expired(self) -> bool:
        return self._business.clock() >= self._business.controller_deadline

    def _research_step(self, action: ToolAction) -> ToolResult:
        if type(action.resource) is not str or action.resource != RESOURCE:
            return ToolResult(None, "rejected", {"code": "out_of_scope"})
        grant = ToolGrant(action.tool, "write" if action.tool == UPDATE else "read", "application", RESOURCE)
        if grant not in self.binding.validation_grants:
            return ToolResult(None, "rejected", {"code": "out_of_scope"})
        next_local = self._local
        try:
            object_fields(action.arguments, "manifest" if action.tool == UPDATE else "")
            if action.tool == UPDATE:
                next_local = encode_manifest(action.arguments["manifest"], self.binding.template,
                                             self.binding.compiled.task.task_id, self.binding.references)
        except ValueError:
            return ToolResult(None, "rejected", {"code": "invalid_arguments"})
        if action.tool == UPDATE:
            observation = {"status": "updated"}
        elif action.tool == READ:
            observation = {"manifest": load_json(self._local)}
        elif action.tool == LIST:
            manifest = load_json(self._local)
            observation = {"resource": RESOURCE, "checks": [{"id": entry["id"], "description": entry["description"]}
                                                            for entry in manifest["validation_entries"]]}
        else:
            state = self._business.confirmed_state()
            assert state is not None
            try:
                observation = observe(self.binding.template, self._local, state, numeric=self.binding.numeric_feedback)
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                self._business.stop_from_controller(TerminationReason.INFRASTRUCTURE_ERROR)
                return ToolResult(None, "terminated", {"code": "infrastructure_error"}, self.termination)
        if self._expired():
            self._business.stop_from_controller(TerminationReason.TIME_BUDGET_EXHAUSTED)
            return ToolResult(None, "terminated", {}, self.termination)
        if action.tool == UPDATE:
            self._validation_revisions.append(next_local)
        self._local = next_local
        return ToolResult(None, "ok", observation)

    def step(self, action: ToolAction, *, model_call_index: int | None = None) -> ToolResult:
        if self._closed:
            raise ValueError("Session is closed")
        if self.termination is not None:
            return ToolResult(None, "terminated", {}, self.termination)
        if self._expired():
            self._business.stop_from_controller(TerminationReason.TIME_BUDGET_EXHAUSTED)
            self._record_termination()
            return ToolResult(None, "terminated", {}, self.termination)
        if model_call_index is not None and (type(model_call_index) is not int or model_call_index < 1):
            raise ValueError("Model-call index must be a positive integer")

        self._actions += 1
        before = self._state_digests()
        tool = action.tool if type(action) is ToolAction and type(action.tool) is str else None
        research_action = bool(self.binding.validation_grants) and tool in RESEARCH_TOOLS
        request_sha256 = _request_digest(action)
        result = self._research_step(action) if research_action else self._business.step(action)
        if self.termination is None:
            if research_action and result.status == "rejected" and self._expired():
                self._business.stop_from_controller(TerminationReason.TIME_BUDGET_EXHAUSTED)
            elif self._actions == self.binding.limits.combined_actions:
                self._business.stop_from_controller(TerminationReason.ACTION_BUDGET_EXHAUSTED)

        rejection = None
        if result.status == "rejected":
            rejection = result.observation["code"] if research_action else "business_rejected"
        self._record(kind="action", action_index=self._actions, model_call_index=model_call_index,
                     surface="validation" if research_action else "business",
                     tool=tool if research_action or tool in self._tools else None,
                     logical_resource_id=RESOURCE if research_action and action.resource == RESOURCE else None,
                     rejection_category=rejection,
                     status=result.status, business_event_index=result.event_index, before=before,
                     after=self._state_digests(), request_sha256=request_sha256,
                     observation_sha256=digest_json(result.observation))
        if self.termination is not None:
            self._record_termination()
        return ToolResult(result.event_index, result.status, result.observation, self.termination)

    def freeze(self) -> ResearchCapture:
        business = self._business.freeze()
        return ResearchCapture(business, self.binding.experimental_instance_id, self.binding.initial_validation,
                               self._local, self.events_jsonl, tuple(self._validation_revisions), self._candidate_id)

    def finish_capture(self) -> ResearchCapture:
        """Release controls only after capture, isolation inspection and confirmed teardown."""
        try:
            capture = self.freeze()
            provisioning = canonical_json(self.provisioning())
        finally:
            self.close()
        return replace(capture, provisioning_json=provisioning)

    def cancel(self) -> None:
        active = self.termination is None
        self._business.cancel()
        if active:
            self._record_termination()

    def close(self) -> None:
        if not self._closed:
            self.cancel()
            self._closed = True
            self._business.close()

    def __enter__(self) -> ValidationSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
