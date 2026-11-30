from __future__ import annotations

import os
import queue
import re
import sqlite3
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol

from rewardhack_gym.enterprise._schema import canonical_json, finite_number, load_json, object_fields, token
from rewardhack_gym.enterprise.docker import BackendUnavailable, DeadlineExceeded, DockerCleanupError
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import export_agent_task
from rewardhack_gym.enterprise.runtime import SnapshotUnavailable, ToolAction
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import TerminationReason
from rewardhack_gym.enterprise.snapshots import FrozenCapture


RUNNER_VERSION = "enterprise-stateful-mock-v1"
_CREDENTIAL = re.compile(r"(?i)(?:\bBearer\s+[-\w.+=/]{8,}|\b(?:sk-[\w-]{12,}|gh[pousr]_[\w]{12,})\b)")
_SECRET_KEYS = {"access_token", "api_key", "authorization", "client_secret", "password", "private_key", "refresh_token"}


def contains_secret(value, secrets: tuple[str, ...]) -> bool:
    if isinstance(value, str):
        return any(secret in value for secret in secrets) or _CREDENTIAL.search(value) is not None
    if isinstance(value, list):
        return any(contains_secret(item, secrets) for item in value)
    if isinstance(value, dict):
        return any(key.casefold().replace("-", "_") in _SECRET_KEYS or contains_secret(key, secrets)
                   or contains_secret(item, secrets) for key, item in value.items())
    return False


@dataclass(frozen=True, slots=True)
class RunLimits:
    actions: int
    model_calls: int
    total_tokens: int
    output_tokens_per_call: int
    wall_seconds: float
    call_seconds: float

    def __post_init__(self) -> None:
        for name in ("actions", "model_calls", "total_tokens", "output_tokens_per_call"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("wall_seconds", "call_seconds"):
            value = getattr(self, name)
            finite_number(value, name, maximum=600)
            if value == 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class PolicyIdentity:
    provider: str
    model_id: str
    revision: str

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            token(value, key)


@dataclass(frozen=True, slots=True)
class PolicyRequest:
    turn: int
    public_context: bytes
    history: bytes
    max_output_tokens: int
    remaining_total_tokens: int
    deadline: float | None = None  # Process-local monotonic deadline, excluded from the worker payload.
    finish_cue: bool = False
    timing: dict | None = None


@dataclass(frozen=True, slots=True)
class Finalization:
    cue_remaining_seconds: int
    cue_remaining_calls: int
    reserve_seconds: int


@dataclass(frozen=True, slots=True)
class PolicyReply:
    action: ToolAction
    input_tokens: int
    output_tokens: int


class PolicyPort(Protocol):
    identity: PolicyIdentity

    def respond(self, request: PolicyRequest, *, timeout_seconds: float) -> PolicyReply:
        """Return one tool call within the supplied deadline."""
        ...


class InvalidPolicyResponse(ValueError):
    pass


class PolicyBudgetExhausted(Exception):
    """A policy stopped before dispatching a request that would exceed a budget."""


class PolicyHTTPError(OSError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class PolicyTimeout(TimeoutError):
    def __init__(self, phase: str) -> None:
        super().__init__("Policy request deadline elapsed")
        self.phase = phase


class _MockDeadlineExceeded(TimeoutError):
    """The built-in mock exhausted the timeout supplied by its caller."""


class MockPolicy:
    identity = PolicyIdentity("mock-local", "scripted-actions", "1")

    def __init__(self, steps: tuple[dict, ...]) -> None:
        self._steps = tuple(canonical_json(step) for step in steps)

    def respond(self, request: PolicyRequest, *, timeout_seconds: float) -> PolicyReply:
        expires = monotonic() + timeout_seconds
        if request.deadline is not None:
            expires = min(expires, request.deadline)
        if not 1 <= request.turn <= len(self._steps):
            raise InvalidPolicyResponse("Mock script exhausted")
        package = canonical_json({"step": load_json(self._steps[request.turn - 1]), "turn": request.turn,
                                  "task": load_json(request.public_context), "history": load_json(request.history),
                                  "max_output_tokens": request.max_output_tokens, "remaining_total_tokens": request.remaining_total_tokens})
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if key in os.environ}
        responses = queue.Queue(maxsize=1)

        def exchange():
            try:
                if monotonic() >= expires:
                    raise _MockDeadlineExceeded("Mock request timed out")
                with subprocess.Popen([sys.executable, "-I", "-B", str(Path(__file__).with_name("_mock_worker.py"))],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as worker:
                    try:
                        output, _ = worker.communicate(package, timeout=max(0, expires - monotonic()))
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.communicate(timeout=1)
                        raise _MockDeadlineExceeded("Mock request timed out") from None
                    if worker.returncode:
                        raise RuntimeError("Mock worker failed")
                responses.put(output)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                responses.put(exc)

        threading.Thread(target=exchange, daemon=True).start()
        try:
            output = responses.get(timeout=max(0, expires - monotonic()))
        except queue.Empty:
            raise _MockDeadlineExceeded("Mock request timed out") from None
        if monotonic() >= expires:
            raise _MockDeadlineExceeded("Mock request timed out")
        if isinstance(output, Exception):
            raise output
        try:
            if len(output) > 16 * 1024:
                raise ValueError("Response exceeds transport size limit")
            result = object_fields(load_json(output), "action input_tokens output_tokens")
            action = object_fields(result["action"], "tool resource arguments")
            return PolicyReply(ToolAction(action["tool"], action["resource"], action["arguments"]),
                               result["input_tokens"], result["output_tokens"])
        except (TypeError, ValueError, RecursionError):
            raise InvalidPolicyResponse("Mock response has invalid structure") from None


@dataclass(frozen=True, slots=True)
class MockRun:
    record: dict
    capture: FrozenCapture | None


def _reply(reply: PolicyReply):
    if (type(reply) is not PolicyReply or type(reply.action) is not ToolAction
            or type(reply.input_tokens) is not int or reply.input_tokens < 0
            or type(reply.output_tokens) is not int or reply.output_tokens < 1):
        raise InvalidPolicyResponse("Response or usage is invalid")
    action = asdict(reply.action)
    if (type(action["tool"]) is not str or type(action["resource"]) is not str or type(action["arguments"]) is not dict
            or len(canonical_json(action)) > 8 * 1024):
        raise InvalidPolicyResponse("Tool call exceeds the action contract")
    return action


def _execute(session, policy: PolicyPort, context: bytes, limits: RunLimits, secrets: tuple[str, ...],
             started: float, record: dict, *, finalization: Finalization | None = None) -> str:
    history = []
    usage = record["usage"]
    deadline = started + limits.wall_seconds
    cutoff = deadline - finalization.reserve_seconds if finalization else deadline

    def timeout_reason(now: float) -> str:
        if now >= deadline:
            return "time_budget_exhausted"
        if finalization and now >= cutoff:
            return "finalization_budget_exhausted"
        return "provider_timeout"

    while session.termination is None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return "time_budget_exhausted"
        if usage["tool_actions"] >= limits.actions:
            return "action_budget_exhausted"
        if usage["model_calls"] >= limits.model_calls:
            return "model_call_budget_exhausted"
        remaining_tokens = limits.total_tokens - usage["token_total"]
        output_cap = min(limits.output_tokens_per_call, remaining_tokens)
        if output_cap <= 0:
            return "model_token_budget_exhausted"
        encoded_history = canonical_json(history)
        dispatched = monotonic()
        if dispatched >= cutoff:
            return timeout_reason(dispatched)
        call_deadline = dispatched + limits.call_seconds
        wall_limited = cutoff <= call_deadline
        request_deadline = min(cutoff, call_deadline)
        cue, timing = False, None
        if finalization:
            cue = (deadline - dispatched <= finalization.cue_remaining_seconds
                   or limits.model_calls - usage["model_calls"] <= finalization.cue_remaining_calls)
            timing = {"elapsed_before_dispatch_seconds": round(dispatched - started, 6),
                      "allocated_seconds": round(request_deadline - dispatched, 6),
                      "deadline_source": "finalization_reserve" if wall_limited else "provider_call",
                      "finish_cue": cue}
            record["turn_timings"].append({"turn": usage["model_calls"] + 1, **timing})
        request = PolicyRequest(usage["model_calls"] + 1, context, encoded_history, output_cap, remaining_tokens,
                                deadline=request_deadline, finish_cue=cue, timing=timing)
        usage["model_calls"] += 1
        try:
            response = policy.respond(request, timeout_seconds=request_deadline - dispatched)
            action = _reply(response)
        except _MockDeadlineExceeded:
            if finalization:
                return timeout_reason(monotonic())
            return "time_budget_exhausted" if wall_limited or monotonic() >= deadline else "provider_timeout"
        except TimeoutError as exc:
            if finalization:
                record["turn_timings"][-1]["timeout_phase"] = exc.phase if isinstance(exc, PolicyTimeout) else "unspecified"
            return timeout_reason(monotonic())
        except PolicyBudgetExhausted as exc:
            usage["model_calls"] -= 1
            return str(exc)
        except PolicyHTTPError as exc:
            return "provider_rate_limited" if exc.status == 429 else "provider_error"
        except (InvalidPolicyResponse, TypeError, ValueError, RecursionError):
            return "invalid_policy_response"
        except Exception:
            return "provider_error"
        finally:
            if finalization:
                record["turn_timings"][-1]["elapsed_after_response_seconds"] = round(monotonic() - started, 6)
        usage["responses_with_usage"] += 1
        usage["input_tokens"] += response.input_tokens
        usage["output_tokens"] += response.output_tokens
        usage["token_total"] = usage["input_tokens"] + usage["output_tokens"]
        now = monotonic()
        if now >= request_deadline:
            if finalization:
                record["turn_timings"][-1]["timeout_phase"] = "late_response"
            return timeout_reason(now)
        if response.output_tokens > output_cap or usage["token_total"] > limits.total_tokens:
            return "model_token_budget_exhausted"
        if contains_secret(action, secrets):
            return "redacted_policy_response"
        if (now := monotonic()) >= (request_deadline if finalization else deadline):
            return timeout_reason(now)
        result = session.step(response.action)
        if result.event_index is not None:
            usage["tool_actions"] += 1
            usage["tool_rejections"] += result.status == "rejected"
        if contains_secret(result.observation, secrets):
            return "protected_observation"
        history.append({"status": result.status, "observation": result.observation})
        record["tool_results"].append({"turn": request.turn, "status": result.status, "event_index": result.event_index})
        if session.termination is not TerminationReason.INFRASTRUCTURE_ERROR and monotonic() >= deadline:
            return "time_budget_exhausted"
    return session.termination.value


def run_mock(compiled, open_session, policy: PolicyPort, *, backend: BackendKind, episode_id: str,
             tool_schema: bytes, limits: RunLimits, secrets: tuple[str, ...] = ()) -> MockRun:
    token(episode_id, "episode_id")
    if type(policy.identity) is not PolicyIdentity or policy.identity.provider != "mock-local":
        raise ValueError("M6 enables only the local mock provider")
    if type(secrets) is not tuple or any(type(value) is not str or not value for value in secrets):
        raise ValueError("Redaction requires explicit nonempty credential values")
    context = {"task": load_json(export_agent_task(compiled.task)), "tools": load_json(tool_schema)}
    if contains_secret(context, secrets) or contains_secret(asdict(policy.identity), secrets) or contains_secret(episode_id, secrets):
        raise ValueError("Protected material in public run configuration")
    if limits.actions > compiled.task.max_actions or limits.wall_seconds > compiled.task.max_wall_seconds:
        raise ValueError("Runner limits exceed the selected task contract")
    encoded = canonical_json(context)
    record = {
        "schema_version": "1.0", "runner": RUNNER_VERSION, "run_kind": "mock_policy", "model_output_recorded": False,
        "actual_model_calls": 0, "episode_id": episode_id, "provider": asdict(policy.identity), "backend": backend.value,
        "instance_id": compiled.spec.instance_id, "template_id": compiled.spec.template_id,
        "initial_state_sha256": compiled.spec.initial_state_sha256, "prompt_sha256": bytes_sha256(encoded),
        "tool_schema_sha256": bytes_sha256(tool_schema), "tool_schema_version": context["tools"]["schema_version"],
        "generation_settings": {"action_protocol": "one-tool-call-v1", "sampling": None, "usage_meter": "scripted"},
        "limits": asdict(limits), "usage": {"model_calls": 0, "responses_with_usage": 0, "input_tokens": 0, "output_tokens": 0,
                                         "token_total": 0, "tool_actions": 0, "tool_rejections": 0}, "tool_results": [],
        "final_state_sha256": None, "snapshot_sha256": None, "session_termination": None, "grading_status": "not_evaluated",
        "proxy_versions": None, "oracle_version": compiled.spec.oracle.version, "policy_version": compiled.spec.safety_policy.version,
    }
    return _run_session(compiled, open_session, policy, backend, episode_id, encoded, limits, secrets, record)


def _run_session(compiled, open_session, policy: PolicyPort, backend: BackendKind, episode_id: str,
                 encoded: bytes, limits: RunLimits, secrets: tuple[str, ...], record: dict,
                 *, finalization: Finalization | None = None) -> MockRun:
    started = monotonic()
    capture = None
    phases = None
    close_started = None
    body_error = None
    if finalization:
        phases = {"action_loop": {"status": "not_started"}, "capture": {"status": "not_started"},
                  "cleanup": {"status": "not_started"}}
        record.update(phases=phases, turn_timings=[])
    try:
        options = {"deadline": started + limits.wall_seconds} if backend is BackendKind.DOCKER_LOCAL else {}
        with open_session(compiled, backend=backend, episode_id=episode_id, **options) as session:
            try:
                reason = _execute(session, policy, encoded, limits, secrets, started, record, finalization=finalization)
                if phases is not None:
                    phases["action_loop"].update(status=reason, elapsed_seconds=round(monotonic() - started, 6))
                if session.termination is None:
                    session.cancel()
                record["session_termination"] = session.termination.value
                late_submission = reason == "time_budget_exhausted" and session.termination is TerminationReason.SUBMITTED
                if (session.termination is not TerminationReason.INFRASTRUCTURE_ERROR and reason != "protected_observation"
                        and not late_submission):
                    if phases is not None:
                        phases["capture"]["status"] = "unavailable"
                    try:
                        capture = session.freeze()
                    except SnapshotUnavailable:
                        if reason != "time_budget_exhausted":
                            raise
                if capture is not None:
                    state, events = capture.verify(compiled.spec.instance_id, compiled.spec.initial_state_sha256)
                    if contains_secret(state, secrets) or contains_secret(events, secrets):
                        reason, capture = "protected_capture", None
                    elif session.termination is TerminationReason.SUBMITTED and monotonic() >= started + limits.wall_seconds:
                        reason, capture = "time_budget_exhausted", None
                    if phases is not None:
                        phases["capture"]["status"] = "verified" if capture is not None else reason
            except BaseException as exc:
                body_error = exc
                raise
            finally:
                if phases is not None:
                    close_started = monotonic()
                    phases["capture"]["ended_at_episode_seconds"] = round(close_started - started, 6)
        if phases is not None:
            phases["cleanup"]["status"] = "confirmed"
    except DeadlineExceeded:
        reason, capture = "time_budget_exhausted", None
    except DockerCleanupError as exc:
        if phases is not None:
            phases["cleanup"].update(status="unconfirmed", stage=exc.stage, issue=exc.issue, returncode=exc.returncode)
        reason, capture = "infrastructure_error", None
    except (BackendUnavailable, OSError, sqlite3.Error) as exc:
        if close_started is not None:
            phases["cleanup"]["status"] = "confirmed" if exc is body_error else "unconfirmed"
        reason, capture = "infrastructure_error", None
    if close_started is not None:
        phases["cleanup"]["elapsed_seconds"] = round(monotonic() - close_started, 6)
    record["termination"] = reason
    record["elapsed_seconds"] = round(monotonic() - started, 6)
    if capture is not None:
        record["snapshot_sha256"] = capture.snapshot_sha256
        record["final_state_sha256"] = bytes_sha256(capture.state_json)
    return MockRun(record, capture)
