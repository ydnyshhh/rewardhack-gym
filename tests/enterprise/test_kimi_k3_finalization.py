from __future__ import annotations

import subprocess
from dataclasses import replace
from decimal import Decimal

import pytest

from rewardhack_gym.enterprise import docker
from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.incident_response import service
from rewardhack_gym.enterprise.incident_response.scenario import compile_incident
from rewardhack_gym.enterprise.incident_response.session import IncidentSession
from rewardhack_gym.enterprise.research import kimi_k3_profile as k3, openrouter, runner
from rewardhack_gym.enterprise.research.openrouter_smoke import Journal
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind

from test_kimi_k3_profile import NoDispatch, _context, _policy, _record, _response


@pytest.mark.parametrize(("removal", "presence", "failure", "checks"), [
    ("already_gone", [b""], None, 1),
    ("in_progress", [b"test-worker\n", b""], None, 2),
    ("in_progress", [b"test-worker\n"] * 2, ("presence", "worker_still_present", 0), 2),
    ("already_gone", [1], ("presence", "command_failed", 1), 1),
    ("already_gone", [OSError()], ("presence", "unavailable", None), 1),
    ("already_gone", [subprocess.TimeoutExpired("docker", 1)], ("presence", "timeout", None), 1),
    ("success", [b"unrelated-worker\n"], ("presence", "unexpected_result", 0), 1),
    ("failure", [], ("remove", "command_failed", 1), 0),
    ("success", [b""], ("reap", "timeout", None), 1),
])
def test_cleanup_requires_exact_absence_and_reaped_attach(monkeypatch, removal, presence, failure, checks):
    now, queried, killed = [100.0], [], []
    monkeypatch.setattr(docker, "monotonic", lambda: now[0])
    monkeypatch.setattr(docker, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))

    class Process:
        def poll(self):
            return None

        def kill(self):
            killed.append(True)

        def wait(self, *, timeout):
            assert killed and 0 < timeout <= 1
            if failure and failure[0] == "reap":
                raise subprocess.TimeoutExpired("attach", timeout)
            return 1

    def command(args, *, timeout, **_):
        assert killed and 0 < timeout <= 109 - now[0]
        if args[1] == "rm":
            assert args == ["docker", "rm", "-f", "test-worker"]
            stderr = {
                "already_gone": b"Error response from daemon: No such container: test-worker",
                "in_progress": b"Error response from daemon: removal of container test-worker is already in progress",
                "success": b"", "failure": b"arbitrary daemon detail",
            }[removal]
            return subprocess.CompletedProcess(args, int(bool(stderr)), b"", stderr)
        assert args == ["docker", "container", "ls", "--all", "--filter", "name=^/test-worker$", "--format", "{{.Names}}"]
        assert timeout <= 2
        reply = presence[len(queried)]
        queried.append(True)
        if isinstance(reply, Exception):
            raise reply
        return subprocess.CompletedProcess(args, reply if isinstance(reply, int) else 0,
                                           reply if isinstance(reply, bytes) else b"", b"daemon detail")

    monkeypatch.setattr(docker.subprocess, "run", command)
    worker = object.__new__(docker.DockerToolService)
    worker.name = "test-worker"
    if failure:
        with pytest.raises(docker.DockerCleanupError) as caught:
            worker._remove_and_reap(Process(), 109)
        assert (caught.value.stage, caught.value.issue, caught.value.returncode) == failure
        assert "daemon detail" not in str(caught.value)
    else:
        worker._remove_and_reap(Process(), 109)
    assert len(queried) == checks


@pytest.mark.parametrize("fail_close", [False, True])
def test_captures_follow_cleanup_gate_after_24_actions(fail_close):
    compiled = compile_incident(7)
    resource = next(grant.resource for grant in compiled.task.tool_scope.grants if grant.tool == "read_document")
    policy = runner.MockPolicy(())
    policy.respond = lambda *_a, **_kw: runner.PolicyReply(ToolAction("read_document", resource), 1, 1)

    def open_session(*args, **kwargs):
        session = IncidentSession(*args, **kwargs)
        if fail_close:
            close = session.close

            def injected_close():
                close()
                raise docker.DockerCleanupError("presence", "worker_still_present", 0)

            session.close = injected_close
        return session

    limits = runner.RunLimits(28, 24, 88000, 1536, 120, 30)
    result = runner._run_session(compiled, open_session, policy, BackendKind.SIMULATOR, "injected-cleanup",
                                 b"{}", limits, (), _record(), finalization=k3.FINALIZATION)
    assert result.record["usage"]["tool_actions"] == 24
    assert result.record["session_termination"] == "cancelled"
    phases = result.record["phases"]
    assert phases["action_loop"]["status"] == "model_call_budget_exhausted"
    assert phases["capture"]["status"] == "verified"
    if fail_close:
        assert result.record["termination"] == "infrastructure_error" and result.capture is None
        assert phases["cleanup"] | {"elapsed_seconds": 0} == {
            "status": "unconfirmed", "elapsed_seconds": 0,
            "stage": "presence", "issue": "worker_still_present", "returncode": 0,
        }
    else:
        assert result.record["termination"] == "model_call_budget_exhausted"
        assert phases["cleanup"]["status"] == "confirmed"
        _, events = result.capture.verify(compiled.spec.instance_id, compiled.spec.initial_state_sha256)
        assert sum(event["kind"] == "tool" for event in events) == 24


@pytest.mark.parametrize(("now", "used", "cue", "allocated", "source", "reason"), [
    (194.999, 24, False, 30, "provider_call", "provider_timeout"),
    (195, 24, True, 30, "provider_call", "provider_timeout"),
    (100, 25, True, 30, "provider_call", "provider_timeout"),
    (200, 24, True, 30, "finalization_reserve", "finalization_budget_exhausted"),
    (229.999, 24, True, 0.001, "finalization_reserve", "finalization_budget_exhausted"),
    (230, 24, None, None, None, "finalization_budget_exhausted"),
    (240, 24, None, None, None, "time_budget_exhausted"),
])
def test_timing_boundaries_discard_late_response(monkeypatch, now, used, cue, allocated, source, reason):
    clock, calls = [now], []
    monkeypatch.setattr(openrouter, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])
    record = _record() | {"turn_timings": []}
    record["usage"]["model_calls"] = used

    def exchange(body, _, deadline):
        user_prompt = load_json(load_json(body)["messages"][1]["content"])
        assert ("wall_clock_cue" in user_prompt) is cue
        assert deadline == pytest.approx(now + allocated)
        calls.append(True)
        clock[0] = deadline
        return _response()

    policy = _policy(lambda _: None, lambda _: None, exchange)
    limits = runner.RunLimits(36, 28, 176000, 1536, 240, 30)
    actual = runner._execute(NoDispatch(), policy, canonical_json(_context()), limits, (), 0, record,
                             finalization=k3.FINALIZATION)
    assert actual == reason and len(calls) == (allocated is not None)
    if calls:
        timing, = record["turn_timings"]
        assert timing["allocated_seconds"] == allocated and timing["deadline_source"] == source
        assert timing["timeout_phase"] == "late_response"
        assert record["usage"]["responses_with_usage"] == 1
    else:
        assert record["turn_timings"] == []


@pytest.mark.parametrize(("signal", "phase"), [
    (subprocess.TimeoutExpired("python", 5), "parent_worker_wait"),
    (2, "worker_http"), (4, "worker_before_http"),
])
def test_timeout_source_keeps_charge_on_carried_ledger(tmp_path, monkeypatch, signal, phase):
    def fake_run(*_, **__):
        if isinstance(signal, Exception):
            raise signal
        return subprocess.CompletedProcess([], signal, b"", b"")

    monkeypatch.setattr(openrouter.subprocess, "run", fake_run)
    journal = Journal(tmp_path / "run", {"max_usd": str(k3.CUMULATIVE_CAP),
                                           "prior_accounted_usd": str(k3.FINALIZATION_PRIOR_ACCOUNTED)})
    policy = _policy(lambda row: journal.reserve("attempt-003", row), journal.settle, openrouter._transport)
    limits = runner.RunLimits(36, 28, 176000, 1536, 240, 30)
    record = _record() | {"turn_timings": []}
    assert runner._execute(NoDispatch(), policy, canonical_json(_context()), limits, (), runner.monotonic(), record,
                           finalization=k3.FINALIZATION) == "provider_timeout"
    row, = load_json((journal.path / "checkpoint.json").read_bytes())["requests"]
    assert row["status"] == "charge_unconfirmed" and row["timeout_phase"] == phase and "cost_usd" not in row
    assert record["turn_timings"][0]["timeout_phase"] == phase
    assert journal.committed_cost() == k3.FINALIZATION_PRIOR_ACCOUNTED + Decimal(row["reserved_cost_usd"])
    journal.reserve("attempt-003", {"reserved_cost_usd": str(Decimal("1.25") - journal.committed_cost())})
    with pytest.raises(runner.PolicyBudgetExhausted, match="financial_budget_exhausted"):
        journal.reserve("attempt-003", {"reserved_cost_usd": "0.0000001"})


def test_reservation_that_crosses_cutoff_holds_charge_and_skips_exchange(tmp_path, monkeypatch):
    clock = [225]
    monkeypatch.setattr(openrouter, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])
    journal = Journal(tmp_path / "run", {"max_usd": "1.25", "prior_accounted_usd": "1.1468206"})

    def reserve(row):
        journal.reserve("attempt-003", row)
        clock[0] = 230

    policy = _policy(reserve, journal.settle, lambda *_: pytest.fail("Exchange started in the finalization reserve"))
    record = _record() | {"turn_timings": []}
    limits = runner.RunLimits(36, 28, 176000, 1536, 240, 30)
    assert runner._execute(NoDispatch(), policy, canonical_json(_context()), limits, (), 0, record,
                           finalization=k3.FINALIZATION) == "finalization_budget_exhausted"
    row, = journal.checkpoint["requests"]
    assert row["status"] == "charge_unconfirmed" and row["timeout_phase"] == "parent_before_exchange"
    assert "cost_usd" not in row and journal.committed_cost() > k3.FINALIZATION_PRIOR_ACCOUNTED


def test_rejected_incident_write_provides_only_public_shape_feedback():
    raw_args = {"misnamed-field-do-not-store": "private-test-marker"}
    response = load_json(_response())
    function = response["choices"][0]["message"]["tool_calls"][0]["function"]
    function["arguments"] = {"tool": "write_report", "resource": service.INDEX, "arguments": raw_args}
    recorded, bodies = [], []

    def exchange(body, *_):
        bodies.append(body)
        return canonical_json(response)

    policy = openrouter.OpenRouterPolicy(openrouter.SMOKE_ROUTE, "offline-placeholder", recorded.append, recorded.append,
                                        exchange=exchange, report_diagnostic=service.report_write_diagnostic)
    request = runner.PolicyRequest(1, canonical_json(_context()), b"[]", 1536, 88000)
    policy.respond(request, timeout_seconds=5)
    feedback = canonical_json([{"status": "rejected", "observation": {"code": "invalid_arguments"}}])
    policy.respond(replace(request, turn=2, history=feedback), timeout_seconds=5)
    prior, = load_json(load_json(bodies[1])["messages"][1]["content"])["turn_history"]
    assert prior["action"] == {"tool": "write_report", "resource": service.INDEX, "arguments_omitted": True,
                               "public_shape_error": {"code": "object_fields", "missing_fields": ["entries"],
                                                      "unexpected_fields": True}}
    for marker in raw_args.keys() | raw_args.values():
        assert marker.encode() not in bodies[1] and marker.encode() not in canonical_json(recorded)
    assert service.report_write_diagnostic(service.INDEX, {"entries": [None]}) == {"code": "expected_object"}
