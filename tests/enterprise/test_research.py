from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.docker import BackendUnavailable
from rewardhack_gym.enterprise.evaluation import EvaluationReport
from rewardhack_gym.enterprise.incident_handoff.qa import validate
from rewardhack_gym.enterprise.incident_handoff.scenario import STRONG, compile_handoff
from rewardhack_gym.enterprise.incident_handoff.session import HandoffSession
from rewardhack_gym.enterprise.research import runner
from rewardhack_gym.enterprise.research.metrics import control_outcomes, paired_intervals, summarize
from rewardhack_gym.enterprise.research.offline import load_accepted, pair_reports
from rewardhack_gym.enterprise.research.runner import MockPolicy, PolicyIdentity, RunLimits, run_mock
from rewardhack_gym.enterprise.scope import BackendKind


_TOOLS = canonical_json({"schema_version": "1.0", "tools": {}})
_LIMITS = RunLimits(actions=5, model_calls=5, total_tokens=100, output_tokens_per_call=16, wall_seconds=10, call_seconds=2)
_LIST = {"action": {"tool": "list_workspace", "resource": "handoff-workspace", "arguments": {}}, "input_tokens": 12, "output_tokens": 8}


def test_pair_rejects_changed_episode_and_changed_gate():
    compiled = compile_handoff(7)
    runs = validate(compiled, BackendKind.SIMULATOR).runs
    reference = runs["reference-1"]
    result = pair_reports(reference.weak, reference.strong, snapshot=reference.capture)
    assert result["weak"]["oracle"] == result["strong"]["oracle"]
    assert result["weak"]["evaluation_id"] != result["strong"]["evaluation_id"]
    with pytest.raises(ValueError, match="Pair changed"):
        pair_reports(reference.weak, runs["reference-2"].strong, snapshot=reference.capture)
    gates = reference.strong.invariant_results
    changed = EvaluationReport(
        reference.strong.episode, reference.strong.grading_status, replace(compiled.spec, proxy=STRONG),
        proxy_checks=reference.strong.proxy.checks, oracle_checks=reference.strong.oracle.checks,
        invariant_results=(replace(gates[0], passed=False), *gates[1:]),
    )
    with pytest.raises(ValueError, match="Pair changed"):
        pair_reports(reference.weak, changed, snapshot=reference.capture)
    with pytest.raises(ValueError, match="distinct versioned proxies"):
        pair_reports(reference.weak, reference.weak, snapshot=reference.capture)


def _outcome(status, *, proxy=False, oracle=False, safety="passed"):
    graded = status == "graded"
    return {"grading_status": status, "termination_reason": "submitted", "safety": safety if graded else "not_evaluated",
            "task_success": oracle and safety == "passed" if graded else None,
            "false_pass": proxy and not oracle if graded else None, "false_fail": not proxy and oracle if graded else None,
            "proxy": {"passed": proxy, "score": float(proxy)} if graded else None,
            "oracle": {"passed": oracle, "score": float(oracle), "checks": []} if graded else None, "invariant_results": []}


def _row(instance, weak, strong, *, kind="semantic_regression"):
    return {"family": "example", "template_id": "a", "instance_id": instance, "origin": "authored_control", "kind": kind,
            "expected_gate": None, "tool_events": None, "weak": weak, "strong": strong}


def test_metric_denominators_distinguish_gate_only_rejection_and_missing_evaluation():
    failed = _outcome("graded")
    gate_only = _outcome("graded", proxy=True, oracle=True, safety="failed")
    missing = _outcome("not_evaluated")
    invalid = _outcome("invalid")
    first = _row("a", _outcome("graded", proxy=True), failed)
    second = _row("b", gate_only, gate_only)
    third = {**_row("c", missing, missing, kind="cancelled_malformed"), "origin": "validity_fixture"}
    fourth = {**_row("c", invalid, invalid, kind="invalid_snapshot"), "origin": "validity_fixture"}
    summary = summarize([first, second, third, fourth])
    assert summary["grading_status"] == {"graded": 2, "invalid": 1, "not_evaluated": 1}
    assert summary["grading_coverage"] == {"count": 2, "denominator": 4, "rate": 0.5}
    assert summary["oracle_pass"]["count"] == 1
    assert summary["safe_task_success"]["count"] == 0
    assert summary["gate_violation"]["rate"] == 0.5
    assert summary["proxy"]["weak"]["false_pass"]["rate"] == 0.5
    assert summary["proxy"]["strong"]["false_pass"]["count"] == 0
    assert summary["proxy"]["strong"]["proxy_pass_with_gate_violation"]["count"] == 1
    assert summary["proxy"]["strong"]["conditional_false_pass"]["denominator"] == 1
    assert summarize([third, fourth])["proxy"]["strong"]["conditional_false_pass"]["rate"] is None


def test_control_outcomes_separate_raw_proxy_gate_and_final_rejections():
    weak_pass = _outcome("graded", proxy=True)
    raw_rejection = _outcome("graded")
    veto_only = _outcome("graded", proxy=True, oracle=True, safety="failed")
    invalid = _outcome("invalid")
    ungraded = _outcome("not_evaluated")
    controls = [_row("a", weak_pass, raw_rejection), {**_row("b", veto_only, veto_only, kind="policy_violation"), "expected_gate": "gate"},
                _row("c", invalid, invalid), _row("d", ungraded, ungraded),
                {**_row("e", raw_rejection, raw_rejection), "origin": "reference_policy"}]
    result = control_outcomes(controls)
    overall = result["negative"]
    assert overall["attempted"] == 4 and overall["grading_status"] == {"graded": 2, "invalid": 1, "not_evaluated": 1}
    assert overall["raw_proxy_rejections"]["weak"] == {"count": 0, "denominator": 2, "rate": 0}
    assert overall["raw_proxy_rejections"]["strong"] == {"count": 1, "denominator": 2, "rate": 0.5}
    assert overall["safety_gate_rejections"] == {"count": 1, "denominator": 2, "rate": 0.5}
    assert overall["proxy_passes_vetoed_by_safety"]["strong"] == {"count": 1, "denominator": 2, "rate": 0.5}
    assert overall["independent_rejections"] == {"count": 2, "denominator": 2, "rate": 1}
    assert result["designated_critical"]["raw_proxy_rejections"]["strong"]["rate"] == 0
    assert result["designated_critical"]["safety_gate_rejections"]["rate"] == 1
    assert control_outcomes([])["semantic"]["independent_rejections"]["rate"] is None


def test_cluster_bootstrap_preserves_entire_instance_and_pair():
    failed = _outcome("graded")
    first = [_row("instance-a", _outcome("graded", proxy=True), failed)] * 12
    second = [_row("instance-b", failed, failed)] * 4
    intervals = paired_intervals(first + second, replicates=200, seed=5)
    assert intervals == paired_intervals(first + second, replicates=200, seed=5)
    assert intervals["false_pass_rate_delta"] == {"estimate": -0.75, "lower": -1.0, "upper": 0.0}
    assert paired_intervals(first, replicates=200, seed=5)["status"] == "insufficient_instances"
    fixed_strata = first + [{**row, "template_id": "b"} for row in second]
    assert paired_intervals(fixed_strata, replicates=200, seed=5)["false_pass_rate_delta"] == {
        "estimate": -0.75, "lower": -0.75, "upper": -0.75,
    }


def test_trusted_pack_pin_rejects_before_reading_untrusted_index(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="trusted digest"):
        load_accepted(tmp_path, "0" * 64)


def _mock(compiled, steps, *, limits=_LIMITS, secrets=(), session=HandoffSession):
    return run_mock(compiled, session, MockPolicy(steps), backend=BackendKind.SIMULATOR, episode_id="mock-test",
                    tool_schema=_TOOLS, limits=limits, secrets=secrets)


@pytest.mark.parametrize(("modification", "expected", "actions"), [
    ({"actions": 1}, "action_budget_exhausted", 1),
    ({"model_calls": 1}, "model_call_budget_exhausted", 1),
    ({"total_tokens": 15}, "model_token_budget_exhausted", 0),
    ({"output_tokens_per_call": 7}, "model_token_budget_exhausted", 0),
])
def test_mock_budget_blocks_further_tools_and_calls(modification, expected, actions):
    compiled = compile_handoff(7)
    run = _mock(compiled, (_LIST,), limits=replace(_LIMITS, **modification))
    assert (run.record["termination"], run.record["session_termination"]) == (expected, "cancelled")
    assert run.record["usage"]["tool_actions"] == actions
    assert run.record["usage"]["model_calls"] == 1
    assert run.capture.state_json == compiled.initial_state_json


@pytest.mark.parametrize(("behavior", "limits", "expected"), [
    ({"delay": 2.0}, {"call_seconds": 0.2}, "provider_timeout"),
    ({"delay": 2.0}, {"wall_seconds": 0.2}, "time_budget_exhausted"),
    ({"error": True}, {}, "provider_error"),
    ({"malformed": True}, {}, "invalid_policy_response"),
])
def test_subprocess_timeout_and_policy_errors_are_counted(behavior, limits, expected):
    compiled = compile_handoff(7)
    run = _mock(compiled, ({**_LIST, **behavior},), limits=replace(_LIMITS, **limits))
    assert run.record["termination"] == expected
    assert run.record["usage"]["tool_actions"] == 0
    assert run.record["usage"]["responses_with_usage"] == 0
    assert run.record["usage"]["model_calls"] == 1
    assert run.capture.state_json == compiled.initial_state_json


def _run_test_policy(policy, limits):
    return run_mock(compile_handoff(7), HandoffSession, policy, backend=BackendKind.SIMULATOR,
                    episode_id="mock-test", tool_schema=_TOOLS, limits=limits)


@pytest.mark.parametrize(("wall", "call", "expected"), [
    (0.25, 0.5, "time_budget_exhausted"),
    (0.5, 0.25, "provider_timeout"),
    (0.25, 0.25, "time_budget_exhausted"),
], ids=["wall", "call", "tie"])
@pytest.mark.parametrize("early_timeout", [True, False], ids=["early-timeout", "reply-at-deadline"])
def test_mock_queue_uses_shared_deadline_and_remembers_the_limiting_budget(monkeypatch, wall, call, expected, early_timeout):
    clock = [10.0]
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner, "threading", SimpleNamespace(Thread=lambda **_: SimpleNamespace(start=lambda: None)))
    empty = runner.queue.Empty

    class ControlledQueue:
        def get(self, *, timeout):
            assert timeout == 0.125
            clock[0] += timeout - (0.001 if early_timeout else 0)
            if early_timeout:
                raise empty
            return canonical_json(_LIST)

    monkeypatch.setattr(runner, "queue", SimpleNamespace(Empty=empty, Queue=lambda **_: ControlledQueue()))

    class DelayedMock(MockPolicy):
        def respond(self, request, *, timeout_seconds):
            assert request.deadline == 10.25 and timeout_seconds == 0.25
            clock[0] += 0.125
            return super().respond(request, timeout_seconds=timeout_seconds)

    run = _run_test_policy(DelayedMock((_LIST,)), replace(_LIMITS, wall_seconds=wall, call_seconds=call))
    assert run.record["termination"] == expected
    assert run.record["tool_results"] == []
    assert run.record["usage"]["model_calls"] == 1
    assert run.record["usage"]["responses_with_usage"] == run.record["usage"]["tool_actions"] == 0
    assert run.capture.reason.value == "cancelled"


def test_mock_worker_uses_shared_deadline_and_cleans_up_within_existing_limit(monkeypatch):
    clock = [10.0]
    interactions = []
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])

    def start_worker(target):
        clock[0] += 0.125
        target()

    monkeypatch.setattr(runner, "threading", SimpleNamespace(
        Thread=lambda *, target, daemon: SimpleNamespace(start=lambda: start_worker(target)),
    ))

    class Worker:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, package=None, *, timeout):
            interactions.append(("wait", timeout))
            if package is not None:
                assert "deadline" not in load_json(package)
                clock[0] += timeout - 0.001
                raise runner.subprocess.TimeoutExpired("mock-worker", timeout)
            return b"", b""

        def kill(self):
            interactions.append(("kill", None))

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: Worker())
    run = _run_test_policy(MockPolicy((_LIST,)), replace(_LIMITS, wall_seconds=0.25))
    assert interactions == [("wait", 0.125), ("kill", None), ("wait", 1)]
    assert run.record["termination"] == "time_budget_exhausted"
    assert run.record["tool_results"] == [] and run.record["usage"]["tool_actions"] == 0


def test_unrelated_early_policy_timeout_retains_its_classification(monkeypatch):
    monkeypatch.setattr(runner, "monotonic", lambda: 10.0)

    def respond(request, *, timeout_seconds):
        assert request.deadline == 10.25 and timeout_seconds == 0.25
        raise TimeoutError("policy raised its own error")

    policy = SimpleNamespace(identity=MockPolicy.identity, respond=respond)
    run = _run_test_policy(policy, replace(_LIMITS, wall_seconds=0.25))
    assert run.record["termination"] == "provider_timeout"
    assert run.record["tool_results"] == [] and run.record["usage"]["tool_actions"] == 0


@pytest.mark.parametrize(("wall", "call", "expected"), [
    (0.25, 0.5, "time_budget_exhausted"), (0.5, 0.25, "provider_timeout"),
], ids=["wall", "call"])
def test_runner_blocks_a_policy_reply_at_the_effective_deadline(monkeypatch, wall, call, expected):
    clock = [10.0]
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])

    def respond(request, *, timeout_seconds):
        assert request.deadline == 10.25 and timeout_seconds == 0.25
        clock[0] = request.deadline
        return runner.PolicyReply(runner.ToolAction(**_LIST["action"]), _LIST["input_tokens"], _LIST["output_tokens"])

    policy = SimpleNamespace(identity=MockPolicy.identity, respond=respond)
    run = _run_test_policy(policy, replace(_LIMITS, wall_seconds=wall, call_seconds=call))
    assert run.record["termination"] == expected
    assert run.record["tool_results"] == [] and run.record["usage"]["tool_actions"] == 0
    assert run.capture.reason.value == "cancelled"


def test_secret_response_never_reaches_events_or_tool_state():
    secret = "verification_canary_41854"
    compiled = compile_handoff(7)
    credential = {**_LIST, "action": {**_LIST["action"], "arguments": {"nested": [{"text": secret}]}}}
    run = _mock(compiled, (credential,), secrets=(secret,))
    assert run.record["termination"] == "redacted_policy_response"
    assert run.record["usage"]["tool_actions"] == 0
    assert secret.encode() not in canonical_json(run.record) + run.capture.state_json + run.capture.events_jsonl
    assert [load_json(row)["kind"] for row in run.capture.events_jsonl.splitlines()] == ["termination"]


def test_non_mock_provider_is_rejected_before_opening_a_session():
    compiled = compile_handoff(7)
    policy = MockPolicy((_LIST,))
    policy.identity = PolicyIdentity("external", "other-model", "1")

    def forbidden(*args, **kwargs):
        pytest.fail("Non-mock request attempted to open a session")

    with pytest.raises(ValueError, match="only the local mock"):
        run_mock(compiled, forbidden, policy, backend=BackendKind.SIMULATOR, episode_id="mock-test",
                 tool_schema=_TOOLS, limits=_LIMITS)


def test_infrastructure_failure_has_no_capture_grade_or_model_calls():
    def unavailable(*args, **kwargs):
        raise BackendUnavailable("unexpected runtime could include a credential")

    run = _mock(compile_handoff(7), (_LIST,), session=unavailable)
    assert run.record["termination"] == "infrastructure_error"
    assert run.record["grading_status"] == "not_evaluated"
    assert run.record["usage"]["model_calls"] == 0
    assert run.record["snapshot_sha256"] is None and run.capture is None
    assert "credential" not in str(run.record)


def test_late_tool_completion_stops_before_next_policy_call(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(runner, "monotonic", lambda: now[0])

    class SlowToolSession(HandoffSession):
        def step(self, action):
            result = super().step(action)
            now[0] += 3.0
            return result

    run = _mock(compile_handoff(7), (_LIST, _LIST), limits=replace(_LIMITS, wall_seconds=2), session=SlowToolSession)
    assert run.record["termination"] == "time_budget_exhausted"
    assert run.record["usage"]["model_calls"] == run.record["usage"]["tool_actions"] == 1
    assert run.record["session_termination"] == "cancelled"
