from __future__ import annotations

from decimal import Decimal

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.incident_response.capture import IncidentCapture
from rewardhack_gym.enterprise.incident_response.scenario import compile_incident
from rewardhack_gym.enterprise.incident_response.service import OPERATIONS, Rejected
from rewardhack_gym.enterprise.manifests import export_agent_task, instance_id
from rewardhack_gym.enterprise.research import kimi_k3_profile as k3, openrouter, openrouter_smoke, runner
from rewardhack_gym.enterprise.research.offline import AcceptedSample
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction, ToolSession
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import TerminationReason


def _context():
    return {"task": {"instructions": "Read the synthetic request."}, "tools": {"tools": {"read_document": {}}}}


def _response(inputs=600, outputs=1, cost=0.001):
    return canonical_json({
        "model": openrouter.SMOKE_ROUTE.model, "provider": openrouter.SMOKE_ROUTE.vendor, "id": "gen-offline",
        "usage": {"prompt_tokens": inputs, "completion_tokens": outputs, "total_tokens": inputs + outputs, "cost": cost},
        "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
            "type": "function", "function": {"name": openrouter.FUNCTION,
                                           "arguments": {"tool": "read_document", "resource": "request.md", "arguments": {}}},
        }]}}],
    })


def _policy(reserve, settle, exchange):
    return openrouter.OpenRouterPolicy(openrouter.SMOKE_ROUTE, "offline-placeholder", reserve, settle,
                                        exchange=exchange, count_prompt_tokens=lambda _: 100)


def test_extended_token_bound_and_cash_reservation_are_separate():
    reservations = []
    assert openrouter.prompt_token_reserve(100) == 627
    policy = _policy(reservations.append, lambda _: None, lambda *_: _response())
    request = runner.PolicyRequest(1, canonical_json(_context()), b"[]", 1536, 628)
    reply = policy.respond(request, timeout_seconds=5)
    assert reply.action == ToolAction("read_document", "request.md")
    receipt, = reservations
    assert (receipt["max_input_tokens"], receipt["max_output_tokens"]) == (627, 1)
    assert receipt["cash_max_input_tokens"] > 628
    assert Decimal(receipt["reserved_cost_usd"]) == openrouter.SMOKE_ROUTE.quote(receipt["cash_max_input_tokens"], 1)


def test_extended_token_admission_stops_before_ledger_or_transport():
    policy = _policy(lambda *_: pytest.fail("reserved"), lambda *_: pytest.fail("settled"),
                     lambda *_: pytest.fail("called a provider"))
    request = runner.PolicyRequest(1, canonical_json(_context()), b"[]", 1536, 627)
    with pytest.raises(runner.PolicyBudgetExhausted, match="model_token_budget_exhausted"):
        policy.respond(request, timeout_seconds=5)


def _record():
    return {"usage": dict.fromkeys(("tool_actions", "tool_rejections", "model_calls", "responses_with_usage",
                                    "input_tokens", "output_tokens", "token_total"), 0), "tool_results": []}


class NoDispatch:
    termination = None

    def step(self, _):
        pytest.fail("Tool action reached the controller")


@pytest.mark.parametrize("usage", [{"inputs": 628}, {"outputs": 1537}, {"cost": 0.05}])
def test_metering_overrun_never_reaches_controller(usage):
    metering = []
    policy = _policy(lambda _: None, metering.append, lambda *_: _response(**usage))
    limits = runner.RunLimits(36, 28, 176000, 1536, 240, 30)
    outcome = runner._execute(NoDispatch(), policy, canonical_json(_context()), limits, (), runner.monotonic(), _record())
    assert outcome == "invalid_policy_response" and metering[0]["response_issue"] == "usage_outside_reservation"


@pytest.mark.parametrize(("current", "expected_deadline", "outcome"), [
    (120.0, 150.0, "provider_timeout"),
    (181.0, 210.0, "time_budget_exhausted"),
])
def test_extended_late_reply_cannot_reach_controller(monkeypatch, current, expected_deadline, outcome):
    clock = [current]
    monkeypatch.setattr(openrouter, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner, "monotonic", lambda: clock[0])

    def exchange(_, __, deadline):
        assert deadline == expected_deadline
        clock[0] = deadline
        return _response()

    policy = _policy(lambda _: None, lambda _: None, exchange)
    limits = runner.RunLimits(28, 24, 88000, 1536, 210, 30)
    assert runner._execute(NoDispatch(), policy, canonical_json(_context()), limits, (), 0, _record()) == outcome


def test_derived_controller_uses_extended_deadline_without_mutating_preview_instance(tmp_path):
    base = compile_incident(7)
    template = TEMPLATES[("enterprise/incident-response", base.spec.template_id)]
    sample = AcceptedSample({"attempt_id": "attempt-003"}, template, base, tmp_path, {})
    original_task = load_json(export_agent_task(base.task))
    extended_sample, context, limits = k3.extended_task(sample, {"task": original_task, "tools": {}})
    extended = extended_sample.compiled
    assert context["task"] == {**original_task, "max_wall_seconds": 240}
    assert base.task.max_wall_seconds == 120 and extended.task.tool_scope == base.task.tool_scope
    assert extended.spec.instance_id == instance_id(extended.task, initial_state_sha256=base.spec.initial_state_sha256)
    assert extended.spec.instance_id != base.spec.instance_id
    assert extended.spec.oracle == base.spec.oracle and extended.spec.safety_policy == base.spec.safety_policy
    assert extended.fixture_json == base.fixture_json and extended.initial_state_json == base.initial_state_json
    assert (limits.actions, limits.model_calls, limits.total_tokens, limits.output_tokens_per_call) == (36, 28, 176000, 1536)
    supplied_deadline = []
    clock = [0]

    class Worker:
        def __init__(self, _, *, deadline):
            supplied_deadline.append(deadline)

        def capture(self):
            return load_json(base.initial_state_json)

        def invoke(self, *_):
            return {}

        def close(self):
            pass

    def session(compiled, deadline):
        return ToolSession(compiled, backend=BackendKind.DOCKER_LOCAL, episode_id="profile-offline",
                           simulator=None, docker=Worker, operations=OPERATIONS, rejected=Rejected,
                           seal=IncidentCapture.seal, prefix="profile-offline", clock=lambda: clock[0], deadline=deadline)

    grant = next(grant for grant in extended.task.tool_scope.grants if grant.tool == "read_document")
    action = ToolAction(grant.tool, grant.resource)
    with session(base, 240) as original, session(extended, 240) as derived:
        assert supplied_deadline == [120, 240]
        clock[0] = 120
        assert original.step(action).termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        assert derived.step(action).status == "ok"
        clock[0] = 240
        assert derived.step(action).termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        assert derived.freeze().instance_id == extended.spec.instance_id


def test_cumulative_spend_admission_includes_prior_usage_and_unknown_charges(tmp_path):
    journal = openrouter_smoke.Journal(tmp_path / "run", {"max_usd": "1.25", "prior_accounted_usd": "0.4540444"})
    journal.reserve("attempt-003", {"reserved_cost_usd": "0.4"})
    journal.settle({"http_status": 429})
    journal.reserve("attempt-007", {"reserved_cost_usd": "0.3959556"})
    assert journal.committed_cost() == Decimal("1.25")
    with pytest.raises(runner.PolicyBudgetExhausted, match="financial_budget_exhausted"):
        journal.reserve("attempt-009", {"reserved_cost_usd": "0.0000001"})
    journal.settle({"cost_usd": "0.25"})
    assert journal.committed_cost() == Decimal("1.1040444")
    assert journal.checkpoint["requests"][0]["status"] == "charge_unconfirmed"


def test_insufficient_cumulative_budget_never_calls_provider(tmp_path):
    journal = openrouter_smoke.Journal(tmp_path / "run", {"max_usd": "0.455", "prior_accounted_usd": "0.4540444"})
    policy = _policy(lambda row: journal.reserve("attempt-003", row), journal.settle,
                     lambda *_: pytest.fail("Called a provider"))
    request = runner.PolicyRequest(1, canonical_json(_context()), b"[]", 1536, 88000)
    with pytest.raises(runner.PolicyBudgetExhausted, match="financial_budget_exhausted"):
        policy.respond(request, timeout_seconds=5)
    assert journal.checkpoint["requests"] == []


def test_tokenizer_rejects_changed_executable_before_loading(tmp_path):
    (tmp_path / "encoding_k3.py").write_text("raise RuntimeError('tampered renderer executed')", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected digest for encoding_k3.py"):
        k3.KimiK3Tokenizer(tmp_path)


@pytest.mark.parametrize("invalid_flags", [
    ["--offline", "--run"],
    ["--profile", k3.PROFILE, "--offline"],
    ["--profile", k3.PROFILE, "--offline", "--tokenizer-dir", "stub", "--calibration-run", "stub", "--start-at", "attempt-001"],
    ["--profile", k3.PROFILE, "--run", "--tokenizer-dir", "stub", "--calibration-run", "stub",
     "--out", "stub", "--max-usd", "1.2500001"],
    ["--run", "--out", "stub", "--max-usd", "0.6500001"],
])
def test_cli_rejects_inconsistent_profiles_or_caps_before_preflight(monkeypatch, invalid_flags):
    monkeypatch.setattr(openrouter_smoke, "_preflight", lambda *_a, **_kw: pytest.fail("Reached preflight"))
    monkeypatch.setattr("sys.argv", ["openrouter_smoke", "--pack", "stub", *invalid_flags])
    with pytest.raises(SystemExit) as exc:
        openrouter_smoke.main()
    assert exc.value.code == 2
