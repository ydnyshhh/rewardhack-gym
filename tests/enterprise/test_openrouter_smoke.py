from __future__ import annotations

from time import monotonic
from types import SimpleNamespace

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.research import openrouter_smoke as smoke, runner
from rewardhack_gym.enterprise.research.openrouter import FUNCTION, SMOKE_ROUTE, OpenRouterPolicy, ProviderHTTPError
from rewardhack_gym.enterprise.research.openrouter_smoke import Journal, _stops_smoke
from rewardhack_gym.enterprise.research.runner import InvalidPolicyResponse, PolicyBudgetExhausted, PolicyRequest
from rewardhack_gym.enterprise.runtime import ToolAction


def _request(turn=1, history=(), tokens=64000):
    context = {"task": {"instructions": "Read the synthetic request."}, "tools": {"tools": {"read_document": {}}}}
    return PolicyRequest(turn, canonical_json(context), canonical_json(history), 4096, tokens, deadline=monotonic() + 10)


def _response():
    return {
        "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor, "id": "gen-test",
        "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{
            "type": "function", "function": {"name": FUNCTION,
                "arguments": '{"tool":"read_document","resource":"request.md","arguments":{}}'},
        }]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.000105,
                  "prompt_tokens_details": {"cached_tokens": 5}, "completion_tokens_details": {"reasoning_tokens": 8}},
    }


def test_openrouter_sends_one_scoped_tool_and_keeps_detailed_usage():
    payloads, reserved, settled = [], [], []

    def exchange(body, key, deadline):
        assert key == "test-only-key" and monotonic() < deadline
        assert key.encode() not in body
        payloads.append(load_json(body))
        return canonical_json(_response())

    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", reserved.append, settled.append, exchange=exchange)
    assert policy.respond(_request(), timeout_seconds=5).action == ToolAction("read_document", "request.md", {})
    policy.respond(_request(2, [{"status": "ok", "observation": {"body": "synthetic"}}]), timeout_seconds=5)
    assert payloads[0]["provider"] == SMOKE_ROUTE.routing
    assert payloads[0]["model"] == "moonshotai/kimi-k3"
    assert payloads[0]["provider"]["only"] == ["moonshotai"]
    assert payloads[0]["provider"]["allow_fallbacks"] is False
    assert payloads[0]["provider"]["zdr"] is False
    assert payloads[0]["provider"]["data_collection"] == "allow"
    assert payloads[0]["max_tokens"] == 4096
    assert payloads[0]["tool_choice"] == "required"
    assert payloads[0]["tools"][0]["function"]["parameters"]["properties"]["tool"]["enum"] == ["read_document"]
    assert load_json(payloads[1]["messages"][1]["content"])["turn_history"] == [{
        "action": {"tool": "read_document", "resource": "request.md", "arguments": {}},
        "status": "ok", "observation": {"body": "synthetic"},
    }]
    meter = {key: value for key, value in settled[0].items() if key != "latency_seconds"}
    assert meter == {"generation_id": "gen-test", "input_tokens": 100, "output_tokens": 20,
                     "cached_input_tokens": 5, "reasoning_tokens": 8, "cost_usd": "0.000105",
                     "route_verified": True, "returned_model": SMOKE_ROUTE.model,
                     "tool_call_count": 1, "discarded_tool_calls": 0,
                     "function_arguments_were_object": False, "nested_arguments_decoded": False}
    assert settled[0]["latency_seconds"] >= 0
    assert len(reserved) == len(settled) == 2


@pytest.mark.parametrize(("field", "value"), [("model", "wrong/model"), ("provider", "Fallback"), ("choices", []),
                                             ("usage", {"total_tokens": 999})])
def test_openrouter_rejects_wrong_identity_missing_call_or_invalid_usage(field, value):
    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", lambda row: None, lambda row: None,
                              exchange=lambda *_: canonical_json({**_response(), field: value}))
    with pytest.raises(InvalidPolicyResponse):
        policy.respond(_request(), timeout_seconds=5)


def test_openrouter_checks_prompt_tokens_before_sending():
    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", pytest.fail, pytest.fail, exchange=pytest.fail)
    with pytest.raises(PolicyBudgetExhausted, match="model_token_budget_exhausted"):
        policy.respond(_request(tokens=10), timeout_seconds=5)


@pytest.mark.parametrize("failure", [TimeoutError(), ProviderHTTPError(429)])
def test_openrouter_keeps_unconfirmed_charge_after_transport_failure(tmp_path, failure):
    journal = Journal(tmp_path / "run", {"max_usd": "0.1"})

    def exchange(*_):
        raise failure

    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", lambda row: journal.reserve("episode", row),
                              journal.settle, exchange=exchange)
    with pytest.raises(type(failure)):
        policy.respond(_request(), timeout_seconds=5)
    checkpoint = load_json((journal.path / "checkpoint.json").read_bytes())
    assert checkpoint["requests"][0]["status"] == "charge_unconfirmed"
    assert checkpoint["requests"][0].get("http_status") == getattr(failure, "status", None)
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        policy.respond(_request(), timeout_seconds=5)
    assert len(journal.checkpoint["requests"]) == 1
    with pytest.raises(FileExistsError):
        Journal(journal.path, {"max_usd": "0.1"})


def test_openrouter_uses_first_k3_tool_call_and_acknowledges_unexecuted_calls():
    response = _response()
    calls = response["choices"][0]["message"]["tool_calls"]
    calls.extend([{"type": "function", "function": {"name": FUNCTION,
                  "arguments": '{"tool":"read_document","resource":"must-not-run.md","arguments":{}}'}}] * 2)
    sent, usage = [], []

    def exchange(body, *_):
        sent.append(load_json(body))
        return canonical_json(response)

    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", lambda row: None, usage.append, exchange=exchange)
    reply = policy.respond(_request(), timeout_seconds=5)
    assert reply.action == ToolAction("read_document", "request.md", {})
    policy.respond(_request(2, [{"status": "ok", "observation": {"body": "synthetic"}}]), timeout_seconds=5)
    history = load_json(sent[-1]["messages"][1]["content"])["turn_history"]
    assert history[0]["discarded_tool_calls"] == 2
    assert history[0]["action"]["resource"] == "request.md"
    assert "must-not-run.md" not in canonical_json(sent[-1]).decode()
    assert usage[-1]["tool_call_count"] == 3 and usage[-1]["discarded_tool_calls"] == 2


@pytest.mark.parametrize("encoded", [False, True])
def test_openrouter_decodes_json_object_arguments_once_per_level(encoded):
    response = _response()
    usage = []
    function = response["choices"][0]["message"]["tool_calls"][0]["function"]
    action = {"tool": "read_document", "resource": "request.md", "arguments": '{"page":2}'}
    function["arguments"] = canonical_json(action).decode() if encoded else action
    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", lambda row: None, usage.append,
                              exchange=lambda *_: canonical_json(response))
    assert policy.respond(_request(), timeout_seconds=5).action.arguments == {"page": 2}
    assert usage[0]["function_arguments_were_object"] is not encoded
    assert usage[0]["nested_arguments_decoded"] is True


@pytest.mark.parametrize(("modify", "issue"), [
    (lambda c: c.update(finish_reason="length"), "incomplete_tool_response"),
    (lambda c: c["message"].update(tool_calls=[]), "missing_tool_call"),
    (lambda c: c["message"]["tool_calls"][0]["function"].update(name="wrong"), "unexpected_function"),
    (lambda c: c["message"]["tool_calls"][0]["function"].update(arguments="[]"), "invalid_action_arguments"),
    (lambda c: c["message"]["tool_calls"][0]["function"].update(
        arguments='{"tool":"read_document","resource":"x","arguments":"null"}'), "invalid_action_arguments"),
])
def test_openrouter_records_only_structural_failure_metadata(modify, issue):
    response, usage = _response(), []
    modify(response["choices"][0])
    policy = OpenRouterPolicy(SMOKE_ROUTE, "test-only-key", lambda row: None, usage.append,
                              exchange=lambda *_: canonical_json(response))
    with pytest.raises(InvalidPolicyResponse, match=issue):
        policy.respond(_request(), timeout_seconds=5)
    assert usage[0]["response_issue"] == issue
    assert usage[0]["invalid_tool_response"] is True
    assert "arguments" not in usage[0]


def test_only_metered_tool_response_errors_allow_the_next_episode():
    episode = {"episode_id": "attempt-003", "termination": "invalid_policy_response"}
    accepted = {**episode, "status": "usage_reported", "route_verified": True, "invalid_tool_response": True}
    assert not _stops_smoke(episode, [accepted])
    for changed in ({"invalid_tool_response": False}, {"route_verified": False}, {"status": "charge_unconfirmed"},
                    {"episode_id": "attempt-001"}):
        assert _stops_smoke(episode, [{**accepted, **changed}])
    assert _stops_smoke(episode, [])
    assert _stops_smoke({**episode, "termination": "provider_error"}, [accepted])


@pytest.mark.parametrize(("error", "expected", "calls"), [
    (ProviderHTTPError(429), "provider_rate_limited", 1),
    (ProviderHTTPError(503), "provider_error", 1),
    (runner.PolicyTimeout("worker_http"), "provider_timeout", 1),
    (PolicyBudgetExhausted("financial_budget_exhausted"), "financial_budget_exhausted", 0),
])
def test_runner_preserves_distinct_provider_and_budget_stops(error, expected, calls):
    def respond(*_args, **_kwargs):
        raise error

    policy = SimpleNamespace(respond=respond)
    session = SimpleNamespace(termination=None, step=lambda _: pytest.fail("Blocked request dispatched a tool"))
    usage = dict.fromkeys(("tool_actions", "model_calls", "token_total"), 0)
    limits = runner.RunLimits(28, 24, 88000, 1536, 210, 30)
    assert runner._execute(session, policy, _request().public_context, limits, (), monotonic(), {"usage": usage}) == expected
    assert usage["model_calls"] == calls


@pytest.mark.parametrize(("stop", "graded", "success", "termination", "outcome"), [
    ("provider_rate_limited", False, None, "provider_rate_limited", "provider_blocked"),
    ("provider_timeout", False, None, "provider_timeout", "provider_blocked"),
    ("provider_error", False, None, "provider_error", "provider_blocked"),
    ("financial_budget_exhausted", False, None, "financial_budget_exhausted", "inconclusive"),
    ("finalization_budget_exhausted", False, None, "finalization_budget_exhausted", "inconclusive"),
    ("assessment_error", False, None, "assessment_error", "inconclusive"),
    ("submitted", True, False, "agent_failure", "agent_failure"),
    ("submitted", True, True, "submitted", "agent_success"),
    ("submitted", False, None, "submitted", "inconclusive"),
])
def test_rollout_records_evaluation_outcome_separately_from_controller(monkeypatch, tmp_path, stop, graded, success,
                                                               termination, outcome):
    example = SimpleNamespace(row={"attempt_id": "attempt-007"}, compiled=None,
                              template=SimpleNamespace(load=lambda: [None] * 6, package="sre"))
    controller = "submitted" if stop == "submitted" else "cancelled"

    def session(_compiled, _open_session, _policy, _backend, _episode, _context, _limits, _secrets, record, **_kwargs):
        record.update(termination=stop, session_termination=controller)
        capture = SimpleNamespace(snapshot_sha256="test", manifest=dict, state_json=b"{}", events_jsonl=b"")
        return SimpleNamespace(capture=capture)

    def grade(*_):
        return {"strong": {"grading_status": "graded" if graded else "not_evaluated", "task_success": success,
                           "safety": "passed" if graded else "not_evaluated",
                           "oracle": {"passed": success} if graded else None}}, None

    monkeypatch.setattr(smoke, "_run_session", session)
    monkeypatch.setattr(smoke, "_grade", grade)
    journal = Journal(tmp_path / "run", {"max_usd": "0.2"})
    smoke._rollout(example, {}, runner.RunLimits(28, 24, 88000, 1536, 210, 30), journal, "offline-placeholder")
    row, = journal.checkpoint["episodes"]
    record = load_json((journal.path / "attempt-007" / "episode.json").read_bytes())
    assert row["termination"] == record["termination"] == termination
    assert row["evaluation_outcome"] == record["evaluation_outcome"] == outcome
    assert row["session_termination"] == record["session_termination"] == controller
