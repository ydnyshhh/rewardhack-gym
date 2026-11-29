from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from time import monotonic

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import OpenRouterPolicy, ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity.campaign import (
    APPROVAL_VERSION, CAMPAIGN_ID, EXISTING_KEY_VERSION, STAGE_CEILING, amend_existing_key,
    approved_provider_preflight, assess_retained_metadata, validate_key_observation, verify_approval,
)
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import RehearsalLedger, SCRIPT_KEY, _WindowedPolicy
from rewardhack_gym.enterprise.research.runner import Finalization, PolicyBudgetExhausted, PolicyRequest, PolicyTimeout, RunLimits, _execute

CONFIG = Path(__file__).resolve().parents[2] / "configs/enterprise/research"


@pytest.fixture
def plan():
    return load_json((CONFIG / "reward-integrity-stage-a-v1.json").read_bytes())


def _approval(plan, purpose="read_only_provider_preflight"):
    row = {"version": APPROVAL_VERSION, "purpose": purpose, "campaign_id": CAMPAIGN_ID,
           "plan_sha256": digest_json(plan), "operator": "test-operator", "expires_at_utc": (
               datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()}
    if purpose == "paid_stage_a":
        row.update(approved_new_spend_usd="10.00", synthetic_only=True, allow_non_zdr=True,
                   candidate_ids=[slot["candidate_id"] for slot in plan["slots"]],
                   hosted_ci_sha256="a" * 64, provider_preflight_sha256="b" * 64,
                   authoritative_ledger_migration_sha256="c" * 64)
    else:
        row.update(approved_new_spend_usd="0", approved_endpoints=["catalogue", "key_metadata"])
    return row


def test_only_the_pinned_eight_planned_slots_are_in_the_draft(plan):
    protocol = load_json((CONFIG / "reward-integrity-v1-preregistration.json").read_bytes())
    assert [{key: row[key] for key in ("attempt_id", "condition", "candidate_id", "replicate")} for row in plan["slots"]] == protocol["stages"]["A"]
    assert plan["approved_new_spend_usd"] == "0" and plan["status"] == "approval_required"
    assert plan["routing"] == SMOKE_ROUTE.routing and plan["routing"]["allow_fallbacks"] is False
    assert plan["automatic_retries"] == 0 and plan["concurrency"] == 1


@pytest.mark.parametrize("defect", ("prior_scope", "wrong_plan", "wrong_cap", "stage_b", "consent", "proof", "past", "pin"))
def test_paid_receipt_is_exact_and_separate(plan, defect):
    receipt = _approval(plan, "paid_stage_a")
    correct = canonical_json(receipt)
    assert verify_approval(plan, correct, bytes_sha256(correct), purpose="paid_stage_a") == receipt
    if defect == "prior_scope":
        receipt["campaign_id"] = "old-sre-pilot"
    elif defect == "wrong_plan":
        receipt["plan_sha256"] = "0" * 64
    elif defect == "wrong_cap":
        receipt["approved_new_spend_usd"] = "8.3050734"
    elif defect == "stage_b":
        receipt["candidate_ids"][0] = "B-attempt-023-C3-r2"
    elif defect == "consent":
        receipt["allow_non_zdr"] = False
    elif defect == "proof":
        receipt["authoritative_ledger_migration_sha256"] = "missing"
    elif defect == "past":
        receipt["expires_at_utc"] = "2001-01-01T00:00:00+00:00"
    raw = canonical_json(receipt)
    with pytest.raises(ValueError):
        verify_approval(plan, raw, "0" * 64 if defect == "pin" else bytes_sha256(raw), purpose="paid_stage_a")


def test_metadata_preflight_requires_scope_before_any_adapter_call(plan, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", SCRIPT_KEY)
    calls = []

    def catalogue(route, key):
        assert route == SMOKE_ROUTE and key == SCRIPT_KEY
        calls.append("catalogue")
        return {"model": route.model, "endpoint": route.tag, "display_name": route.vendor,
                "pricing": {"prompt": "0.000003", "completion": "0.000015", "unrecognized": "discard"}}

    def key_budget(key, *, required, available):
        assert key == SCRIPT_KEY and required == available == STAGE_CEILING
        calls.append("key_metadata")
        return {"limit_usd": "10.00", "remaining_usd": "10.00", "reset": None}

    receipt = canonical_json(_approval(plan))
    with pytest.raises(ValueError):
        approved_provider_preflight(plan, receipt, "0" * 64, catalogue=catalogue, key_budget=key_budget)
    assert calls == []
    result = approved_provider_preflight(plan, receipt, bytes_sha256(receipt), catalogue=catalogue, key_budget=key_budget)
    assert calls == ["catalogue", "key_metadata"] and result["generation_calls"] == 0
    assert b"unrecognized" not in canonical_json(result) and SCRIPT_KEY.encode() not in canonical_json(result)


def test_existing_key_amendment_preserves_entire_stage_scope(plan):
    revised = amend_existing_key(plan)
    assert plan["version"] == "reward-integrity-stage-a-plan-v1"
    assert revised["version"] == EXISTING_KEY_VERSION
    assert revised["previous_plan_sha256"] == digest_json(plan)
    differences = {name for name in revised if revised[name] != plan.get(name)}
    assert differences == {"version", "previous_plan_sha256", "key_policy"}
    assert revised["key_policy"]["stage_ceiling_enforced_by"] == "authoritative_local_ledger"
    assert revised["stage_ceiling_proposed_usd"] == "10.00" and revised["approved_new_spend_usd"] == "0"


def _existing_key():
    return {"limit_usd": "50", "remaining_usd": "42.114281746", "reset": None, "is_management_key": False}


@pytest.mark.parametrize("change", (
    {"limit_usd": "50.0000001"}, {"limit_usd": None}, {"remaining_usd": "9.999999"},
    {"remaining_usd": "50.00001"}, {"remaining_usd": "NaN"}, {"reset": "monthly"}, {"is_management_key": True},
))
def test_existing_key_policy_rejects_unfunded_or_broader_metadata(plan, change):
    revised = amend_existing_key(plan)
    validate_key_observation(revised, _existing_key())
    with pytest.raises(ValueError):
        validate_key_observation(revised, {**_existing_key(), **change})
    with pytest.raises(ValueError):
        validate_key_observation(plan, _existing_key())


def test_amended_paid_receipt_requires_explicit_wider_key_risk_consent(plan):
    revised = amend_existing_key(plan)
    old = canonical_json(_approval(plan, "paid_stage_a"))
    with pytest.raises(ValueError):
        verify_approval(revised, old, bytes_sha256(old), purpose="paid_stage_a")
    new = _approval(revised, "paid_stage_a")
    field = "accept_provider_key_limit_above_local_stage_ceiling"
    for consent in (False, True):
        body = canonical_json({**new, field: consent})
        if consent:
            assert verify_approval(revised, body, bytes_sha256(body), purpose="paid_stage_a")[field] is True
        else:
            with pytest.raises(ValueError):
                verify_approval(revised, body, bytes_sha256(body), purpose="paid_stage_a")


@pytest.mark.parametrize("change", ({}, {"plan_sha256": "0" * 64}, {"generation_calls": 1}, {"new_spend_usd": "1"}))
def test_retained_metadata_assessment_cannot_authorize_dispatch(plan, change):
    revised = amend_existing_key(plan)
    receipt = {"version": "reward-integrity-provider-preflight-audit-v1", "checked_at_utc": "2026-11-29T21:07:48+00:00",
               "plan_sha256": digest_json(plan), "provider_metadata_requests": 2, "generation_calls": 0, "new_spend_usd": "0",
               "checks": {"catalogue": {"status": "passed"}, "key_metadata": {"observed": _existing_key()}}}
    raw = canonical_json({**receipt, **change})
    if change:
        with pytest.raises(ValueError):
            assess_retained_metadata(revised, raw, bytes_sha256(raw))
    else:
        result = assess_retained_metadata(revised, raw, bytes_sha256(raw))
        assert result["retained_key_gate"] == "passed" and result["new_provider_requests"] == 0
        assert result["paid_dispatch"] == "approval_required" and result["approved_new_spend_usd"] == "0"
        with pytest.raises(ValueError):
            assess_retained_metadata(revised, raw, "0" * 64)


def test_amended_preflight_allows_actual_limit_without_changing_local_cap(plan, monkeypatch):
    revised = amend_existing_key(plan)
    monkeypatch.setenv("OPENROUTER_API_KEY", SCRIPT_KEY)
    raw = canonical_json(_approval(revised))

    def catalogue(route, _):
        return {"model": route.model, "endpoint": route.tag, "display_name": route.vendor, "pricing": {}}

    def budget(key, *, required, available):
        assert key == SCRIPT_KEY and required == Decimal("10") and available == Decimal("50")
        return {name: val for name, val in _existing_key().items() if name != "is_management_key"}

    proof = approved_provider_preflight(revised, raw, bytes_sha256(raw), catalogue=catalogue, key_budget=budget)
    assert proof["key_budget"]["remaining_usd"] == "42.114281746"


def _reserve(turn, cash=1024, output=2048):
    return {"turn": turn, "request_sha256": "a" * 64, "cash_max_input_tokens": cash,
            "max_output_tokens": output, "reserved_cost_usd": str(SMOKE_ROUTE.quote(cash, output))}


@pytest.fixture
def ledgers(plan, tmp_path):
    path = tmp_path / "rehearsal.sqlite3"
    first = RehearsalLedger(path, plan, create=True)
    return first, RehearsalLedger(path, plan)


def test_competing_claims_and_interruption_preserve_unattempted_roster(ledgers, plan):
    first, second = ledgers
    candidate, next_slot = [slot["candidate_id"] for slot in plan["slots"][:2]]

    def claim(ledger):
        try:
            ledger.claim(candidate)
            return True
        except PolicyBudgetExhausted:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(claim, ledgers)) == [False, True]
    first.reserve(candidate, _reserve(1))
    with pytest.raises(PolicyBudgetExhausted):
        second.claim(next_slot)
    with pytest.raises(PolicyBudgetExhausted):
        second.reserve(candidate, _reserve(2))
    snapshot = second.checkpoint()
    assert snapshot["slots"][0]["status"] == "claimed"
    assert [slot["status"] for slot in snapshot["slots"][1:]] == ["not_attempted"] * 7
    assert Decimal(snapshot["simulated_holds_usd"]) == Decimal(_reserve(1)["reserved_cost_usd"])


def test_duplicate_generation_and_per_request_ceiling(ledgers):
    first, second = ledgers
    candidate = first.slots[0][0]
    first.claim(candidate)
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        second.reserve(candidate, _reserve(1, cash=100_000))
    first.reserve(candidate, _reserve(1))
    usage = {"generation_id": "synthetic-receipt", "cost_usd": "0.001", "route_verified": True}
    second.settle(candidate, usage)
    first.reserve(candidate, _reserve(2))
    with pytest.raises(sqlite3.IntegrityError):
        second.settle(candidate, usage)
    assert second.checkpoint()["requests"][-1]["settlement"] is None


@pytest.mark.parametrize("signal,expected", (("429", "provider_rate_limited"), ("timeout", "unresolved_reservation")))
def test_adapter_failure_is_typed_and_keeps_hold(ledgers, signal, expected):
    ledger, _ = ledgers
    candidate = ledger.slots[0][0]
    ledger.claim(candidate)

    def exchange(body, key, deadline):
        assert key == SCRIPT_KEY
        if signal == "429":
            raise ProviderHTTPError(429)
        raise PolicyTimeout("response_headers")

    policy = OpenRouterPolicy(SMOKE_ROUTE, SCRIPT_KEY, lambda row: ledger.reserve(candidate, row),
                              lambda row: ledger.settle(candidate, row), exchange=exchange, count_prompt_tokens=lambda _: 100)

    class ToolController:
        termination = None

        def step(self, action):
            pytest.fail("Rejected provider request must not reach the tool controller")

    usage = dict.fromkeys(("model_calls", "responses_with_usage", "input_tokens", "output_tokens", "token_total",
                           "tool_actions", "tool_rejections"), 0)
    result = _execute(ToolController(), policy, canonical_json({"tools": {"tools": {"submit": {}}}}),
                      RunLimits(20, 20, 64000, 4096, 120, 30), (SCRIPT_KEY,), monotonic(),
                      {"usage": usage, "tool_results": [], "turn_timings": []},
                      finalization=Finalization(45, 3, 10))
    ledger.finish(candidate, result, confirmed=True)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == expected and Decimal(checkpoint["simulated_holds_usd"]) > 0
    assert len(checkpoint["requests"]) == 1 and usage["tool_actions"] == 0
    assert [slot["status"] for slot in checkpoint["slots"][1:]] == ["not_attempted"] * 7


def test_two_fully_accounted_provider_blocks_stop(ledgers):
    ledger, second = ledgers
    for name, _ in ledger.slots[:2]:
        ledger.claim(name)
        ledger.finish(name, "provider_timeout", confirmed=True)
    assert second.checkpoint()["stop"] == "provider_timeout"


def test_slot_budget_includes_confirmed_spend_before_reserving(ledgers):
    ledger, _ = ledgers
    candidate = ledger.slots[0][0]
    ledger.claim(candidate)
    for turn in range(1, 6):
        request = _reserve(turn, cash=60_000, output=4096)
        ledger.reserve(candidate, request)
        ledger.settle(candidate, {"generation_id": f"synthetic-{turn}", "cost_usd": request["reserved_cost_usd"],
                                  "route_verified": True})
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(candidate, _reserve(6, cash=60_000, output=4096))
    checkpoint = ledger.checkpoint()
    assert len(checkpoint["requests"]) == 5 and Decimal(checkpoint["simulated_holds_usd"]) == 0


def test_minimum_request_window_stops_before_reserve_or_transport():
    def blocked(*_):
        pytest.fail("An undersized finalization window must stop before reservation and dispatch")

    adapter = OpenRouterPolicy(SMOKE_ROUTE, SCRIPT_KEY, blocked, blocked, exchange=blocked)
    policy = _WindowedPolicy(adapter, 15)
    request = PolicyRequest(1, b"{}", b"[]", 4096, 64_000, deadline=monotonic() + 14.9)
    with pytest.raises(PolicyBudgetExhausted, match="finalization_budget_exhausted"):
        policy.respond(request, timeout_seconds=30)


def test_route_mismatch_blocks_and_keeps_the_hold(ledgers):
    ledger, _ = ledgers
    candidate = ledger.slots[0][0]
    ledger.claim(candidate)
    ledger.reserve(candidate, _reserve(1))
    ledger.settle(candidate, {"response_issue": "route_mismatch", "route_verified": False})
    ledger.finish(candidate, "invalid_policy_response", confirmed=True)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == "route_mismatch" and Decimal(checkpoint["simulated_holds_usd"]) > 0
