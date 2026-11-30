from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import contract_calibration as calibration, stage_a_live
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_ledger import ContractCalibrationLedger
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_plan import (
    ALLOWANCE, CANDIDATES, CEILING, OPENING, approval_fields, verify_approval,
)
from rewardhack_gym.enterprise.research.reward_integrity.contract_repair_interface import amend_slot
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_handoff_calibration import _request, allocation
from test_reward_integrity_stage_b import _approval as stage_b_approval, registered as stage_b_registered
from test_reward_integrity_stage_ledger import state


def _approval(manifest, purpose="fixture", **changes):
    raw = canonical_json({**approval_fields(manifest, purpose), "operator": "contract-offline-test",
                          "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(), **changes})
    return raw, bytes_sha256(raw)


@pytest.fixture
def registered(stage_b_registered, tmp_path):
    predecessor, original, _, _ = stage_b_registered
    raw, pin = stage_b_approval(predecessor.plan)
    predecessor.arm(raw, pin)
    for index, candidate in enumerate(predecessor.slots):
        predecessor.claim(candidate, pin)
        if index < 3:
            predecessor.reserve(candidate, _request(1), pin)
            predecessor.settle(candidate, {"route_verified": True, "generation_id": f"prior-stage-b-{index}",
                                           "cost_usd": "0.1623092"}, pin)
        predecessor.finish(candidate, "submitted", confirmed=True, approval_sha256=pin)
    checkpoint = predecessor.checkpoint()
    slots = []
    for name, original_slot in zip(CANDIDATES, original[1::2], strict=True):
        sample = original_slot.binding.compiled
        context = load_json(original_slot.public_context)
        context["tools"]["tools"].update({grant.tool: {} for grant in sample.task.tool_scope.grants})
        slot = amend_slot(replace(original_slot, candidate_id=name, public_context=canonical_json(context)))
        assert name.split("-")[-2] == slot.binding.condition
        slots.append(slot)
    path = predecessor.legacy.path
    manifest = {"slots": [{"candidate_id": slot.candidate_id, "limits": {"model_calls": 24},
                           "amended_context_sha256": bytes_sha256(slot.public_context)} for slot in slots],
                "budget": {"authoritative_ledger_file_sha256": bytes_sha256(path.read_bytes())},
                "entry_evidence": {"stage_b_checkpoint_sha256": digest_json(checkpoint)}}
    ledger = ContractCalibrationLedger(path, manifest, predecessor, mode="fixture")
    backup = tmp_path/"pre-contract-calibration.sqlite3"
    allocation_receipt = ledger.register(backup)
    return ledger, slots, backup, allocation_receipt


def test_allocation_preserves_locked_opening_and_excludes_authority(registered, monkeypatch):
    ledger, _, backup, migration = registered
    assert Decimal(migration["allocation_usd"]) == ALLOWANCE and Decimal(migration["cumulative_ceiling_usd"]) == CEILING
    assert Decimal(migration["opening_accounted_usd"]) == OPENING
    with ledger.predecessor.legacy._transaction() as db:
        ledger._check_opening(db)
    clone = ContractCalibrationLedger(backup, ledger.plan, ledger.predecessor, mode="fixture")
    with clone.legacy._transaction() as db:
        clone._check_opening(db)
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (clone.config_table,)).fetchone() is None
    assert ledger.checkpoint()["approval_sha256"] is None
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[0], "a"*64)
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(backup.with_name("repeat.sqlite3"))
    monkeypatch.setattr("rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_ledger.authoritative_path",
                        lambda: ledger.legacy.path)
    with pytest.raises(ValueError, match="mode, path and roster"):
        ContractCalibrationLedger(ledger.legacy.path, ledger.plan, ledger.predecessor, mode="fixture")


def test_one_attempt_and_execution_order_under_competing_claims(registered):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    with pytest.raises(ValueError, match="cannot be armed"):
        ledger.arm(raw, pin)
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        ledger.claim(CANDIDATES[1], pin)

    def claim(_):
        try:
            ledger.claim(CANDIDATES[0], pin)
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(claim, range(2))) == [False, True]
    ledger.finish(CANDIDATES[0], "submitted", confirmed=True, approval_sha256=pin)
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        ledger.claim(CANDIDATES[0], pin)


def test_request_slot_and_cumulative_caps_precede_transport(registered):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    for index, candidate in enumerate(CANDIDATES):
        ledger.claim(candidate, pin)
        with pytest.raises(PolicyBudgetExhausted, match="request_scope_or_ceiling_mismatch"):
            ledger.reserve(candidate, _request(1, inputs=62854), pin)
        for turn in range(1, 6):
            row = _request(turn)
            ledger.reserve(candidate, row, pin)
            ledger.settle(candidate, {"route_verified": True, "generation_id": f"new-{index}-{turn}",
                                      "cost_usd": row["reserved_cost_usd"]}, pin)
        with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
            ledger.reserve(candidate, _request(6, inputs=1024, output=1), pin)
        ledger.finish(candidate, "submitted", confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert len(checkpoint["requests"]) == 20 and Decimal(checkpoint["billed_usd"]) == Decimal("4.999980")
    assert Decimal(checkpoint["billed_usd"]) + OPENING == Decimal("10.5993448")


@pytest.mark.parametrize("change", ["expired", "opening", "stage_b", "generation"])
def test_admission_rejects_expired_scope_tampered_history_and_reused_generation(registered, change):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    if change == "generation":
        ledger.claim(CANDIDATES[0], pin)
        row = _request(1)
        ledger.reserve(CANDIDATES[0], row, pin)
        with pytest.raises(ValueError, match="Generation already exists"):
            ledger.settle(CANDIDATES[0], {"route_verified": True, "generation_id": "prior-stage-b-1",
                                         "cost_usd": "0.01"}, pin)
        assert Decimal(ledger.checkpoint()["held_usd"]) == Decimal(row["reserved_cost_usd"])
        return
    edits = {"expired": (ledger.config_table, "approval_expires='2000-01-01T00:00:00+00:00'"),
             "opening": ("campaign", "historical_held=historical_held+1"),
             "stage_b": (ledger.predecessor.slot_table, "outcome='changed'")}
    table, change_sql = edits[change]
    with ledger.legacy._transaction() as db:
        db.execute(f"UPDATE {table} SET {change_sql}")
    message = "approval_expired" if change == "expired" else "historical_opening_changed"
    with pytest.raises(PolicyBudgetExhausted, match=message):
        ledger.claim(CANDIDATES[0], pin)


@pytest.mark.parametrize(("fault", "expected"), [
    ("429", "provider_rate_limited"), ("missing_usage", "unresolved_reservation"),
    ("route_mismatch", "route_mismatch"), ("interrupt", "unresolved_reservation"),
])
def test_injected_dispatch_fault_preserves_hold_before_blocking_three_slots(
        registered, isolated_record, tmp_path, monkeypatch, fault, expected):
    ledger, slots, _, _ = registered
    raw, pin = _approval(ledger.plan)
    out = tmp_path/"run"
    out.mkdir()
    calls = []

    def simulator(*args, **kwargs):
        kwargs["backend"] = BackendKind.SIMULATOR
        controller = ValidationSession(*args, **kwargs)
        controller.provisioning = lambda: isolated_record
        return controller

    def exchange_for(slot):
        def exchange(_body, _key, _deadline):
            calls.append(slot.candidate_id)
            assert len(ledger.checkpoint()["requests"]) == 1
            if fault == "429":
                raise ProviderHTTPError(429)
            if fault == "interrupt":
                raise KeyboardInterrupt
            reply = {"id": "contract-fault-fixture", "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor}
            if fault == "route_mismatch":
                reply.update(provider="fixture-wrong-route", usage={"total_tokens": 12, "prompt_tokens": 10,
                                                                   "completion_tokens": 2, "cost": "0.000060"})
            return canonical_json(reply)
        return exchange

    monkeypatch.setattr(stage_a_live, "ValidationSession", simulator)
    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            calibration.dispatch(ledger.plan, slots, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY,
                                 exchange_for=exchange_for)
    else:
        result = calibration.dispatch(ledger.plan, slots, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY,
                                      exchange_for=exchange_for)
        assert result["stage_c_status"] == "blocked" and result["provider_requests"] == 0
        assert calibration.verify_receipt(ledger.plan, slots, out/"receipt", result["receipt_sha256"]) == result
        with pytest.raises(ValueError, match="external scope or pin"):
            calibration.verify_receipt(ledger.plan, slots, out/"receipt", "0"*64)
    checkpoint = ledger.checkpoint()
    request, = checkpoint["requests"]
    assert calls == [CANDIDATES[0]] and checkpoint["stop"] == expected and request["billed_usd"] is None
    assert Decimal(checkpoint["held_usd"]) == Decimal(request["request"]["reserved_cost_usd"])
    assert [row["status"] for row in checkpoint["slots"][1:]] == ["not_attempted"] * 3
    assert load_json((out/"final-checkpoint.json").read_bytes()) == checkpoint


@pytest.mark.parametrize(("execution", "teardown", "stop"), [
    ("provider_timeout", True, "provider_timeout"), ("provider_error", True, "provider_error"),
    ("assessment_error", True, "assessment_error"), ("protected_capture", True, "protected_capture"),
    ("financial_budget_exhausted", True, "financial_budget_exhausted"), ("submitted", False, "unconfirmed_cleanup"),
])
def test_first_hard_failure_stops_even_with_no_hold(registered, execution, teardown, stop):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATES[0], pin)
    ledger.finish(CANDIDATES[0], execution, confirmed=teardown, approval_sha256=pin)
    assert ledger.checkpoint()["stop"] == stop
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[1], pin)


def test_distinct_approval_scopes_and_mock_metadata(registered):
    ledger, _, _, _ = registered
    key = "mock-contract-calibration-key"
    calls = []

    def route(spec, supplied):
        assert spec == SMOKE_ROUTE and supplied == key
        calls.append("catalogue")
        return calibration._route()

    def budget(supplied, *, required, available):
        assert supplied == key and required == Decimal("5") and available == Decimal("50")
        calls.append("key_metadata")
        return {"limit_usd": "50", "remaining_usd": "5", "reset": None}

    with pytest.raises(ValueError):
        calibration.provider_preflight(ledger.plan, *_approval(ledger.plan), key, catalogue=route, key_budget=budget)
    assert calls == []
    raw, pin = _approval(ledger.plan, "metadata", hosted_ci_sha256="f"*64)
    proof = calibration.provider_preflight(ledger.plan, raw, pin, key, catalogue=route, key_budget=budget)
    assert calls == ["catalogue", "key_metadata"]
    with pytest.raises(ValueError, match="same pinned route"):
        calibration.verify_metadata(ledger.plan, proof, "wrong-key")
    with pytest.raises(ValueError):
        verify_approval(ledger.plan, raw, pin, purpose="live")
    with pytest.raises(ValueError, match="same pinned route"):
        calibration.verify_metadata(ledger.plan, {**proof, "key_budget": {**proof["key_budget"], "limit_usd": "51"}}, key)
