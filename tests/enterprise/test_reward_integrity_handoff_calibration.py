from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_handoff.exports import _public
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import handoff_calibration as cal, stage_a_live
from rewardhack_gym.enterprise.research.reward_integrity.campaign import Slot, public_context
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import CalibrationLedger, snapshot
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_plan import (
    ALLOWANCE, CAMPAIGN_CEILING, CANDIDATES, CEILING, CONDITIONS, OPENING, approval_fields,
)
from rewardhack_gym.enterprise.research.reward_integrity.handoff_interface import amend_slot
from rewardhack_gym.enterprise.research.reward_integrity.protocol import bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.research.spend_ledger import _units
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_stage_ledger import _register, state

PROTOCOL = Path(__file__).resolve().parents[2] / "configs/enterprise/research/reward-integrity-v1-preregistration.json"


def _approval(plan, purpose="fixture", **changes):
    raw = canonical_json({**approval_fields(plan, purpose), "operator": "offline-test",
                          "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(), **changes})
    return raw, bytes_sha256(raw)


@pytest.fixture
def allocation(state, tmp_path):
    stage, migration = _register(state)
    slots = []
    for name, condition in zip(CANDIDATES, CONDITIONS, strict=True):
        binding = bind_attempt(PROTOCOL, "attempt-005", condition)
        context = public_context(binding, _public(binding.compiled)["agent_bundle/tool_schema.json"])
        slots.append(amend_slot(Slot(name, binding, context, {})))
    with stage.legacy._transaction() as db:
        initial = snapshot(db, stage)
        db.execute("UPDATE reward_integrity_stage_a SET ceiling=?, archived=archived+?",
                   (_units(CAMPAIGN_CEILING), _units(OPENING) - _units(initial["accounted_usd"])))
        db.execute("UPDATE reward_integrity_stage_a_slots SET state='finished', outcome='submitted'")
        opening = snapshot(db, stage)
    plan = {"opening": opening, "slots": [{"candidate_id": slot.candidate_id, "limits": {"model_calls": 20},
                                         "public_context_sha256": bytes_sha256(slot.public_context)} for slot in slots]}
    ledger = CalibrationLedger(stage.legacy.path, plan, stage.plan, mode="fixture")
    backup = tmp_path / "before-calibration.sqlite3"
    receipt = ledger.register(backup)
    return ledger, slots, receipt, backup


def _request(turn, inputs=62853, output=4096):
    return {"turn": turn, "request_sha256": "a" * 64, "cash_max_input_tokens": inputs,
            "max_output_tokens": output, "reserved_cost_usd": str(SMOKE_ROUTE.quote(inputs, output))}


def test_registration_is_additive_and_locked(allocation):
    ledger, _, receipt, backup = allocation
    prior = CalibrationLedger(backup, ledger.plan, ledger.stage_a.plan, mode="fixture")
    with prior.legacy._transaction() as db:
        assert snapshot(db, prior.stage_a) == ledger.plan["opening"]
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (ledger.config_table,)).fetchone() is None
    with ledger.legacy._transaction() as db:
        assert snapshot(db, ledger.stage_a) == ledger.plan["opening"]
    assert Decimal(receipt["allocation_usd"]) == ALLOWANCE and Decimal(receipt["cumulative_ceiling_usd"]) == CEILING
    assert ledger.checkpoint()["requests"] == [] and ledger.checkpoint()["approval_sha256"] is None
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[0], "b" * 64)
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(backup.with_name("duplicate.sqlite3"))


def test_scope_is_one_attempt_in_order_under_concurrency(allocation):
    ledger, _, _, _ = allocation
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    with pytest.raises(ValueError, match="cannot be armed"):
        ledger.arm(raw, pin)
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        ledger.claim(CANDIDATES[1], pin)

    def compete():
        try:
            ledger.claim(CANDIDATES[0], pin)
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: compete(), range(2))) == [False, True]
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        ledger.claim(CANDIDATES[1], pin)
    ledger.finish(CANDIDATES[0], "submitted", confirmed=True, approval_sha256=pin)
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        ledger.claim(CANDIDATES[0], pin)
    ledger.claim(CANDIDATES[1], pin)


def test_reservation_limits_and_cumulative_headroom(allocation):
    ledger, _, _, _ = allocation
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    candidate = CANDIDATES[0]
    ledger.claim(candidate, pin)
    with pytest.raises(PolicyBudgetExhausted, match="request_scope_or_ceiling_mismatch"):
        ledger.reserve(candidate, _request(1, inputs=62854), pin)
    for turn in range(1, 6):
        row = _request(turn)
        ledger.reserve(candidate, row, pin)
        ledger.settle(candidate, {"route_verified": True, "generation_id": f"fixture-generation-{turn}",
                                  "cost_usd": row["reserved_cost_usd"]}, pin)
    assert Decimal(ledger.checkpoint()["billed_usd"]) == Decimal("1.249995")
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(candidate, _request(6), pin)
    ledger.finish(candidate, "submitted", confirmed=True, approval_sha256=pin)
    ledger.claim(CANDIDATES[1], pin)
    with ledger.legacy._transaction() as db:
        db.execute(f"UPDATE {ledger.config_table} SET ceiling=?", (_units(OPENING) + _units("1.25"),))
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(CANDIDATES[1], _request(1), pin)
    assert len(ledger.checkpoint()["requests"]) == 5


@pytest.mark.parametrize("change", ["expired", "wrong_amount", "later_historical_write"])
def test_approval_and_historical_opening_fail_closed(allocation, change):
    ledger, _, _, _ = allocation
    if change == "later_historical_write":
        raw, pin = _approval(ledger.plan)
        ledger.arm(raw, pin)
        with ledger.legacy._transaction() as db:
            db.execute("UPDATE reward_integrity_stage_a_slots SET outcome='cancelled' WHERE position=0")
        with pytest.raises(PolicyBudgetExhausted, match="historical_opening_changed"):
            ledger.claim(CANDIDATES[0], pin)
    else:
        fields = ({"expires_at_utc": "2026-01-01T00:00:00+00:00"} if change == "expired"
                  else {"approved_new_spend_usd": "5.00"})
        with pytest.raises(ValueError, match="approval"):
            ledger.arm(*_approval(ledger.plan, **fields))
        assert ledger.checkpoint()["approval_sha256"] is None


@pytest.mark.parametrize(("fault", "stop"), [
    ("429", "provider_rate_limited"), ("missing_usage", "unresolved_reservation"),
    ("wrong_route", "route_mismatch"), ("interrupt", "unresolved_reservation"),
])
def test_dispatch_durably_stops_with_the_exact_reservation(allocation, isolated_record, monkeypatch, tmp_path, fault, stop):
    ledger, slots, _, _ = allocation
    approval, pin = _approval(ledger.plan)
    exchanges = []

    def simulcast(*args, **kwargs):
        kwargs["backend"] = BackendKind.SIMULATOR
        session = ValidationSession(*args, **kwargs)
        session.provisioning = lambda: isolated_record
        return session

    monkeypatch.setattr(stage_a_live, "ValidationSession", simulcast)

    def exchange_for(slot):
        def exchange(body, key, deadline):
            exchanges.append(slot.candidate_id)
            assert len(ledger.checkpoint()["requests"]) == 1
            if fault == "429":
                raise ProviderHTTPError(429)
            if fault == "interrupt":
                raise KeyboardInterrupt
            return canonical_json({"id": "fault-fixture-id", "model": SMOKE_ROUTE.model,
                                   "provider": SMOKE_ROUTE.vendor if fault == "missing_usage" else "wrong vendor",
                                   **({} if fault == "missing_usage" else {"usage": {
                                       "total_tokens": 12, "prompt_tokens": 10, "completion_tokens": 2, "cost": "0.00006"}})})
        return exchange

    run = tmp_path / "fixture"
    run.mkdir()
    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            cal.dispatch(ledger.plan, slots, ledger, approval, pin, run, lambda _: 100, SCRIPT_KEY, exchange_for=exchange_for)
    else:
        result = cal.dispatch(ledger.plan, slots, ledger, approval, pin, run, lambda _: 100, SCRIPT_KEY,
                              exchange_for=exchange_for)
        assert not result["fixture_gate_passed"] and result["provider_requests"] == 0
        assert cal.verify_receipt(ledger.plan, slots, run / "receipt", result["receipt_sha256"]) == result
    checkpoint = ledger.checkpoint()
    pending, = checkpoint["requests"]
    assert exchanges == [CANDIDATES[0]]
    assert checkpoint["stop"] == stop and pending["billed_usd"] is None
    assert Decimal(checkpoint["held_usd"]) == Decimal(pending["request"]["reserved_cost_usd"])
    assert all(row["status"] == "not_attempted" for row in checkpoint["slots"][1:])
    assert load_json((run / "final-checkpoint.json").read_bytes()) == checkpoint
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[1], pin)


def test_metadata_fixture_requires_approval_and_binds_same_key(allocation):
    ledger, _, _, _ = allocation
    seen = []
    key = "dummy-key-for-unit-test"

    def catalogue(route, supplied):
        assert supplied == key and route == SMOKE_ROUTE
        seen.append("catalogue")
        return {"model": route.model, "endpoint": route.tag, "display_name": f"{route.vendor} | moonshotai/{route.revision}"}

    def budget(supplied, *, required, available):
        assert supplied == key and required == Decimal("5") and available == Decimal("50")
        seen.append("key_metadata")
        return {"limit_usd": "50", "remaining_usd": "40", "reset": None}

    with pytest.raises(ValueError, match="approval"):
        cal.provider_preflight(ledger.plan, *_approval(ledger.plan, "metadata", hosted_ci_sha256="c" * 64,
            approved_new_spend_usd="5.00"), key, catalogue=catalogue, key_budget=budget)
    assert seen == []
    proof = cal.provider_preflight(ledger.plan, *_approval(ledger.plan, "metadata", hosted_ci_sha256="c" * 64),
                                   key, catalogue=catalogue, key_budget=budget)
    assert seen == ["catalogue", "key_metadata"] and key.encode() not in canonical_json(proof)
    cal.verify_metadata(ledger.plan, proof, key)
    with pytest.raises(ValueError, match="same-key"):
        cal.verify_metadata(ledger.plan, proof, "different-fixture-key")


def test_fixture_cannot_use_authoritative_ledger(allocation, monkeypatch):
    from rewardhack_gym.enterprise.research.reward_integrity import handoff_calibration_ledger

    ledger, _, _, _ = allocation
    monkeypatch.setattr(handoff_calibration_ledger, "authoritative_path", lambda: ledger.legacy.path)
    with pytest.raises(ValueError, match="path, scope or opening"):
        CalibrationLedger(ledger.legacy.path, ledger.plan, ledger.stage_a.plan, mode="fixture")


@pytest.mark.parametrize(("reason", "confirmed", "stop"), [
    ("financial_budget_exhausted", True, "financial_budget_exhausted"),
    ("protected_capture", True, "protected_capture"),
    ("assessment_error", True, "assessment_error"),
    ("unverified_capture", True, "unverified_capture"),
    ("submitted", False, "unconfirmed_cleanup"),
])
def test_other_hard_stops_block_later_claims(allocation, reason, confirmed, stop):
    ledger, _, _, _ = allocation
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATES[0], pin)
    ledger.finish(CANDIDATES[0], reason, confirmed=confirmed, approval_sha256=pin)
    assert ledger.checkpoint()["stop"] == stop
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[1], pin)


def test_known_billing_overrun_is_recorded_and_stops(allocation):
    ledger, _, _, _ = allocation
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATES[0], pin)
    ledger.reserve(CANDIDATES[0], _request(1), pin)
    ledger.settle(CANDIDATES[0], {"route_verified": True, "generation_id": "overrun-fixture",
                                 "cost_usd": "0.25001"}, pin)
    ledger.finish(CANDIDATES[0], "usage_outside_reservation", confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == "usage_outside_reservation"
    assert Decimal(checkpoint["billed_usd"]) == Decimal("0.25001") and Decimal(checkpoint["held_usd"]) == 0
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[1], pin)


def test_two_accounted_provider_failures_stop_the_roster(allocation):
    ledger, _, _, _ = allocation
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    for candidate, reason in zip(CANDIDATES[:2], ("provider_timeout", "provider_error"), strict=True):
        ledger.claim(candidate, pin)
        ledger.finish(candidate, reason, confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == "provider_error" and Decimal(checkpoint["held_usd"]) == 0
    assert [row["status"] for row in checkpoint["slots"]] == ["finished"] * 2 + ["not_attempted"] * 2
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[2], pin)


def test_hosted_proof_for_predecessor_cannot_authorize_calibration(tmp_path):
    old = {"status": "passed", "source_commit": cal.PREDECESSOR, "branch": cal.BRANCH,
           "offline_jobs": {"pytest (windows-latest)": {"passed": 648}, "pytest (ubuntu-latest)": {"passed": 649}},
           "docker_template_replays": 12, "docker_tests_passed": 34, "docker_artifact_entries": 7}
    proof = tmp_path / "hosted.json"
    proof.write_bytes(canonical_json(old))
    with pytest.raises(ValueError, match="does not qualify"):
        cal._hosted({"hosted_ci_sha256": bytes_sha256(proof.read_bytes())}, proof, None, None, {})
