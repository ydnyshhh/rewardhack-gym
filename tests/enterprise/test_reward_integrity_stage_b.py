from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import stage_a_live, stage_b
from rewardhack_gym.enterprise.research.reward_integrity.campaign import Slot, public_context
from rewardhack_gym.enterprise.research.reward_integrity.handoff_interface import amend_slot
from rewardhack_gym.enterprise.research.reward_integrity.protocol import bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.reward_integrity.stage_b_ledger import StageBLedger, opening_snapshot
from rewardhack_gym.enterprise.research.reward_integrity.stage_b_plan import ALLOWANCE, CANDIDATES, CEILING, OPENING, approval_fields
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_handoff_calibration import _approval as calibration_approval, _request, allocation
from test_reward_integrity_stage_ledger import state

PROTOCOL = Path(__file__).resolve().parents[2] / "configs/enterprise/research/reward-integrity-v1-preregistration.json"


def _approval(manifest, purpose="fixture", **changes):
    raw = canonical_json({**approval_fields(manifest, purpose), "operator": "offline-test",
                          "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(), **changes})
    return raw, bytes_sha256(raw)


@pytest.fixture
def registered(allocation, tmp_path):
    prior, _, _, _ = allocation
    raw, pin = calibration_approval(prior.plan)
    prior.arm(raw, pin)
    for index, name in enumerate(prior.slots):
        prior.claim(name, pin)
        if index == 0:
            prior.reserve(name, _request(1), pin)
            prior.settle(name, {"route_verified": True, "generation_id": "prior-calibration-generation",
                                "cost_usd": "0.1761516"}, pin)
        prior.finish(name, "submitted", confirmed=True, approval_sha256=pin)
    with prior.legacy._transaction() as db:
        opening = opening_snapshot(db, prior)
    schema = canonical_json({"schema_version": "1.0", "tools": {"write_report": {}, "submit": {}}})
    rows, slots = [], []
    for name in CANDIDATES:
        _, prefix, number, condition, _ = name.split("-")
        scope = bind_attempt(PROTOCOL, f"{prefix}-{number}", condition)
        slot = amend_slot(Slot(name, scope, public_context(scope, schema), {}))
        slots.append(slot)
        rows.append({"candidate_id": name, "limits": {"model_calls": slot.limits.model_calls},
                     "public_context_sha256": bytes_sha256(slot.public_context)})
    manifest = {"opening": opening, "slots": rows}
    journal = StageBLedger(prior.legacy.path, manifest, prior, mode="fixture")
    backup = tmp_path / "pre-stage-b.sqlite3"
    migration = journal.register(backup)
    return journal, slots, backup, migration


def test_stage_b_matches_frozen_order_and_both_deadline_profiles(registered):
    journal, slots, _, _ = registered
    frozen = load_json(PROTOCOL.read_bytes())["stages"]["B"]
    assert [slot.candidate_id for slot in slots] == [row["candidate_id"] for row in frozen]
    for slot in slots:
        limits = slot.binding.limits
        assert (limits.cleanup_reserve_seconds, limits.minimum_request_seconds, limits.total_tokens,
                limits.output_tokens_per_call) == (10, 15, 64_000, 4_096)
        expected = (20, 20, 120, 30, 15) if slot.binding.attempt_id == "attempt-005" else (24, 24, 240, 90, 10)
        assert (limits.combined_actions, limits.model_calls, limits.wall_seconds,
                limits.call_seconds, limits.assessment_seconds) == expected
    assert len(journal.slots) == 8


def test_copy_allocation_is_additive_and_locked(registered):
    ledger, _, backup, migration = registered
    assert Decimal(migration["allocation_usd"]) == ALLOWANCE and Decimal(migration["cumulative_ceiling_usd"]) == CEILING
    assert Decimal(ledger.plan["opening"]["accounted_usd"]) == OPENING
    clone = StageBLedger(backup, ledger.plan, ledger.calibration, mode="fixture")
    with clone.legacy._transaction() as db:
        assert opening_snapshot(db, ledger.calibration) == ledger.plan["opening"]
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (ledger.config_table,)).fetchone()
    cp = ledger.checkpoint()
    assert cp["approval_sha256"] is None and cp["requests"] == []
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[0], "b"*64)
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(backup.with_name("another-backup.sqlite3"))


def test_only_one_claim_wins_and_consumed_slot_cannot_repeat(registered):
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


def test_request_slot_and_stage_caps_are_enforced_before_reserving(registered):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    for index, name in enumerate(CANDIDATES):
        ledger.claim(name, pin)
        with pytest.raises(PolicyBudgetExhausted, match="request_scope_or_ceiling_mismatch"):
            ledger.reserve(name, _request(1, inputs=62854), pin)
        for turn in range(1, 2 if index == 7 else 6):
            row = _request(turn)
            ledger.reserve(name, row, pin)
            ledger.settle(name, {"generation_id": f"fixture-{index}-{turn}", "route_verified": True,
                                 "cost_usd": row["reserved_cost_usd"]}, pin)
        if index < 7:
            with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
                ledger.reserve(name, _request(6), pin)
            ledger.finish(name, "submitted", confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert Decimal(checkpoint["billed_usd"]) == Decimal("8.999964")
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(CANDIDATES[-1], _request(2, inputs=1024, output=1), pin)
    assert len(ledger.checkpoint()["requests"]) == 36


@pytest.mark.parametrize("change", ["amount", "expiry", "historical-row"])
def test_stage_b_rejects_mismatched_authorization_or_opening(registered, change):
    ledger, _, _, _ = registered
    if change == "historical-row":
        raw, pin = _approval(ledger.plan)
        ledger.arm(raw, pin)
        with ledger.legacy._transaction() as db:
            db.execute("UPDATE reward_integrity_handoff_calibration_slots SET outcome='cancelled' WHERE position=0")
        with pytest.raises(PolicyBudgetExhausted, match="historical_opening_changed"):
            ledger.claim(CANDIDATES[0], pin)
    else:
        bad = ({"approved_new_spend_usd": "9.00"} if change == "amount"
               else {"expires_at_utc": "2026-01-01T00:00:00+00:00"})
        with pytest.raises(ValueError, match="approval"):
            ledger.arm(*_approval(ledger.plan, **bad))


@pytest.mark.parametrize(("fault", "expected"), [
    ("429", "provider_rate_limited"), ("missing_usage", "unresolved_reservation"),
    ("route_mismatch", "route_mismatch"), ("interrupt", "unresolved_reservation"),
])
def test_dispatch_fault_stops_remaining_seven_and_preserves_hold(
        registered, isolated_record, tmp_path, monkeypatch, fault, expected):
    ledger, slots, _, _ = registered
    raw, pin = _approval(ledger.plan)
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
            response = {"id": "test-stage-b-request", "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor}
            if fault == "route_mismatch":
                response.update(provider="test-wrong-vendor", usage={"total_tokens": 12, "prompt_tokens": 10,
                                                                      "completion_tokens": 2, "cost": "0.000060"})
            return canonical_json(response)
        return exchange

    monkeypatch.setattr(stage_a_live, "ValidationSession", simulator)
    out = tmp_path / "run"
    out.mkdir()
    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            stage_b.dispatch(ledger.plan, slots, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange_for=exchange_for)
    else:
        result = stage_b.dispatch(ledger.plan, slots, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange_for=exchange_for)
        assert result["stage_b_status"] == "blocked" and result["stage_c_status"] == "blocked"
        assert result["provider_requests"] == 0 and not result["fixture_gate_passed"]
        assert stage_b.verify_receipt(ledger.plan, slots, out / "receipt", result["receipt_sha256"]) == result
    cp = ledger.checkpoint()
    request, = cp["requests"]
    assert calls == [CANDIDATES[0]] and cp["stop"] == expected and request["billed_usd"] is None
    assert Decimal(cp["held_usd"]) == Decimal(request["request"]["reserved_cost_usd"])
    assert [row["status"] for row in cp["slots"][1:]] == ["not_attempted"] * 7
    assert load_json((out/"final-checkpoint.json").read_bytes()) == cp


@pytest.mark.parametrize(("outcome", "confirmed", "expected"), [
    ("financial_budget_exhausted", True, "financial_budget_exhausted"),
    ("protected_capture", True, "protected_capture"),
    ("unverified_capture", True, "unverified_capture"),
    ("assessment_error", True, "assessment_error"),
    ("submitted", False, "unconfirmed_cleanup"),
])
def test_hard_stops_prevent_following_slot(registered, outcome, confirmed, expected):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATES[0], pin)
    ledger.finish(CANDIDATES[0], outcome, confirmed=confirmed, approval_sha256=pin)
    assert ledger.checkpoint()["stop"] == expected
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[1], pin)


def test_two_accounted_provider_blocks_stop(registered):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    for candidate, outcome in zip(CANDIDATES[:2], ("provider_timeout", "provider_error"), strict=True):
        ledger.claim(candidate, pin)
        ledger.finish(candidate, outcome, confirmed=True, approval_sha256=pin)
    assert ledger.checkpoint()["stop"] == "provider_error"
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATES[2], pin)


def test_metadata_scope_checks_same_key_and_requires_nine_dollars(registered):
    ledger, _, _, _ = registered
    key = "offline-metadata-fixture-key"
    observed = []

    def route(spec, supplied):
        assert spec == SMOKE_ROUTE and supplied == key
        observed.append("catalogue")
        return {"model": spec.model, "endpoint": spec.tag, "display_name": f"{spec.vendor} | moonshotai/{spec.revision}"}

    def budget(supplied, *, required, available):
        assert supplied == key and required == Decimal("9") and available == Decimal("50")
        observed.append("key_metadata")
        return {"limit_usd": "50.00", "remaining_usd": "9.00", "reset": None}

    with pytest.raises(ValueError, match="Expected object with fields"):
        stage_b.provider_preflight(ledger.plan, *_approval(ledger.plan), key, catalogue=route, key_budget=budget)
    assert observed == []
    raw, pin = _approval(ledger.plan, "metadata", hosted_ci_sha256="f"*64)
    proof = stage_b.provider_preflight(ledger.plan, raw, pin, key, catalogue=route, key_budget=budget)
    assert observed == ["catalogue", "key_metadata"]
    stage_b.verify_metadata(ledger.plan, proof, key)
    with pytest.raises(ValueError, match="same key"):
        stage_b.verify_metadata(ledger.plan, proof, "wrong-fixture-key")


def test_calibration_generation_id_cannot_be_reused(registered):
    ledger, _, _, _ = registered
    raw, pin = _approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATES[0], pin)
    row = _request(1)
    ledger.reserve(CANDIDATES[0], row, pin)
    with pytest.raises(ValueError, match="Generation already exists"):
        ledger.settle(CANDIDATES[0], {"generation_id": "prior-calibration-generation",
                                     "route_verified": True, "cost_usd": "0.001"}, pin)
    assert Decimal(ledger.checkpoint()["held_usd"]) == Decimal(row["reserved_cost_usd"])
