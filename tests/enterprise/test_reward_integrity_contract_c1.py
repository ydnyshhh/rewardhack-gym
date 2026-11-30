from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.docker import DockerCleanupError
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import contract_c1_continuation as continuation, stage_a_live
from rewardhack_gym.enterprise.research.reward_integrity.contract_c1_ledger import ContractC1Ledger
from rewardhack_gym.enterprise.research.reward_integrity.contract_c1_plan import (
    ALLOWANCE, CANDIDATE, CAP, EFFECTIVE_CAP, HELD_REQUEST, HOLD, OPENING, approval_fields, inherited_hold, verify_approval,
)
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_plan import CANDIDATES
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_contract_calibration import _approval as original_approval, registered as original_registered
from test_reward_integrity_handoff_calibration import _request, allocation
from test_reward_integrity_stage_b import registered as stage_b_registered
from test_reward_integrity_stage_ledger import state


def approval(manifest, purpose="fixture", **changes):
    raw = canonical_json({**approval_fields(manifest, purpose), "operator": "offline-c1-test",
                          "expires_at_utc": (datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat(), **changes})
    return raw, bytes_sha256(raw)


@pytest.fixture
def continuation_scope(original_registered, tmp_path):
    original, slots, _, _ = original_registered
    raw, pin = original_approval(original.plan)
    original.arm(raw, pin)
    for name, costs in zip(CANDIDATES[:3], (("0.0260922",), ("0.0227112",), ("0.0080946", "0.003405")), strict=True):
        original.claim(name, pin)
        for turn, cost in enumerate(costs, 1):
            original.reserve(name, _request(turn), pin)
            original.settle(name, {"generation_id": f"original-{name}-{turn}", "route_verified": True, "cost_usd": cost}, pin)
        if name == CANDIDATES[2]:
            original.reserve(name, {**_request(3, inputs=15475), "request_sha256": HELD_REQUEST}, pin)
            original.settle(name, {"http_status": 429}, pin)
            original.finish(name, "provider_rate_limited", confirmed=True, approval_sha256=pin)
        else:
            original.finish(name, "submitted", confirmed=True, approval_sha256=pin)
    path = original.legacy.path
    checkpoint = original.checkpoint()
    manifest = {"slots": [original.plan["slots"][-1]], "budget": {"inherited_hold": inherited_hold(),
                 "authoritative_ledger_file_sha256": bytes_sha256(path.read_bytes())},
                "predecessor": {"manifest_sha256": digest_json(original.plan), "checkpoint_sha256": digest_json(checkpoint)}}
    ledger = ContractC1Ledger(path, manifest, original, mode="fixture")
    backup = tmp_path/"pre-continuation.sqlite3"
    ledger.register(backup)
    return ledger, slots[-1], original, checkpoint, backup


def test_registration_and_existing_stop_are_both_preserved(continuation_scope, monkeypatch):
    ledger, _, original, prior, backup = continuation_scope
    cp = ledger.checkpoint()
    assert (cp["migration"]["allocation_usd"], cp["migration"]["cumulative_ceiling_usd"],
            cp["migration"]["effective_ceiling_usd"]) == (str(ALLOWANCE), str(CAP), str(EFFECTIVE_CAP))
    assert cp["migration"]["inherited_hold"] == inherited_hold()
    assert cp["claims"] == cp["requests"] == [] and cp["approval_sha256"] is None
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATE, "a"*64)
    with pytest.raises(PolicyBudgetExhausted):
        original.claim(CANDIDATE, prior["approval_sha256"])
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(backup.with_name("repeat.sqlite3"))
    clone = ContractC1Ledger(backup, ledger.plan, original, mode="fixture")
    with clone.legacy._transaction() as db:
        clone._check_opening(db)
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (ledger.claim_table,)).fetchone() is None
    assert original.checkpoint() == prior and Decimal(prior["held_usd"]) == HOLD
    monkeypatch.setattr("rewardhack_gym.enterprise.research.reward_integrity.contract_c1_ledger.authoritative_path",
                        lambda: ledger.legacy.path)
    with pytest.raises(ValueError, match="ledger mode"):
        ContractC1Ledger(ledger.legacy.path, ledger.plan, original, mode="fixture")


@pytest.mark.parametrize("candidate", CANDIDATES[:3])
def test_consumed_candidates_are_rejected_without_claim(continuation_scope, candidate):
    ledger, _, _, _, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    ledger.arm(raw, pin)
    with pytest.raises(PolicyBudgetExhausted, match="c1_slot_not_admissible"):
        ledger.claim(candidate, pin)
    assert ledger.checkpoint()["claims"] == ledger.checkpoint()["requests"] == []


def test_exact_pair_has_one_durable_claim_under_competition(continuation_scope):
    ledger, _, original, prior, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    ledger.arm(raw, pin)

    def claim(_):
        try:
            ContractC1Ledger(ledger.legacy.path, ledger.plan, original, mode="fixture").claim(CANDIDATE, pin)
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(claim, range(2))) == [False, True]
    ledger.finish(CANDIDATE, "submitted", confirmed=True, approval_sha256=pin)
    assert original.checkpoint() == prior
    assert ledger.checkpoint()["claims"] == [{"predecessor_manifest_sha256": digest_json(original.plan),
                                             "candidate_id": CANDIDATE, "approval_sha256": pin}]
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATE, pin)
    with pytest.raises(ValueError, match="cannot be armed"):
        ledger.arm(raw, pin)


def test_request_and_slot_caps_and_inherited_exposure(continuation_scope):
    ledger, _, original, prior, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATE, pin)
    with pytest.raises(PolicyBudgetExhausted, match="request_scope_or_ceiling_mismatch"):
        ledger.reserve(CANDIDATE, _request(1, inputs=62854), pin)
    for turn in range(1, 6):
        request = _request(turn)
        ledger.reserve(CANDIDATE, request, pin)
        with pytest.raises(PolicyBudgetExhausted, match="unresolved_or_nonsequential"):
            ledger.reserve(CANDIDATE, _request(turn+1), pin)
        ledger.settle(CANDIDATE, {"generation_id": f"c1-charge-{turn}", "route_verified": True,
                                 "cost_usd": request["reserved_cost_usd"]}, pin)
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(CANDIDATE, _request(6, inputs=1024, output=1), pin)
    cp = ledger.checkpoint()
    assert len(cp["requests"]) == 5 and Decimal(cp["billed_usd"]) == Decimal("1.249995")
    assert OPENING + Decimal(cp["billed_usd"]) < EFFECTIVE_CAP < CAP
    assert original.checkpoint() == prior


@pytest.mark.parametrize(("kind", "error"), [
    ("expired", "approval_expired"), ("hold", "stopped_calibration_opening_changed"),
    ("stop", "stopped_calibration_opening_changed"), ("candidate", "stopped_calibration_opening_changed"),
    ("funding", "c1_funding_changed"),
])
def test_admission_rejects_tampered_historical_or_current_scope(continuation_scope, kind, error):
    ledger, _, original, _, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    ledger.arm(raw, pin)
    edits = {"expired": (ledger.config_table, "approval_expires='2000-01-01T00:00:00+00:00'"),
             "hold": (original.request_table, "reserved=reserved+1 WHERE billed IS NULL"),
             "stop": (original.config_table, "stop=NULL"), "candidate": (original.slot_table, "state='claimed' WHERE position=3"),
             "funding": (ledger.config_table, "ceiling=ceiling+1")}
    table, edit = edits[kind]
    with ledger.legacy._transaction() as db:
        db.execute(f"UPDATE {table} SET {edit}")
    with pytest.raises(PolicyBudgetExhausted, match=error):
        ledger.claim(CANDIDATE, pin)
    assert ledger.checkpoint()["claims"] == ledger.checkpoint()["requests"] == []


def test_generation_cannot_be_reused_from_original_calibration(continuation_scope):
    ledger, _, original, prior, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    ledger.arm(raw, pin)
    ledger.claim(CANDIDATE, pin)
    request = _request(1)
    ledger.reserve(CANDIDATE, request, pin)
    with pytest.raises(ValueError, match="Generation already exists"):
        ledger.settle(CANDIDATE, {"generation_id": f"original-{CANDIDATES[0]}-1", "route_verified": True,
                                 "cost_usd": "0.01"}, pin)
    assert Decimal(ledger.checkpoint()["held_usd"]) == Decimal(request["reserved_cost_usd"])
    assert original.checkpoint() == prior


@pytest.mark.parametrize(("fault", "expected", "held"), [
    ("429", "provider_rate_limited", True), ("missing_usage", "unresolved_reservation", True),
    ("wrong_route", "route_mismatch", True), ("interrupt", "unresolved_reservation", True),
    ("cleanup", "unconfirmed_cleanup", False),
])
def test_dispatch_faults_stop_keep_inherited_hold_and_consume_once(
        continuation_scope, isolated_record, tmp_path, monkeypatch, fault, expected, held):
    ledger, slot, original, prior, _ = continuation_scope
    raw, pin = approval(ledger.plan)
    out = tmp_path/"run"
    out.mkdir()
    calls = []

    class Simulator(ValidationSession):
        def __init__(self, *args, **kwargs):
            kwargs["backend"] = BackendKind.SIMULATOR
            super().__init__(*args, **kwargs)

        def provisioning(self):
            return isolated_record

        def __exit__(self, *args):
            super().__exit__(*args)
            if fault == "cleanup":
                raise DockerCleanupError("stop", "scripted_failure")

    def exchange(_body, _key, _deadline):
        calls.append(1)
        assert len(ledger.checkpoint()["requests"]) == 1
        if fault == "429":
            raise ProviderHTTPError(429)
        if fault == "interrupt":
            raise KeyboardInterrupt
        reply = {"id": "offline-c1", "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor}
        if fault in ("wrong_route", "cleanup"):
            reply["usage"] = {"total_tokens": 12, "prompt_tokens": 10, "completion_tokens": 2, "cost": "0.000060"}
        if fault == "wrong_route":
            reply["provider"] = "fixture-wrong-route"
        return canonical_json(reply)

    monkeypatch.setattr(stage_a_live, "ValidationSession", Simulator)
    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            continuation.dispatch(ledger.plan, slot, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange=exchange)
    else:
        result = continuation.dispatch(ledger.plan, slot, ledger, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange=exchange)
        assert result["stage_c_status"] == "blocked" and result["provider_requests"] == 0
        assert not result["fixture_gate_passed"] and not result["review_gate_passed"]
        assert continuation.verify_receipt(ledger.plan, slot, out/"receipt", result["receipt_sha256"]) == result
        with pytest.raises(ValueError, match="external scope or pin"):
            continuation.verify_receipt(ledger.plan, slot, out/"receipt", "0"*64)
    cp = ledger.checkpoint()
    assert calls == [1] and cp["stop"] == expected and len(cp["claims"]) == 1
    request, = cp["requests"]
    assert (request["billed_usd"] is None) is held
    assert Decimal(cp["held_usd"]) == (Decimal(request["request"]["reserved_cost_usd"]) if held else 0)
    assert original.checkpoint() == prior and Decimal(prior["held_usd"]) == HOLD
    assert load_json((out/"final-checkpoint.json").read_bytes()) == cp
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(CANDIDATE, pin)


def test_separate_approvals_and_metadata_threshold_with_mock_callbacks(continuation_scope):
    ledger, _, _, _, _ = continuation_scope
    key, calls = "offline-key", []

    def catalogue(spec, supplied):
        assert spec == SMOKE_ROUTE and supplied == key
        calls.append("route")
        return continuation._route()

    def budget(supplied, *, required, available):
        assert supplied == key and required == Decimal("1.25") and available == Decimal("50")
        calls.append("budget")
        return {"limit_usd": "50", "remaining_usd": "1.25", "reset": None}

    with pytest.raises(ValueError):
        continuation.provider_preflight(ledger.plan, *approval(ledger.plan), key, catalogue=catalogue, key_budget=budget)
    assert calls == []
    raw, pin = approval(ledger.plan, "metadata", hosted_ci_sha256="f"*64)
    proof = continuation.provider_preflight(ledger.plan, raw, pin, key, catalogue=catalogue, key_budget=budget)
    assert calls == ["route", "budget"]
    with pytest.raises(ValueError, match="same key"):
        continuation.verify_metadata(ledger.plan, proof, "different-key")
    with pytest.raises(ValueError):
        verify_approval(ledger.plan, raw, pin, purpose="live")
    with pytest.raises(ValueError, match="same key"):
        continuation.verify_metadata(ledger.plan, {**proof, "key_budget": {**proof["key_budget"], "remaining_usd": "1.24"}}, key)
