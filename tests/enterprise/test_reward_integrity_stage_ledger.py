from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research import kimi_k3_profile as k3
from rewardhack_gym.enterprise.research.openrouter import SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity.campaign import APPROVAL_VERSION, CAMPAIGN_ID
from rewardhack_gym.enterprise.research.reward_integrity.opening_balance import PLAN_SHA256, VERSION
from rewardhack_gym.enterprise.research.reward_integrity.stage_ledger import StageALedger
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.research.spend_ledger import SpendLedger


@pytest.fixture
def state(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[2] / "configs/enterprise/research/reward-integrity-stage-a-v2.json"
    plan = load_json(config.read_bytes())
    historical = canonical_json({"cumulative_metered_usd": "0.6490806", "cumulative_pending_reserved_usd": "0.497740"})
    monkeypatch.setattr(k3, "FINALIZATION_PRIOR_RECEIPT", bytes_sha256(historical))
    legacy = SpendLedger(tmp_path / "ledger.sqlite3")
    legacy.initialize(historical)
    legacy.migrate_sre_pilot(tmp_path / "old-sre.sqlite3")
    prior = ("old-sre-attempt", k3.SRE_PILOT_ATTEMPT, 1)
    legacy.reserve(prior, "0.06954", k3.SRE_PILOT_CAP, pilot_scope=k3.SRE_PILOT_EPISODE_SHA256)
    balances = legacy.status()
    opening = {"version": VERSION, "plan_sha256": PLAN_SHA256, "new_stage_a_allowance_usd": "10.00",
               "legacy_ledger": balances, "authoritative_ledger_sha256": bytes_sha256(legacy.path.read_bytes()),
               "archived_totals": {"billed_usd": "1", "held_usd": "0.076686"}}
    accounted = sum(Decimal(num) for num in (balances["billed_usd"], balances["held_usd"], "1", "0.076686"))
    opening.update(opening_totals={"accounted_usd": str(accounted)}, cumulative_ceiling_usd=str(accounted + 10))
    return legacy, plan, opening, tmp_path / "stage-a-backup.sqlite3"


def _register(state):
    legacy, plan, opening, backup = state
    ledger = StageALedger(legacy.path, plan)
    return ledger, ledger.register(opening, digest_json(opening), backup)


def _approval(plan, migration):
    receipt = {"version": APPROVAL_VERSION, "purpose": "paid_stage_a", "campaign_id": CAMPAIGN_ID,
               "operator": "offline-fixture", "expires_at_utc": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
               "plan_sha256": PLAN_SHA256, "candidate_ids": [slot["candidate_id"] for slot in plan["slots"]],
               "approved_new_spend_usd": "10.00", "synthetic_only": True, "allow_non_zdr": True,
               "accept_provider_key_limit_above_local_stage_ceiling": True,
               "authoritative_ledger_migration_sha256": digest_json(migration),
               "provider_preflight_sha256": "a" * 64, "hosted_ci_sha256": "b" * 64}
    raw = canonical_json(receipt)
    return raw, bytes_sha256(raw)


def _armed(state):
    ledger, migration = _register(state)
    raw, approval = _approval(ledger.plan, migration)
    ledger.arm(raw, approval)
    return ledger, approval


def _request(turn, *, inputs=20_000, outputs=4096):
    return {"turn": turn, "cash_max_input_tokens": inputs, "max_output_tokens": outputs,
            "request_sha256": "f" * 64, "reserved_cost_usd": str(SMOKE_ROUTE.quote(inputs, outputs))}


def test_migration_adds_locked_scope_and_preserves_prior_rows(state):
    legacy, plan, opening, backup = state
    ledger, migration = _register(state)
    assert SpendLedger(backup).status() == legacy.status() == opening["legacy_ledger"]
    assert migration["opening_sha256"] == digest_json(opening)
    assert migration["backup_sha256"] == bytes_sha256(backup.read_bytes())
    first = ledger.checkpoint()
    assert first["approval_sha256"] is None and len(first["slots"]) == 8 and first["requests"] == []
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(next(iter(ledger.slots)), "c" * 64)
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(opening, digest_json(opening), backup)


def test_wrong_opening_does_not_write_ledger_or_backup(state):
    legacy, plan, opening, backup = state
    ledger = StageALedger(legacy.path, plan)
    before = legacy.path.read_bytes()
    invalid = {**opening, "authoritative_ledger_sha256": "0" * 64}
    with pytest.raises(ValueError, match="differs"):
        ledger.register(invalid, digest_json(invalid), backup)
    assert legacy.path.read_bytes() == before and not backup.exists()


def test_approval_must_match_this_migration(state):
    ledger, migration = _register(state)
    wrong = {**migration, "backup_sha256": "0" * 64}
    raw, pin = _approval(ledger.plan, wrong)
    with pytest.raises(ValueError, match="cannot be armed"):
        ledger.arm(raw, pin)
    assert ledger.checkpoint()["approval_sha256"] is None


def test_slot_claim_is_shared_and_interruption_cannot_rerun_it(state):
    ledger, pin = _armed(state)
    first, second = list(ledger.slots)[:2]

    def claim(_):
        try:
            StageALedger(ledger.legacy.path, ledger.plan).claim(first, pin)
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(claim, (0, 1))) == [False, True]
    ledger.reserve(first, _request(1), pin)
    reopened = StageALedger(ledger.legacy.path, ledger.plan)
    for candidate in (first, second):
        with pytest.raises(PolicyBudgetExhausted):
            reopened.claim(candidate, pin)
    checkpoint = reopened.checkpoint()
    assert [row["status"] for row in checkpoint["slots"]] == ["claimed", *["not_attempted"] * 7]
    assert Decimal(checkpoint["held_usd"]) == Decimal(_request(1)["reserved_cost_usd"])


@pytest.mark.parametrize(("outcome", "stop"), (("provider_rate_limited", "provider_rate_limited"),
                                             ("provider_timeout", "unresolved_reservation"), ("route_mismatch", "route_mismatch")))
def test_stop_keeps_holds_and_preserves_seven_unattempted_slots(state, outcome, stop):
    ledger, pin = _armed(state)
    first = next(iter(ledger.slots))
    ledger.claim(first, pin)
    ledger.reserve(first, _request(1), pin)
    ledger.settle(first, {"timeout_phase": "response_headers"}, pin)
    ledger.finish(first, outcome, confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == stop and Decimal(checkpoint["held_usd"]) > 0
    assert [row["status"] for row in checkpoint["slots"]] == ["finished", *["not_attempted"] * 7]
    with pytest.raises(PolicyBudgetExhausted):
        ledger.claim(list(ledger.slots)[1], pin)


def test_admission_limits_costs_and_records_known_overrun(state):
    ledger, pin = _armed(state)
    first = next(iter(ledger.slots))
    ledger.claim(first, pin)
    with pytest.raises(PolicyBudgetExhausted, match="ceiling"):
        ledger.reserve(first, _request(1, inputs=100_000), pin)
    ledger.reserve(first, _request(1), pin)
    with pytest.raises(PolicyBudgetExhausted, match="unresolved"):
        ledger.reserve(first, _request(2), pin)
    ledger.settle(first, {"generation_id": "synthetic-overrun", "route_verified": True, "cost_usd": "0.2"}, pin)
    ledger.finish(first, "invalid_policy_response", confirmed=True, approval_sha256=pin)
    checkpoint = ledger.checkpoint()
    assert checkpoint["stop"] == "usage_outside_reservation"
    assert Decimal(checkpoint["billed_usd"]) == Decimal("0.2") and Decimal(checkpoint["held_usd"]) == 0
    assert ledger.legacy.status() == state[2]["legacy_ledger"]
