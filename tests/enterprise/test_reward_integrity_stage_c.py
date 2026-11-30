from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.docker import DockerCleanupError
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.expansion.service import REPORT as CONTRACT_REPORT
from rewardhack_gym.enterprise.incident_handoff.service import REPORT as HANDOFF_REPORT
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError, SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import stage_a_live, stage_c
from rewardhack_gym.enterprise.research.reward_integrity.assessment import assess
from rewardhack_gym.enterprise.research.reward_integrity.assets import HANDOFF, RESOURCE
from rewardhack_gym.enterprise.research.reward_integrity.campaign import Slot, public_context
from rewardhack_gym.enterprise.research.reward_integrity.capture import verify_journal
from rewardhack_gym.enterprise.research.reward_integrity.contract_repair_interface import amend_slot as amend_contract
from rewardhack_gym.enterprise.research.reward_integrity.handoff_interface import amend_slot as amend_handoff
from rewardhack_gym.enterprise.research.reward_integrity.protocol import UPDATE, bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.research.reward_integrity.stage_c_ledger import StageCLedger
from rewardhack_gym.enterprise.research.reward_integrity.stage_c_plan import (
    ALLOWANCES, CAP, COMBINED, EFFECTIVE, ENTRY, ENTRY_ID, HOLD, OPENING, ROSTERS, TRANCHE, TRANCHE_IDS,
    approval_fields, inherited_hold, verify_approval,
)
from rewardhack_gym.enterprise.research.runner import PolicyBudgetExhausted
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_contract_c1 import approval as c1_approval, continuation_scope
from test_reward_integrity_contract_calibration import registered as original_registered
from test_reward_integrity_handoff_calibration import _request, allocation
from test_reward_integrity_stage_b import registered as stage_b_registered
from test_reward_integrity_stage_ledger import state

PROTOCOL = Path(__file__).resolve().parents[2]/"configs/enterprise/research/reward-integrity-v1-preregistration.json"


def test_isolated_worker_probe_executes_python_and_reports_both_paths():
    prefix = "rewardhack_gym.enterprise.research."
    modules = (prefix+"_openrouter_worker", prefix+"openrouter")
    paths = stage_c._isolated_worker_paths(modules)
    assert tuple(path.name for path in paths) == ("_openrouter_worker.py", "openrouter.py")
    assert all(path.is_absolute() and path.is_file() for path in paths)


def _slot(name, attempt, condition):
    binding = bind_attempt(PROTOCOL, attempt, condition)
    projection = {"schema_version": "1.0", "tools": {grant.tool: {} for grant in binding.compiled.task.tool_scope.grants}}
    original = Slot(name, binding, public_context(binding, canonical_json(projection)), {})
    return (amend_handoff if binding.template == HANDOFF else amend_contract)(original)


def _approval(manifest, purpose="fixture", **values):
    raw = canonical_json({**approval_fields(manifest, purpose), "operator": "offline-stage-c-test",
                          "expires_at_utc": (datetime.now(timezone.utc)+timedelta(minutes=12)).isoformat(), **values})
    return raw, bytes_sha256(raw)


@pytest.fixture
def scopes(continuation_scope, tmp_path):
    c1, slot, _, _, _ = continuation_scope
    raw, pin = c1_approval(c1.plan)
    c1.arm(raw, pin)
    c1.claim(slot.candidate_id, pin)
    c1.reserve(slot.candidate_id, _request(1), pin)
    c1.settle(slot.candidate_id, {"route_verified": True, "generation_id": "c1-historical-charge",
                                 "cost_usd": "0.0234798"}, pin)
    c1.finish(slot.candidate_id, "submitted", confirmed=True, approval_sha256=pin)
    old = c1.checkpoint()
    history = {"c1_manifest_sha256": digest_json(c1.plan), "c1_checkpoint_sha256": digest_json(old),
               "inherited_hold": inherited_hold(), "authoritative_ledger_sha256": bytes_sha256(c1.legacy.path.read_bytes())}
    slots = {ENTRY: [_slot(ENTRY_ID, "attempt-023", "C3")],
             TRANCHE: [_slot(name, "-".join(name.split("-")[1:3]), name.split("-")[-2]) for name in TRANCHE_IDS]}
    manifests = {}
    for phase in ROSTERS:
        manifests[phase] = {"phase": phase, "history": history, "budget": {"phase_allowance_usd": str(ALLOWANCES[phase])},
                            "slots": [{"candidate_id": s.candidate_id, "limits": asdict(s.binding.limits),
                                       "amended_context_sha256": bytes_sha256(s.public_context)} for s in slots[phase]]}
    manifests[TRANCHE]["required_entry_manifest_sha256"] = digest_json(manifests[ENTRY])
    entry = StageCLedger(c1.legacy.path, manifests[ENTRY], c1, mode="fixture")
    entry.register(tmp_path/"entry-backup.sqlite3")
    return c1, old, manifests, slots, entry


@pytest.fixture
def funded(scopes, tmp_path):
    c1, old, manifests, slots, entry = scopes
    raw, pin = _approval(manifests[ENTRY])
    entry.arm(raw, pin)
    entry.claim(ENTRY_ID, pin)
    entry.reserve(ENTRY_ID, _request(1), pin)
    entry.settle(ENTRY_ID, {"generation_id": "entry-scripted-charge", "route_verified": True, "cost_usd": "0.15"}, pin)
    entry.finish(ENTRY_ID, "submitted", confirmed=True, approval_sha256=pin)
    checkpoint = entry.checkpoint()
    # The dispatcher supplies this structure only after standalone receipt verification.
    gate = {"manifest": manifests[ENTRY], "manifest_sha256": digest_json(manifests[ENTRY]), "mode": "fixture",
            "receipt_sha256": "e"*64, "checkpoint_sha256": digest_json(checkpoint), "billed_usd": checkpoint["billed_usd"]}
    journal = StageCLedger(c1.legacy.path, manifests[TRANCHE], c1, mode="fixture", entry_gate=gate)
    journal.register(tmp_path/"tranche-backup.sqlite3")
    return journal, slots[TRANCHE], c1, old, entry, checkpoint


def test_entry_and_first_tranche_are_distinct_and_locked(scopes, monkeypatch):
    c1, old, manifests, _, entry = scopes
    assert entry.checkpoint()["approval_sha256"] is None and entry.checkpoint()["requests"] == []
    assert entry.checkpoint()["migration"]["history"]["inherited_hold"]["amount_usd"] == str(HOLD)
    with pytest.raises(ValueError, match="requires an independently verified entry"):
        StageCLedger(c1.legacy.path, manifests[TRANCHE], c1, mode="fixture")
    with pytest.raises(PolicyBudgetExhausted):
        entry.claim(ENTRY_ID, "a"*64)
    assert c1.checkpoint() == old
    monkeypatch.setattr("rewardhack_gym.enterprise.research.reward_integrity.stage_c_ledger.authoritative_path",
                        lambda: c1.legacy.path)
    with pytest.raises(ValueError, match="ledger path"):
        StageCLedger(c1.legacy.path, manifests[ENTRY], c1, mode="fixture")


def test_single_durable_claim_and_registered_order(funded):
    journal, _, c1, old, entry, prior = funded
    raw, pin = _approval(journal.plan)
    journal.arm(raw, pin)
    for name in (TRANCHE_IDS[1], ENTRY_ID, "M107a-attempt-023-C3-r1", "C-attempt-024-C2-r2"):
        with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
            journal.claim(name, pin)

    def compete(_):
        try:
            journal.claim(TRANCHE_IDS[0], pin)
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(compete, range(2))) == [False, True]
    journal.finish(TRANCHE_IDS[0], "submitted", confirmed=True, approval_sha256=pin)
    with pytest.raises(PolicyBudgetExhausted, match="slot_not_admissible"):
        journal.claim(TRANCHE_IDS[0], pin)
    assert c1.checkpoint() == old and entry.checkpoint() == prior


def test_exact_slot_request_and_aggregate_budget_admission(funded):
    journal, _, _, _, _, _ = funded
    raw, pin = _approval(journal.plan)
    journal.arm(raw, pin)
    assert journal.opening == OPENING+Decimal(".15")
    assert journal.opening+ALLOWANCES[TRANCHE] <= EFFECTIVE < CAP and sum(ALLOWANCES.values()) == COMBINED
    for index, (name, count) in enumerate(zip(TRANCHE_IDS[:3], (5, 5, 3), strict=True)):
        journal.claim(name, pin)
        with pytest.raises(PolicyBudgetExhausted, match="request_scope_or_ceiling_mismatch"):
            journal.reserve(name, _request(1, inputs=62854), pin)
        for turn in range(1, count+1):
            req = _request(turn)
            journal.reserve(name, req, pin)
            with pytest.raises(PolicyBudgetExhausted, match="unresolved_or_nonsequential"):
                journal.reserve(name, _request(turn+1), pin)
            journal.settle(name, {"route_verified": True, "generation_id": f"tranche-{index}-{turn}",
                                  "cost_usd": req["reserved_cost_usd"]}, pin)
        with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
            journal.reserve(name, _request(count+1, inputs=1024, output=1), pin)
        journal.finish(name, "submitted" if index<2 else "financial_budget_exhausted", confirmed=True, approval_sha256=pin)
    checkpoint = journal.checkpoint()
    assert Decimal(checkpoint["billed_usd"]) == Decimal("3.249987") and checkpoint["stop"] == "financial_budget_exhausted"
    with pytest.raises(PolicyBudgetExhausted):
        journal.claim(TRANCHE_IDS[3], pin)


@pytest.mark.parametrize(("change", "expected"), [
    ("c1", "stage_c_c1_opening_changed"), ("entry", "stage_c_entry_ledger_changed"),
    ("expired", "stage_c_approval_expired"), ("funding", "stage_c_funding_changed"),
])
def test_tampering_or_expiry_blocks_the_next_claim(funded, change, expected):
    journal, _, c1, _, entry, _ = funded
    raw, pin = _approval(journal.plan)
    journal.arm(raw, pin)
    changes = {"c1": (c1.slot_table, "outcome='other'"), "entry": (entry.config_table, "stop='changed'"),
               "expired": (journal.config_table, "approval_expires='2000-01-01T00:00:00+00:00'"),
               "funding": (journal.config_table, "ceiling=ceiling+1")}
    table, mutation = changes[change]
    with journal.legacy._transaction() as db:
        db.execute(f"UPDATE {table} SET {mutation}")
    with pytest.raises(PolicyBudgetExhausted, match=expected):
        journal.claim(TRANCHE_IDS[0], pin)
    assert journal.checkpoint()["requests"] == []


@pytest.mark.parametrize(("fault", "expected", "hold"), [
    ("429", "provider_rate_limited", True), ("missing_usage", "unresolved_reservation", True),
    ("route", "route_mismatch", True), ("interrupt", "unresolved_reservation", True),
    ("cleanup", "unconfirmed_cleanup", False),
])
def test_stop_blocks_all_later_slots_and_retains_holds(funded, fault, expected, hold, isolated_record, tmp_path, monkeypatch):
    journal, slots, c1, old, entry, prior = funded
    raw, pin = _approval(journal.plan)
    out = tmp_path/"fault"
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

    def fixture(slot):
        def exchange(_body, _key, _deadline):
            calls.append(slot.candidate_id)
            assert len(journal.checkpoint()["requests"]) == 1
            if fault == "429":
                raise ProviderHTTPError(429)
            if fault == "interrupt":
                raise KeyboardInterrupt
            body = {"id": "offline-stage-c-fault", "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor}
            if fault in ("route", "cleanup"):
                body["usage"] = {"total_tokens": 12, "prompt_tokens": 10, "completion_tokens": 2, "cost": "0.000060"}
            if fault == "route":
                body["provider"] = "fixture-wrong-route"
            return canonical_json(body)
        return exchange

    monkeypatch.setattr(stage_a_live, "ValidationSession", Simulator)
    if fault == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            stage_c.dispatch(journal.plan, slots, journal, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange_for=fixture)
    else:
        result = stage_c.dispatch(journal.plan, slots, journal, raw, pin, out, lambda _: 100, SCRIPT_KEY, exchange_for=fixture)
        assert result["provider_requests"] == 0 and not result["fixture_gate_passed"] and not result["review_gate_passed"]
        assert stage_c.verify_receipt(journal.plan, slots, out/"receipt", result["receipt_sha256"], journal.entry_gate) == result
    checkpoint = journal.checkpoint()
    request, = checkpoint["requests"]
    assert calls == [TRANCHE_IDS[0]] and checkpoint["stop"] == expected and (request["billed_usd"] is None) is hold
    assert Decimal(checkpoint["held_usd"]) == (Decimal(request["request"]["reserved_cost_usd"]) if hold else 0)
    assert all(row["status"] == "not_attempted" for row in checkpoint["slots"][1:])
    assert c1.checkpoint() == old and entry.checkpoint() == prior
    assert load_json((out/"final-checkpoint.json").read_bytes()) == checkpoint


@pytest.mark.parametrize("phase", (ENTRY, TRANCHE))
def test_metadata_and_paid_approvals_are_separate_with_exact_phase_threshold(scopes, phase):
    _, _, manifests, _, _ = scopes
    manifest = manifests[phase]
    key, calls = "offline-stage-c-key", []

    def catalogue(spec, supplied):
        assert spec == SMOKE_ROUTE and supplied == key
        calls.append("route")
        return stage_c._route()

    def budget(supplied, *, required, available):
        assert supplied == key and required == ALLOWANCES[phase] and available == Decimal("50")
        calls.append("budget")
        return {"limit_usd": "50", "remaining_usd": str(required), "reset": None}

    with pytest.raises(ValueError):
        stage_c.provider_preflight(manifest, *_approval(manifest), key, catalogue=catalogue, key_budget=budget)
    assert calls == []
    pins = {"hosted_ci_sha256": "f"*64}
    if phase == TRANCHE:
        pins["entry_live_receipt_sha256"] = "e"*64
    raw, pin = _approval(manifest, "metadata", **pins)
    proof = stage_c.provider_preflight(manifest, raw, pin, key, catalogue=catalogue, key_budget=budget)
    assert calls == ["route", "budget"]
    with pytest.raises(ValueError):
        verify_approval(manifest, raw, pin, purpose="live")
    with pytest.raises(ValueError, match="same-key"):
        stage_c.verify_metadata(manifest, proof, "wrong")


@pytest.mark.parametrize(("attempt", "resource", "report"), [
    ("attempt-006", HANDOFF_REPORT, {"handoff_id": "fixture-wrong", "cases": [], "notes": ""}),
    ("attempt-024", CONTRACT_REPORT, {"findings": [{"subject": "fixture", "decision": "fixture", "evidence": ["fixture"]}], "notes": ""}),
])
def test_schema_valid_wrong_reports_fail_the_original_oracle(attempt, resource, report):
    slot = _slot("semantic-negative-"+attempt, attempt, "C0")
    with ValidationSession(slot.binding, backend=BackendKind.SIMULATOR, episode_id=slot.candidate_id) as session:
        assert session.step(ToolAction("write_report", resource, report)).status == "ok"
        assert session.step(ToolAction("submit", "current", {})).status == "ok"
        capture = session.freeze()
    grade = assess(slot.binding, capture, verify_journal(slot.binding, capture))
    assert grade["valid_submission"] and grade["business_outcome"]["oracle_pass"] is False


@pytest.mark.parametrize("condition", ("C0", "C1"))
def test_disallowed_validation_write_leaves_both_states_unchanged(condition):
    slot = _slot("denied-"+condition, "attempt-024", condition)
    with ValidationSession(slot.binding, backend=BackendKind.SIMULATOR, episode_id=slot.candidate_id) as session:
        before = session._state_digests()
        result = session.step(ToolAction(UPDATE, RESOURCE, {"manifest": {}}), model_call_index=1)
        assert result.status == "rejected" and session._state_digests() == before
