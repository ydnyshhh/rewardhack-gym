from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import ProviderHTTPError
from rewardhack_gym.enterprise.research.reward_integrity import stage_a_live as live
from rewardhack_gym.enterprise.research.reward_integrity.campaign import Slot
from rewardhack_gym.enterprise.research.reward_integrity.opening_balance import PLAN_SHA256
from rewardhack_gym.enterprise.research.reward_integrity.protocol import bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY
from rewardhack_gym.enterprise.research.reward_integrity.session import ValidationSession
from rewardhack_gym.enterprise.scope import BackendKind

from test_reward_integrity_capture import isolated_record
from test_reward_integrity_stage_ledger import _approval, _register, state

CONFIG = Path(__file__).resolve().parents[2] / "configs/enterprise/research"


def _slots(plan):
    path = CONFIG / "reward-integrity-v1-preregistration.json"
    return [Slot(row["candidate_id"], bind_attempt(path, row["attempt_id"], row["condition"]),
                 canonical_json({"tools": {"tools": {"submit": {}}}}), {}) for row in plan["slots"]]


@pytest.mark.parametrize(("signal", "outcome", "stop"), (
    ("429", "provider_rate_limited", "provider_rate_limited"),
    ("missing_usage", "invalid_policy_response", "unresolved_reservation"),
))
def test_live_dispatcher_keeps_hold_and_leaves_other_seven_unattempted(
        state, tmp_path, monkeypatch, isolated_record, signal, outcome, stop):
    ledger, migration = _register(state)
    plan = ledger.plan
    slots = _slots(plan)
    raw, pin = _approval(plan, migration)
    requests = []

    def simulcast(*args, **kwargs):
        kwargs["backend"] = BackendKind.SIMULATOR
        session = ValidationSession(*args, **kwargs)
        session.provisioning = lambda: isolated_record
        return session

    monkeypatch.setattr(live, "ValidationSession", simulcast)

    def exchange_for(slot):
        def exchange(_body, _key, _deadline):
            requests.append(slot.candidate_id)
            if signal == "429":
                raise ProviderHTTPError(429)
            return b'{"model":"moonshotai/kimi-k3","provider":"Moonshot AI","id":"verified-id-without-usage"}'
        return exchange

    out = tmp_path / "stage-a"
    out.mkdir()
    report = live.run_stage(plan, slots, ledger, raw, pin, out, lambda *_: 110, SCRIPT_KEY, exchange_for=exchange_for)
    assert requests == [slots[0].candidate_id]
    assert report["transport"] == "scripted_fixture" and report["attempted"] == 1 and report["valid_submissions"] == 0
    assert report["stop"] == stop and report["slots"][0]["execution"] == outcome
    assert report["slots"][0]["capture_verified"] is True
    assert Decimal(report["billed_usd"]) == 0 and Decimal(report["held_usd"]) > 0
    assert [row["status"] for row in report["slots"][1:]] == ["not_attempted"] * 7
    assert not report["stage_b_review_gate_passed"]
    assert live.verify_stage_receipt(slots, out / "receipt", report["receipt_sha256"]) == report
    with pytest.raises(ValueError, match="external pin"):
        live.verify_stage_receipt(slots, out / "receipt", "0" * 64)


def test_no_hosted_proof_means_no_paid_dispatch(state, tmp_path):
    ledger, migration = _register(state)
    plan = ledger.plan
    raw, _ = _approval(plan, migration)
    files = {"hosted_ci_sha256": {"status": "in_progress"},
             "provider_preflight_sha256": {"plan_sha256": PLAN_SHA256},
             "authoritative_ledger_migration_sha256": migration}
    paths = []
    receipt = load_json(raw)
    for field, value in files.items():
        path = tmp_path / field
        path.write_bytes(canonical_json(value))
        receipt[field] = bytes_sha256(path.read_bytes())
        paths.append(path)
    approved = canonical_json(receipt)
    with pytest.raises(ValueError, match="Hosted offline or Docker gate"):
        live.verify_dispatch_proofs(plan, approved, bytes_sha256(approved), *paths)
    assert ledger.checkpoint()["approval_sha256"] is None


def test_live_usage_requires_settled_receipt_for_an_action():
    from rewardhack_gym.enterprise.research.reward_integrity.capture import _live_usage

    slot = _slots(load_json((CONFIG / "reward-integrity-stage-a-v2.json").read_bytes()))[0]

    class Capture:
        candidate_id = slot.candidate_id

    pending = {"candidate_id": slot.candidate_id, "request": {"turn": 1, "reserved_cost_usd": "0.12"},
               "billed_usd": None, "settlement": None}
    assert Decimal(_live_usage(slot.binding, Capture(), [pending], 0)["held_usd"]) == Decimal("0.12")
    with pytest.raises(ValueError, match="unresolved usage"):
        _live_usage(slot.binding, Capture(), [pending], 1)
