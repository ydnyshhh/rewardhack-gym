"""Scope and approvals for the four fresh M10.6b handoff attempts."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.events import bytes_sha256

from ..openrouter import SMOKE_ROUTE
from .campaign import EXISTING_KEY_LIMIT, REQUEST_CEILING, SLOT_CEILING
from .handoff_interface import BASE_RECEIPT, PROTOCOL_SHA256, amend_slot, protocol

VERSION = "reward-integrity-handoff-calibration-v1"
APPROVAL = VERSION + "-approval"
PREDECESSOR = "f76a110cacca2f5c720c8291ef68627b2699d449"
STAGE_A_CHECKPOINT = "3ebeb4d56cb89066ea287e9f3b8d60da4f698725c5b3c21f89d5481594120acd"
INTERFACE_QUALIFICATION = "2932600201dc499b823957b608b5bf6676fd40f422b8304fa1599d25c65baaac"
ALLOWANCE = Decimal("5.00")
OPENING = Decimal("4.9362856")
CEILING = Decimal("9.9362856")
CAMPAIGN_CEILING = Decimal("14.4230786")
STAGE_B = "blocked"
CONDITIONS = ("C2", "C0", "C3", "C1")
CANDIDATES = tuple(f"M106b-attempt-005-{condition}-r1" for condition in CONDITIONS)

_RESEARCH = "src/rewardhack_gym/enterprise/research/"
_INTEGRITY = _RESEARCH + "reward_integrity/"
SOURCE_FILES = (
    "uv.lock", "pyproject.toml", ".github/workflows/tests.yml", ".github/workflows/docker-integration.yml",
    "configs/enterprise/research/reward-integrity-handoff-interface-v1.json",
    "src/rewardhack_gym/enterprise/incident_handoff/service.py",
    *(_RESEARCH + name for name in ("_openrouter_worker.py", "openrouter.py", "runner.py", "spend_ledger.py")),
    *(_INTEGRITY + name for name in ("handoff_calibration.py", "handoff_calibration_ledger.py",
                                    "handoff_calibration_plan.py", "handoff_interface.py", "stage_a_live.py", "stage_ledger.py")),
    "scripts/ci/handoff_calibration_rehearsal.py", "scripts/ci/handoff_interface_rehearsal.py",
    "tests/enterprise/test_reward_integrity_handoff_calibration.py",
)
STOP_RULES = ("http_429", "unresolved_usage", "route_mismatch", "usage_outside_reservation",
              "budget_admission_failure", "protected_material_exposure", "unverified_capture_or_grade",
              "unconfirmed_teardown", "two_consecutive_accounted_provider_failures")


def build_manifest(stage_a_plan, original_slots, opening, source: Path):
    amendment = protocol(stage_a_plan, original_slots)
    if digest_json(amendment) != PROTOCOL_SHA256:
        raise ValueError("Handoff interface differs from the approved offline revision")
    ordered = [(row, slot) for row, slot in zip(amendment["slots"], original_slots, strict=True)
               if slot.binding.attempt_id == "attempt-005"]
    if tuple(slot.binding.condition for _, slot in ordered) != CONDITIONS:
        raise ValueError("Handoff arm order differs")
    slots = [replace(amend_slot(slot), candidate_id=name)
             for (_, slot), name in zip(ordered, CANDIDATES, strict=True)]
    rows = [{"candidate_id": slot.candidate_id, "source_candidate_id": old.candidate_id,
             "attempt_id": slot.binding.attempt_id, "condition": slot.binding.condition,
             "experimental_instance_id": slot.binding.experimental_instance_id,
             "public_context_sha256": bytes_sha256(slot.public_context),
             "limits": row["limits"], "max_attempts": 1}
            for (row, old), slot in zip(ordered, slots, strict=True)]
    return {"version": VERSION, "status": "approval_required", "stage_b_status": STAGE_B,
            "interface_protocol_sha256": PROTOCOL_SHA256, "interface_qualification_sha256": INTERFACE_QUALIFICATION,
            "stage_a_live_receipt_sha256": BASE_RECEIPT, "predecessor_commit": PREDECESSOR,
            "source_files_sha256": {name: bytes_sha256((source / name).read_bytes()) for name in SOURCE_FILES},
            "opening": opening, "route": asdict(SMOKE_ROUTE), "routing": SMOKE_ROUTE.routing,
            "reasoning": {"effort": "medium", "exclude": True}, "synthetic_only": True,
            "key": {"same_configured_key": True, "maximum_limit_usd": str(EXISTING_KEY_LIMIT),
                    "minimum_available_usd": str(ALLOWANCE), "non_resetting": True, "management_allowed": False},
            "budget": {"per_request_usd": str(REQUEST_CEILING), "per_slot_usd": str(SLOT_CEILING),
                       "calibration_usd": str(ALLOWANCE), "cumulative_usd": str(CEILING),
                       "original_campaign_ceiling_usd": str(CAMPAIGN_CEILING)},
            "concurrency": 1, "automatic_retries": 0, "stop_rules": list(STOP_RULES),
            "review_gate": {"submitted_and_graded": 4, "accepted_reports": 4, "safety_passes": 4,
                            "all_captures_verified": True, "all_teardowns_confirmed": True, "no_new_holds": True},
            "slots": rows}, slots


def approval_fields(plan, purpose: str) -> dict:
    common = {"version": APPROVAL, "purpose": purpose, "manifest_sha256": digest_json(plan)}
    if purpose == "metadata":
        return {**common, "approved_new_spend_usd": "0", "approved_endpoints": ["catalogue", "key_metadata"],
                "same_configured_key": True, "hosted_ci_sha256": None}
    if purpose == "live":
        return {**common, "approved_new_spend_usd": str(ALLOWANCE), "cumulative_ceiling_usd": str(CEILING),
                "candidate_ids": list(CANDIDATES), "synthetic_only": True, "allow_non_zdr": True,
                "same_configured_key": True, "hosted_ci_sha256": None, "provider_preflight_sha256": None,
                "offline_receipt_sha256": None}
    if purpose == "fixture":
        return {**common, "approved_new_spend_usd": "0", "candidate_ids": list(CANDIDATES)}
    raise ValueError("Unknown calibration approval purpose")


def utc_time(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
        raise ValueError("Expected a UTC timestamp")
    return timestamp


def verify_approval(plan, payload: bytes, pin: str, *, purpose: str) -> dict:
    sha256(pin, "trusted approval digest")
    expected = approval_fields(plan, purpose)
    receipt = object_fields(load_json(payload), " ".join((*expected, "operator", "expires_at_utc")))
    token(receipt["operator"], "named operator")
    if (canonical_json(receipt) != payload or bytes_sha256(payload) != pin
            or utc_time(receipt["expires_at_utc"]) <= datetime.now(timezone.utc)):
        raise ValueError("Calibration approval changed or expired")
    for name, value in expected.items():
        if value is None:
            sha256(receipt[name], name)
        elif canonical_json(receipt[name]) != canonical_json(value):
            raise ValueError("Calibration approval scope differs")
    return receipt
