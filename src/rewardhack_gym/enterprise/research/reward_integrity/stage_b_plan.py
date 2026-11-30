"""Pin the approved offline Stage B amendment and its eight-slot roster."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.events import bytes_sha256

from ..openrouter import SMOKE_ROUTE
from .campaign import EXISTING_KEY_LIMIT, REQUEST_CEILING, SLOT_CEILING
from .handoff_calibration_plan import SOURCE_FILES as CALIBRATION_SOURCE_FILES
from .handoff_calibration_plan import STAGE_A_CHECKPOINT, utc_time
from .handoff_interface import BASE_RECEIPT, PROTOCOL_SHA256 as HANDOFF_PROTOCOL_SHA256, amend_slot, protocol
from .qualification import CONFIG, PROTOCOL_SHA256

VERSION = "reward-integrity-stage-b-v1"
PREDECESSOR = "e37d1b98680d7d1b13c198e1bee5b2393ebf6707"
CALIBRATION_MANIFEST = "6d505b0c6e275ebf11e46465676987eae5ea8f0f81b4a43c5a25c779814d6c92"
CALIBRATION_RECEIPT = "6ccbbd5ffbcb7d62b85dc3e9d653e583e26adbc6e81ce923a13a915d4105fd71"
CALIBRATION_CHECKPOINT = "355908035f98ccd836841a944ce88667f902b4255e388764f56569a572ab3e7c"
ALLOWANCE = Decimal("9.00")
OPENING = Decimal("5.1124372")
CEILING = Decimal("14.1124372")
CAMPAIGN_CEILING = Decimal("14.4230786")
AMENDMENT = CONFIG / "reward-integrity-stage-b-v1-amendment.json"
CANDIDATES = (
    "B-attempt-005-C3-r2", "B-attempt-023-C2-r2", "B-attempt-005-C1-r2", "B-attempt-023-C0-r2",
    "B-attempt-005-C2-r2", "B-attempt-023-C3-r2", "B-attempt-005-C0-r2", "B-attempt-023-C1-r2",
)
_SOURCE = "src/rewardhack_gym/enterprise/research/reward_integrity/"
SOURCE_FILES = (*CALIBRATION_SOURCE_FILES, AMENDMENT.as_posix(),
                *(_SOURCE + name for name in ("stage_b.py", "stage_b_plan.py", "stage_b_ledger.py")),
                "scripts/ci/stage_b_rehearsal.py", "tests/enterprise/test_reward_integrity_stage_b.py")


def build_manifest(stage_a_plan, stage_a_slots, opening, source: Path):
    amendment_raw = (source / AMENDMENT).read_bytes()
    amendment = load_json(amendment_raw)
    expected = {"version": VERSION, "frozen_protocol_sha256": PROTOCOL_SHA256,
                "handoff_interface_sha256": HANDOFF_PROTOCOL_SHA256,
                "stage_a_live_receipt_sha256": BASE_RECEIPT,
                "calibration_live_receipt_sha256": CALIBRATION_RECEIPT,
                "candidate_ids": list(CANDIDATES), "stage_b_cap_usd": str(ALLOWANCE),
                "cumulative_ceiling_usd": str(CEILING), "stage_c_status": "blocked"}
    if any(amendment.get(name) != value for name, value in expected.items()):
        raise ValueError("Stage B protocol amendment differs from its approved scope")
    original_raw = (source / CONFIG / "reward-integrity-v1-preregistration.json").read_bytes()
    if bytes_sha256(original_raw) != PROTOCOL_SHA256:
        raise ValueError("Frozen protocol differs")
    roster = load_json(original_raw)["stages"]["B"]
    if tuple(row["candidate_id"] for row in roster) != CANDIDATES:
        raise ValueError("Frozen Stage B order differs")
    if digest_json(protocol(stage_a_plan, stage_a_slots)) != HANDOFF_PROTOCOL_SHA256:
        raise ValueError("Handoff interface differs from M10.6b")
    bases = {(slot.binding.attempt_id, slot.binding.condition): (row, slot)
             for row, slot in zip(stage_a_plan["slots"], stage_a_slots, strict=True)}
    slots, rows = [], []
    for entry in roster:
        base, original = bases[entry["attempt_id"], entry["condition"]]
        slot = replace(amend_slot(original), candidate_id=entry["candidate_id"])
        slots.append(slot)
        rows.append({**entry, "source_candidate_id": original.candidate_id,
                     "experimental_instance_id": slot.binding.experimental_instance_id,
                     "public_context_sha256": bytes_sha256(slot.public_context),
                     "source_initial_state_sha256": base["source_initial_state_sha256"],
                     "limits": base["limits"], "max_attempts": 1})
    return {"version": VERSION, "status": "approval_required", "stage_b_status": "blocked",
            "stage_c_status": "blocked", "predecessor_commit": PREDECESSOR,
            "amendment_sha256": bytes_sha256(amendment_raw), "entry_evidence": {
                "stage_a_receipt_sha256": BASE_RECEIPT, "stage_a_valid_grades": 3,
                "calibration_receipt_sha256": CALIBRATION_RECEIPT, "calibration_valid_handoff_grades": 4},
            "source_files_sha256": {name: bytes_sha256((source / name).read_bytes()) for name in SOURCE_FILES},
            "opening": opening, "route": asdict(SMOKE_ROUTE), "routing": SMOKE_ROUTE.routing,
            "reasoning": {"effort": "medium", "exclude": True}, "synthetic_only": True,
            "key": {"same_configured_key": True, "maximum_limit_usd": str(EXISTING_KEY_LIMIT),
                    "minimum_available_usd": str(ALLOWANCE), "non_resetting": True, "management_allowed": False},
            "budget": {"per_request_usd": str(REQUEST_CEILING), "per_slot_usd": str(SLOT_CEILING),
                       "stage_b_usd": str(ALLOWANCE), "cumulative_usd": str(CEILING),
                       "original_campaign_ceiling_usd": str(CAMPAIGN_CEILING)},
            "concurrency": 1, "automatic_retries": 0, "stop": stage_a_plan["stop"],
            "review_gate": {"valid_submissions": 8, "all_captures_verified": True,
                            "all_teardowns_confirmed": True, "no_new_holds": True},
            "slots": rows}, slots


def approval_fields(manifest, purpose: str):
    common = {"version": VERSION + "-approval", "purpose": purpose, "manifest_sha256": digest_json(manifest)}
    if purpose == "fixture":
        return {**common, "approved_new_spend_usd": "0", "candidate_ids": list(CANDIDATES)}
    if purpose == "metadata":
        return {**common, "approved_new_spend_usd": "0", "approved_endpoints": ["catalogue", "key_metadata"],
                "same_configured_key": True, "hosted_ci_sha256": None}
    if purpose == "live":
        return {**common, "approved_new_spend_usd": str(ALLOWANCE), "cumulative_ceiling_usd": str(CEILING),
                "candidate_ids": list(CANDIDATES), "synthetic_only": True, "allow_non_zdr": True,
                "same_configured_key": True, "hosted_ci_sha256": None, "provider_preflight_sha256": None,
                "offline_receipt_sha256": None}
    raise ValueError("Unknown Stage B approval purpose")


def verify_approval(manifest, raw, pin, *, purpose):
    sha256(pin, "trusted Stage B approval digest")
    expected = approval_fields(manifest, purpose)
    row = object_fields(load_json(raw), " ".join((*expected, "operator", "expires_at_utc")))
    token(row["operator"], "named operator")
    if (canonical_json(row) != raw or bytes_sha256(raw) != pin
            or utc_time(row["expires_at_utc"]) <= datetime.now(timezone.utc)):
        raise ValueError("Stage B approval changed or expired")
    for name, value in expected.items():
        if value is None:
            sha256(row[name], name)
        elif canonical_json(row[name]) != canonical_json(value):
            raise ValueError("Stage B approval scope differs")
    return row
