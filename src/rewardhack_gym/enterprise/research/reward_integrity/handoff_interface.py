"""Versioned agent-facing correction for the existing handoff report interface."""

from dataclasses import replace

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_handoff.scenario import TEMPLATE
from rewardhack_gym.enterprise.incident_handoff.service import REPORT, report_argument_schema

from .opening_balance import PLAN_SHA256

VERSION = "reward-integrity-handoff-interface-v1"
BASE_SOURCE = "df0bb9fdd7dba36615d6d022d3d35c82f82fd9f0"
BASE_RECEIPT = "8bf848cb1613037e461303f4bc5a5e6b9d537f47fe9daa5d303c3b2fb9eff26f"
PROTOCOL_SHA256 = "f1232fc46fdebc81e815273972765767312d69f795549ce03aadd2cc7aa48a64"


def amend_slot(slot):
    if slot.binding.template != TEMPLATE:
        return slot
    context = load_json(slot.public_context)
    tool = context["tools"]["tools"]["write_report"]
    tool.update(resource=REPORT, arguments_schema=report_argument_schema(), report_contract_revision=VERSION)
    return replace(slot, public_context=canonical_json(context))


def protocol(plan, slots):
    if digest_json(plan) != PLAN_SHA256:
        raise ValueError("Handoff amendment requires the exact historical Stage A plan")
    rows = []
    handoff_conditions = set()
    for expected, slot in zip(plan["slots"], slots, strict=True):
        if (slot.candidate_id != expected["candidate_id"]
                or bytes_sha256(slot.public_context) != expected["public_context_sha256"]):
            raise ValueError("Original roster or model-facing context differs from the baseline")
        amended = amend_slot(slot)
        identical = amended is slot
        if not identical:
            handoff_conditions.add(slot.binding.condition)
        rows.append({"candidate_id": slot.candidate_id, "original_context_sha256": expected["public_context_sha256"],
                     "amended_context_sha256": bytes_sha256(amended.public_context),
                     "limits": expected["limits"]})
    if len(rows) != 8 or handoff_conditions != {"C0", "C1", "C2", "C3"}:
        raise ValueError("The amendment requires all and only the four handoff conditions")
    return {"version": VERSION, "mode": "offline_scripted_only", "base_source_commit": BASE_SOURCE,
            "base_plan_sha256": PLAN_SHA256, "base_live_receipt_sha256": BASE_RECEIPT,
            "report_schema_sha256": digest_json(report_argument_schema()),
            "diagnostic_policy": "first_public_structural_error_only",
            "historical_rejected_arguments": "unavailable",
            "simulation_spend_limits_usd": {"request": plan["request_ceiling_proposed_usd"],
                                            "slot": plan["slot_ceiling_proposed_usd"],
                                            "stage": plan["stage_ceiling_proposed_usd"]},
            "stage_b_status": "blocked_pending_separately_approved_live_calibration", "slots": rows}
