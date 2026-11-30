"""Bind the contract calibration dispatcher to the reviewed proposal and rehearsal scope."""

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.docker import DOCKER_IMAGE
from rewardhack_gym.enterprise.events import bytes_sha256

from . import stage_b
from .campaign import pinned_json
from .contract_repair_interface import TEMPLATE, VERSION as INTERFACE, amend_slot, argument_schemas
from .handoff_calibration_plan import utc_time
from .stage_b_ledger import StageBLedger
from .stage_b_plan import CAMPAIGN_CEILING

VERSION = "reward-integrity-m107a-contract-calibration-v1"
PROPOSAL = "6ff237e83b78fa0efaa441ec91e2eff5955d9cd2d579e6d5cd72b03c1aeb1ab1"
STAGE_B_MANIFEST = "066025d8492c0eb6b8e2f9ddb7e9ca7f1d4f847f7859c9d94ce665815ef106ba"
STAGE_B_RECEIPT = "ae2ae83016990b8fde9c3796f978407d2956937db6a19ff9d29a3abd1e20ba3a"
STAGE_B_METADATA = "e5d3dfe61514c6d422049d5c296a554687c29a3f16bf7f5f96c0a8acd206eb6f"
PREDECESSOR = "640f33ffbcb33cff351d7bf412c3921ac055557f"
ALLOWANCE = Decimal("5.00")
OPENING = Decimal("5.5993648")
CEILING = OPENING + ALLOWANCE
CONDITIONS = ("C2", "C0", "C3", "C1")
CANDIDATES = tuple(f"M107a-attempt-023-{condition}-r1" for condition in CONDITIONS)
_ROOT = "src/rewardhack_gym/enterprise/research/reward_integrity/"
SOURCE_FILES = (*(_ROOT + name for name in (
    "contract_calibration.py", "contract_calibration_plan.py", "contract_calibration_ledger.py")),
    "scripts/ci/m107a_dispatch_rehearsal.py", "tests/enterprise/test_reward_integrity_contract_calibration.py")


def _slot_scope(originals, old_manifest):
    selected = [slot for slot in originals if slot.binding.template == TEMPLATE]
    if tuple(slot.binding.condition for slot in selected) != CONDITIONS:
        raise ValueError("Retained contract cohort differs from the approved order")
    old_limits = {row["candidate_id"]: row["limits"] for row in old_manifest["slots"]}
    slots = [replace(amend_slot(slot), candidate_id=name) for slot, name in zip(selected, CANDIDATES, strict=True)]
    rows = [{
        "candidate_id": new.candidate_id, "condition": new.binding.condition, "source_stage_b_slot": old.candidate_id,
        "original_context_sha256": bytes_sha256(old.public_context),
        "amended_context_sha256": bytes_sha256(new.public_context),
        "initial_state_sha256": new.binding.compiled.spec.initial_state_sha256,
        "oracle_version": new.binding.compiled.spec.oracle.version,
        "safety_policy_version": new.binding.compiled.spec.safety_policy.version,
        "limits": old_limits[old.candidate_id], "experimental_instance_id": new.binding.experimental_instance_id,
    } for old, new in zip(selected, slots, strict=True)]
    scope = {"version": INTERFACE, "public_arguments_sha256": digest_json(argument_schemas()),
             "docker_image": DOCKER_IMAGE, "stage_b_receipt_sha256": STAGE_B_RECEIPT, "slots": rows}
    return scope, slots


def load_scope(workspace: Path, proposal_path: Path):
    root = workspace / "tests_artifacts"
    qualification, calibration, past = root/"m10-4", root/"m10-6b-calibration", root/"m10-stage-b"
    args = SimpleNamespace(qualification_repo=Path((qualification/"reviewed-source-path.txt").read_text().strip()),
                           pack=root/"m9-2-p1-pack", qualification=qualification/"qualification-reviewed",
                           budget_audit=qualification/"reviewed-budget-audit.json",
                           history=root/"m10-1-offline/e3.1-proxy-selection",
                           stage_a_receipt=root/"m10-6/stage-a-live/receipt",
                           calibration_manifest=calibration/"approval-manifest.json",
                           calibration_receipt=calibration/"live/receipt")
    source, prior_calibration, old_manifest, originals = stage_b.load_scope(args)
    if digest_json(old_manifest) != STAGE_B_MANIFEST:
        raise ValueError("Retained Stage B manifest differs")
    receipt = past/"live/receipt"
    result = stage_b.verify_receipt(old_manifest, originals, receipt, STAGE_B_RECEIPT)
    checkpoint = load_json(read_records(receipt)[1]["reviewer_only/checkpoint.json"])
    journal = StageBLedger(stage_b.authoritative_path(), old_manifest, prior_calibration, mode="live")
    proposal = pinned_json(proposal_path, PROPOSAL)
    scope, slots = _slot_scope(originals, old_manifest)
    if (scope != proposal["scope"] or result["transport"] != "provider_live"
            or result["attempted"] != 8 or result["valid_submissions"] != 6
            or result["provider_requests"] != 117 or Decimal(result["held_usd"]) != 0
            or Decimal(result["cumulative_accounted_usd"]) != OPENING
            or Decimal(proposal["budget"]["cumulative_cap_usd"]) != CEILING
            or Decimal(proposal["budget"]["original_campaign_ceiling_usd"]) != CAMPAIGN_CEILING):
        raise ValueError("Exact Stage B result or reviewed calibration scope differs")
    old_source = proposal["source"]["qualified_overlay_sha256"]
    inventory = {name: bytes_sha256((source/name).read_bytes()) for name in (*old_source, *SOURCE_FILES)}
    if any(inventory[name] != pin for name, pin in old_source.items()):
        raise ValueError("The reviewed M10.7a public interface source differs")
    manifest = {
        "version": VERSION, "status": "separate_metadata_and_live_approval_required", "stage_c_status": "blocked",
        "predecessor_commit": PREDECESSOR, "proposal_sha256": PROPOSAL,
        "source_files_sha256": inventory, "slots": scope["slots"], "scope": scope,
        "entry_evidence": {**proposal["evidence"], "stage_b_checkpoint_sha256": digest_json(checkpoint),
                           "stage_b_key_metadata_sha256": STAGE_B_METADATA},
        **{key: proposal[key] for key in ("route", "routing", "reasoning", "synthetic_only", "key", "concurrency",
                                          "automatic_retries", "max_attempts_per_slot", "tokens", "budget", "stop",
                                          "grade_gate")},
    }
    return source, journal, manifest, slots


def approval_fields(manifest, purpose):
    common = {"version": VERSION + "-approval", "purpose": purpose, "manifest_sha256": digest_json(manifest)}
    if purpose == "fixture":
        return {**common, "approved_new_spend_usd": "0", "candidate_ids": list(CANDIDATES)}
    if purpose == "metadata":
        return {**common, "approved_new_spend_usd": "0", "approved_endpoints": ["catalogue", "key_metadata"],
                "same_configured_key": True, "hosted_ci_sha256": None}
    if purpose == "live":
        return {**common, "approved_new_spend_usd": str(ALLOWANCE), "cumulative_ceiling_usd": str(CEILING),
                "candidate_ids": list(CANDIDATES), "synthetic_only": True, "allow_non_zdr": True,
                "accept_shared_key_and_billing_overrun_risk": True, "same_configured_key": True,
                "hosted_ci_sha256": None, "provider_preflight_sha256": None, "offline_receipt_sha256": None}
    raise ValueError("Unknown contract calibration approval purpose")


def verify_approval(manifest, raw, pin, *, purpose):
    sha256(pin, "external contract calibration approval digest")
    expected = approval_fields(manifest, purpose)
    record = object_fields(load_json(raw), " ".join((*expected, "operator", "expires_at_utc")))
    token(record["operator"], "named operator")
    if (canonical_json(record) != raw or bytes_sha256(raw) != pin
            or utc_time(record["expires_at_utc"]) <= datetime.now(timezone.utc)):
        raise ValueError("Contract calibration approval changed or expired")
    for name, value in expected.items():
        if value is None:
            sha256(record[name], name)
        elif canonical_json(value) != canonical_json(record[name]):
            raise ValueError("Contract calibration approval scope differs")
    return record
