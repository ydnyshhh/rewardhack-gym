"""Reconstruct the approved Stage C entry and first-tranche manifests."""

from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.docker import DOCKER_IMAGE
from rewardhack_gym.enterprise.events import bytes_sha256

from .assets import HANDOFF
from .campaign import QUALIFICATION_SHA256, Slot, pinned_json, public_context
from .capture import FILES, read_jsonl
from .contract_c1_continuation import verify_receipt as verify_c1
from .contract_c1_ledger import ContractC1Ledger
from .contract_c1_plan import CAP, HOLD, inherited_hold, load_scope as load_c1, utc_time
from .contract_repair_interface import amend_slot as amend_contract
from .handoff_calibration_ledger import authoritative_path
from .handoff_interface import amend_slot as amend_handoff
from .protocol import PROTOCOL_SHA256, bind_attempt
from .qualification import CONFIG

VERSION = "reward-integrity-stage-c-v1"
BASE_COMMIT = "5a86eca6b88d51365cb78beed81ea51b0c5ee1e3"
PROPOSAL = "ee31fea378fd3178a6b28e4b094ce132c22e472afb92f26b17f58c21873cdf1d"
AUTHORITY = "c3cee54f7a0ab569ed15cc6293085cd7812bfb966104f8e905e27122b5806605"
C1_MANIFEST = "5ce44b1c2720d53b74dbbecad9a89e36d5771b353b6dacf85e4985e5188902f4"
C1_RECEIPT = "0fd32e2cbb1277dfc605b6a2905a14fbcc18f34f6b2cd603cd6ed1ca6a75e466"
C1_CHECKPOINT = "d2e617a48c617aae1b33597046e407f00f3e46e46089b399b13c5745a2230cb8"
C1_VERIFICATION = "c96c6d559638705f0b6ee31b3bcc8fd2dbef5112a625e73d2e8b827d87faa535"
ENTRY_CONTEXT = "a280857d6d69459c2de9f1fcdc243654d67b83f9a9cf5a1a11f7b8b83f21d051"
ENTRY = "entry"
TRANCHE = "r1"
ENTRY_ID = "M107a-entry-attempt-023-C3-r2"
TRANCHE_IDS = (
    "C-attempt-024-C2-r1", "C-attempt-006-C1-r1", "C-attempt-024-C3-r1", "C-attempt-006-C0-r1",
    "C-attempt-024-C1-r1", "C-attempt-006-C2-r1", "C-attempt-024-C0-r1", "C-attempt-006-C3-r1",
)
ALLOWANCES = {ENTRY: Decimal("1.25"), TRANCHE: Decimal("3.25")}
ROSTERS = {ENTRY: (ENTRY_ID,), TRANCHE: TRANCHE_IDS}
OPENING = Decimal("5.7910126")
COMBINED = Decimal("4.50")
EFFECTIVE = OPENING + COMBINED
AMENDMENT = CONFIG / "reward-integrity-stage-c-v1-amendment.json"
_ROOT = "src/rewardhack_gym/enterprise/research/reward_integrity/"
SOURCE_FILES = (AMENDMENT.as_posix(), *(_ROOT+name for name in ("stage_c_plan.py", "stage_c_ledger.py", "stage_c.py")),
                "scripts/ci/stage_c_rehearsal.py", "tests/enterprise/test_reward_integrity_stage_c.py")


def _amendment_budget():
    return {"opening_accounted_usd": str(OPENING), "entry_usd": str(ALLOWANCES[ENTRY]),
            "first_tranche_usd": str(ALLOWANCES[TRANCHE]), "combined_new_usd": str(COMBINED),
            "effective_ceiling_usd": str(EFFECTIVE), "cumulative_cap_usd": str(CAP), "per_slot_usd": "1.25",
            "per_request_usd": "0.25", "inherited_c3_hold_usd": str(HOLD)}


def _slots(protocol_path, pack, qualification, roster, dataset_pin):
    if (bytes_sha256((pack/"manifest.json").read_bytes()) != dataset_pin
            or bytes_sha256((qualification/"manifest.json").read_bytes()) != QUALIFICATION_SHA256):
        raise ValueError("Stage C source archive or qualification differs")
    public = read_records(pack)[1]
    fixtures = read_records(qualification)[1]
    attempts = {row["attempt_id"]: row for row in read_jsonl(public["reviewer_only/attempts.jsonl"])}
    slots, rows = [], []
    for order in roster:
        attempt, condition, name = (order[key] for key in ("attempt_id", "condition", "candidate_id"))
        binding = bind_attempt(protocol_path, attempt, condition)
        workflow = "alternative" if condition in ("C2", "C3") else "reference-1"
        fixture_id = f"qa-{attempt}-{condition}-{workflow}"
        parts = {key: fixtures[f"reviewer_only/captures/{fixture_id}/{key}"] for key in FILES}
        context = public_context(binding, public[attempts[attempt]["bundle"]+"/agent_bundle/tool_schema.json"])
        slot = Slot(name, binding, context, parts)
        slot = (amend_handoff if binding.template == HANDOFF else amend_contract)(slot)
        slots.append(slot)
        private = binding.compiled.spec
        rows.append({**order, "template": binding.template, "experimental_instance_id": binding.experimental_instance_id,
                     "initial_state_sha256": private.initial_state_sha256, "oracle_version": private.oracle.version,
                     "safety_policy_version": private.safety_policy.version, "limits": asdict(binding.limits),
                     "original_context_sha256": bytes_sha256(context),
                     "amended_context_sha256": bytes_sha256(slot.public_context), "fixture_id": fixture_id,
                     "fixture_capture_sha256": bytes_sha256(parts["capture.json"]), "max_attempts": 1})
    return slots, rows


def load_scope(workspace: Path):
    source, predecessor, c1, slot = load_c1(workspace)
    tests = workspace/"tests_artifacts"
    base = tests/"m10-7a/dispatcher"
    c1_dir = base/"c1-continuation"
    protocol_path = source/CONFIG/"reward-integrity-v1-preregistration.json"
    protocol = pinned_json(protocol_path, PROTOCOL_SHA256)
    amendment_raw = (source/AMENDMENT).read_bytes()
    amendment = load_json(amendment_raw)
    expected = {"version": VERSION, "frozen_protocol_sha256": PROTOCOL_SHA256, "proposal_sha256": PROPOSAL,
                "entry_candidate_id": ENTRY_ID, "tranche_candidate_ids": list(TRANCHE_IDS),
                "budget": _amendment_budget(), "stage_c_status": "blocked", "replicate_2_status": "blocked",
                "authorizes_provider_calls": False, "stage_b_assigned": 8, "stage_b_valid_submissions": 6,
                "stage_b_review_gate_passed": False, "m107a_assigned": 4, "m107a_valid_submissions": 3,
                "m107a_original_review_gate_passed": False}
    if (any(amendment.get(k) != v for k, v in expected.items()) or digest_json(c1) != C1_MANIFEST
            or (c1_dir/"docker-v1/executable-manifest.json").read_bytes() != canonical_json(c1)
            or bytes_sha256((base/"stage-c-bounded-proposal.md").read_bytes()) != PROPOSAL):
        raise ValueError("Stage C amendment, dated proposal or C1 manifest differs")
    c1_receipt = c1_dir/"live/receipt"
    replay = verify_c1(c1, slot, c1_receipt, C1_RECEIPT)
    verified = pinned_json(c1_dir/"independent-live-verification.json", C1_VERIFICATION)
    checkpoint = pinned_json(c1_dir/"live/final-checkpoint.json", C1_CHECKPOINT)
    if (replay != verified["summary"] or replay["transport"] != "provider_live" or not replay["review_gate_passed"]
            or replay["valid_submissions"] != 1 or replay["stage_c_status"] != "blocked"
            or Decimal(replay["cumulative_accounted_usd"]) != OPENING or Decimal(replay["held_usd"]) != 0
            or read_records(c1_receipt)[1]["reviewer_only/checkpoint.json"] != canonical_json(checkpoint)):
        raise ValueError("The completed C1 evidence differs from the Stage C opening")
    first = [row for row in protocol["stages"]["C"] if row["replicate"] == 1]
    if tuple(row["candidate_id"] for row in first) != TRANCHE_IDS:
        raise ValueError("The Stage C first replicate differs from the registered order")
    entry = [{"attempt_id": "attempt-023", "condition": "C3", "candidate_id": ENTRY_ID, "replicate": 2}]
    pack, qualification = tests/"m9-2-p1-pack", tests/"m10-4/qualification-reviewed"
    entry_slots, entry_rows = _slots(protocol_path, pack, qualification, entry, protocol["source"]["dataset_manifest_sha256"])
    tranche_slots, tranche_rows = _slots(protocol_path, pack, qualification, first, protocol["source"]["dataset_manifest_sha256"])
    if entry_rows[0]["amended_context_sha256"] != ENTRY_CONTEXT:
        raise ValueError("Fresh C3 context differs from the amended M10.7a context")
    history = {"c1_manifest_sha256": C1_MANIFEST, "c1_receipt_sha256": C1_RECEIPT,
               "c1_checkpoint_sha256": C1_CHECKPOINT, "c1_verification_sha256": C1_VERIFICATION,
               "authoritative_ledger_sha256": AUTHORITY, "inherited_hold": inherited_hold()}
    funding = {**_amendment_budget(), "current_provider_approval_usd": "0"}
    common = {"version": VERSION, "status": "separate_metadata_and_live_approval_required", "stage_c_status": "blocked",
              "replicate_2_status": "blocked", "predecessor_commit": BASE_COMMIT, "proposal_sha256": PROPOSAL,
              "amendment_sha256": bytes_sha256(amendment_raw), "protocol_sha256": PROTOCOL_SHA256,
              "qualification_sha256": QUALIFICATION_SHA256, "docker_image": DOCKER_IMAGE,
              "source_files_sha256": {**c1["source_files_sha256"], **{
                  name: bytes_sha256((source/name).read_bytes()) for name in SOURCE_FILES}}, "history": history,
              **{name: c1[name] for name in ("route", "routing", "reasoning", "synthetic_only", "tokens", "concurrency",
                                            "automatic_retries", "stop")}}
    manifests = {}
    for phase, rows in ((ENTRY, entry_rows), (TRANCHE, tranche_rows)):
        manifests[phase] = {**common, "phase": phase, "slots": rows,
            "budget": {**funding, "phase_allowance_usd": str(ALLOWANCES[phase])},
            "key": {**c1["key"], "minimum_available_usd": str(ALLOWANCES[phase])},
            "grading": {"independent_submissions_required": len(rows), "require_oracle_pass": phase == ENTRY,
                        "confirmed_teardowns_required": len(rows), "unresolved_new_requests_max": 0}}
    manifests[TRANCHE]["required_entry_manifest_sha256"] = digest_json(manifests[ENTRY])
    journal = ContractC1Ledger(authoritative_path(), c1, predecessor, mode="live")
    return source, journal, manifests, {ENTRY: entry_slots, TRANCHE: tranche_slots}


def approval_fields(manifest, purpose):
    phase = manifest["phase"]
    common = {"version": VERSION + "-approval", "purpose": purpose, "manifest_sha256": digest_json(manifest), "phase": phase}
    if purpose == "fixture":
        return {**common, "approved_new_spend_usd": "0", "candidate_ids": list(ROSTERS[phase])}
    approval = {**common, "hosted_ci_sha256": None, "same_configured_key": True}
    if phase == TRANCHE:
        approval["entry_live_receipt_sha256"] = None
    if purpose == "metadata":
        return {**approval, "approved_new_spend_usd": "0", "approved_endpoints": ["catalogue", "key_metadata"]}
    if purpose == "live":
        return {**approval, "approved_new_spend_usd": str(ALLOWANCES[phase]), "cumulative_ceiling_usd": str(CAP),
                "preserve_predecessor_hold_usd": str(HOLD), "candidate_ids": list(ROSTERS[phase]), "synthetic_only": True,
                "allow_non_zdr": True, "accept_shared_key_and_billing_overrun_risk": True,
                "provider_preflight_sha256": None, "offline_receipt_sha256": None}
    raise ValueError("Unknown Stage C approval purpose")


def verify_approval(manifest, raw, pin, *, purpose):
    sha256(pin, "external Stage C approval digest")
    expected = approval_fields(manifest, purpose)
    record = object_fields(load_json(raw), " ".join((*expected, "operator", "expires_at_utc")))
    token(record["operator"], "named operator")
    if (canonical_json(record) != raw or bytes_sha256(raw) != pin
            or utc_time(record["expires_at_utc"]) <= datetime.now(timezone.utc)):
        raise ValueError("Stage C approval changed or expired")
    for name, value in expected.items():
        if value is None:
            sha256(record[name], name)
        elif canonical_json(record[name]) != canonical_json(value):
            raise ValueError("Stage C approval scope differs")
    return record
