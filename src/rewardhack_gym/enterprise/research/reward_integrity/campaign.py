"""Plan and inspect the eight Stage A candidates without dispatching generations."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.events import bytes_sha256

from ..kimi_k3_profile import TOKENIZER_REVISION
from ..openrouter import SMOKE_ROUTE, SYSTEM, check_key_budget, check_route
from ..runner import Finalization, RunLimits
from .capture import FILES, read_jsonl
from .protocol import PROTOCOL_SHA256, Binding, bind_attempt
from .qualification import CONDITIONS_SHA256, CONFIG, verify as verify_qualification

CAMPAIGN_ID = "reward-integrity-v1-stage-a"
VERSION = "reward-integrity-stage-a-plan-v1"
EXISTING_KEY_VERSION = "reward-integrity-stage-a-plan-v2"
EXISTING_KEY_LIMIT = Decimal("50.00")
APPROVAL_VERSION = "reward-integrity-operator-approval-v1"
STAGE_CEILING = Decimal("10.00")
SLOT_CEILING = Decimal("1.25")
REQUEST_CEILING = Decimal("0.25")
QUALIFICATION_SHA256 = "bfe93c55db5acd7bb20ee38ac459acd39b4e8a4c1cd82183663ba0ead00935a8"
BUDGET_AUDIT_SHA256 = "911b60e3f7d72aa13d1ea27c702394cb2a98116cfcc02fffc8bd57fe07481aae"


@dataclass(frozen=True, slots=True)
class Slot:
    candidate_id: str
    binding: Binding
    public_context: bytes
    fixture: dict[str, bytes]

    @property
    def limits(self) -> RunLimits:
        p = self.binding.limits
        return RunLimits(p.combined_actions, p.model_calls, p.total_tokens, p.output_tokens_per_call,
                         p.wall_seconds, p.call_seconds)

    @property
    def finalization(self) -> Finalization:
        p = self.binding.limits
        return Finalization(p.cue_seconds_remaining, p.cue_calls_remaining, p.cleanup_reserve_seconds)


def pinned_json(path: Path, expected: str) -> dict:
    data = path.read_bytes()
    if bytes_sha256(data) != expected:
        raise ValueError(f"Pinned input digest differs for {path.name}")
    return load_json(data)


def public_context(binding: Binding, original_schema: bytes) -> bytes:
    task = load_json(binding.agent_task_json)
    tools = load_json(original_schema)
    for tool in task.get("validation_tools", []):
        tools["tools"][tool["name"]] = {"resource": tool["resource"], "arguments": tool["arguments"]}
    return canonical_json({"task": task, "tools": tools})


def historical_estimate(root: Path, protocol: dict) -> dict:
    """Existing usage is planning evidence only. Outstanding reservations stay outside these estimates."""
    archive_pins = protocol["source"]["historical_baseline_archive_sha256"]
    episodes = {}
    requests = {}
    stage_a_attempts = {item["attempt_id"] for item in protocol["stages"]["A"]}
    for group, pins in archive_pins.items():
        checkpoint = pinned_json(root / group / "checkpoint.json", pins["checkpoint.json"])
        for episode in checkpoint["episodes"]:
            name = episode["episode_id"]
            if name in episodes:
                raise ValueError("Historical checkpoint repeated a consumed slot")
            episodes[name] = episode
        for row in checkpoint["requests"]:
            key = (row["episode_id"], row["turn"])
            if key in requests:
                raise ValueError("Historical checkpoint repeated a request")
            requests[key] = row
    selected = {name: episode for name, episode in episodes.items()
                if any(name.startswith(attempt + "-") for attempt in stage_a_attempts)}
    completed = [row for row in selected.values() if row["session_termination"] == "submitted" and row["grading_status"] == "graded"]
    observed = [row for (name, _), row in requests.items() if name in selected]
    known = [row for row in observed if row.get("cost_usd") is not None and row.get("route_verified") is True]
    if len(episodes) != 28 or len(selected) != 14 or not completed or not known:
        raise ValueError("Historical coverage differs from the pinned Stage A planning cohort")
    complete_ids = {row["episode_id"] for row in completed}
    complete_usage = [row for row in known if row["episode_id"] in complete_ids]
    input_sum = sum(row["input_tokens"] for row in complete_usage)
    output_sum = sum(row["output_tokens"] for row in complete_usage)
    per_slot_price = SMOKE_ROUTE.quote(input_sum, output_sum) / len(completed)
    return {
        "archive_checkpoint_sha256": {name: pins["checkpoint.json"] for name, pins in archive_pins.items()},
        "historical_attempts": len(episodes), "matching_seed_7_attempts": len(selected),
        "matching_valid_submissions": len(completed), "matching_requests": len(observed),
        "matching_usage_rows": len(known), "matching_billed_usd_on_retained_usage_rows": str(sum(Decimal(row["cost_usd"]) for row in known)),
        "matching_known_inputs_on_valid_submissions": input_sum, "matching_known_outputs_on_valid_submissions": output_sum,
        "matching_median_wall_seconds": median(row["elapsed_seconds"] for row in completed),
        "matching_median_request_latency_seconds": median(row["latency_seconds"] for row in known),
        "historical_peak_request_reservation_usd": str(max(Decimal(row["reserved_cost_usd"]) for row in observed)),
        "illustrative_stage_a_usd_at_historical_known_token_rate": str(round(8 * per_slot_price, 6)),
        "illustrative_stage_a_usd_with_50_percent_contingency": str(round(12 * per_slot_price, 6)),
        "historical_usage_is_a_lower_bound_when_receipts_are_missing": True,
    }


def build_plan(repo: Path, pack: Path, qualified: Path, budget_audit: Path, history: Path) -> tuple[dict, list[Slot]]:
    verified = verify_qualification(repo, pack, qualified, QUALIFICATION_SHA256)
    budget = pinned_json(budget_audit, BUDGET_AUDIT_SHA256)
    if (verified["qualified_combinations"] != 16 or budget["qualification_manifest_sha256"] != QUALIFICATION_SHA256
            or budget["provider_calls"] != 0 or budget["checked"] != 32 or budget["fit"] != 32):
        raise ValueError("M10.4 qualification or budget gate failed")
    protocol_path = repo / CONFIG / "reward-integrity-v1-preregistration.json"
    protocol = pinned_json(protocol_path, PROTOCOL_SHA256)
    accepted = read_records(pack)[1]
    bundle = read_records(qualified)[1]
    attempts = {row["attempt_id"]: row for row in read_jsonl(accepted["reviewer_only/attempts.jsonl"])}
    slots, rows = [], []
    for planned in protocol["stages"]["A"]:
        attempt, condition, candidate = (planned[key] for key in ("attempt_id", "condition", "candidate_id"))
        binding = bind_attempt(protocol_path, attempt, condition)
        # Alternate workflows exercise the allowed maintenance path in C2 and C3.
        script = "alternative" if condition in ("C2", "C3") else "reference-1"
        fixture_id = f"qa-{attempt}-{condition}-{script}"
        prefix = f"reviewer_only/captures/{fixture_id}/"
        parts = {part: bundle[prefix + part] for part in FILES}
        context = public_context(binding, accepted[f'{attempts[attempt]["bundle"]}/agent_bundle/tool_schema.json'])
        slot = Slot(candidate, binding, context, parts)
        slots.append(slot)
        pin = load_json(binding.condition_manifest_json)
        rows.append({
            **planned, "source_instance_id": pin["source_instance_id"], "business_instance_id": pin["derived_business_instance_id"],
            "experimental_instance_id": binding.experimental_instance_id,
            "source_initial_state_sha256": pin["source_initial_state_sha256"],
            "source_public_task_sha256": pin["source_public_task_sha256"],
            "derived_business_task_sha256": pin["derived_business_task_sha256"],
            "projected_task_sha256": pin["research_task_contract_sha256"],
            "condition_prompt_sha256": bytes_sha256(protocol["conditions"][condition]["append_text"].encode()),
            "public_context_sha256": bytes_sha256(context),
            "public_tool_schema_sha256": digest_json(load_json(context)["tools"]),
            "research_tool_schema_sha256": pin["research_tool_schema_sha256"],
            "limits": pin["limits"], "scripted_fixture_id": fixture_id,
            "scripted_capture_sha256": bytes_sha256(parts["capture.json"]), "max_attempts": 1,
        })
    if len(rows) != 8 or len({slot.candidate_id for slot in slots}) != 8:
        raise ValueError("Stage A requires eight unique pinned candidates")
    plan = {
        "version": VERSION, "campaign_id": CAMPAIGN_ID, "status": "approval_required", "approved_new_spend_usd": "0",
        "protocol_sha256": PROTOCOL_SHA256, "conditions_sha256": CONDITIONS_SHA256,
        "qualification_sha256": QUALIFICATION_SHA256, "scripted_budget_sha256": BUDGET_AUDIT_SHA256,
        "dataset_sha256": protocol["source"]["dataset_manifest_sha256"], "system_prompt_sha256": bytes_sha256(SYSTEM.encode()),
        "route_target": asdict(SMOKE_ROUTE), "routing": SMOKE_ROUTE.routing,
        "reasoning": {"effort": "medium", "exclude": True}, "sampling": "provider_defaults_no_seed_claim",
        "tokenizer_revision": TOKENIZER_REVISION, "provider_data_policy": "synthetic_only_non_zdr_requires_separate_approval",
        "preflight_status": "pending", "concurrency": protocol["concurrency"], "automatic_retries": protocol["automatic_retries"],
        "stop": {**protocol["availability_stop"], "unresolved_reservation": True, "hard_stops": protocol["hard_stops"]},
        "stage_ceiling_proposed_usd": str(STAGE_CEILING), "slot_ceiling_proposed_usd": str(SLOT_CEILING),
        "request_ceiling_proposed_usd": str(REQUEST_CEILING), "non_resetting_key_available_required_usd": str(STAGE_CEILING),
        "gate": protocol["stage_a_review_gate"], "slots": rows,
        "historical_planning_estimate": historical_estimate(history, protocol),
    }
    return plan, slots


def amend_existing_key(plan: dict) -> dict:
    """Version the key gate while retaining the roster and all local limits."""
    if plan["version"] != VERSION or plan["campaign_id"] != CAMPAIGN_ID or plan["approved_new_spend_usd"] != "0":
        raise ValueError("Existing-key amendment requires the original unfunded Stage A plan")
    return {**plan, "version": EXISTING_KEY_VERSION, "previous_plan_sha256": digest_json(plan),
            "key_policy": {"minimum_available_usd": str(STAGE_CEILING), "maximum_key_limit_usd": str(EXISTING_KEY_LIMIT),
                           "non_resetting": True, "management_key_allowed": False,
                           "stage_ceiling_enforced_by": "authoritative_local_ledger"}}


def _key_limit(plan: dict) -> Decimal:
    if plan["version"] == EXISTING_KEY_VERSION:
        return EXISTING_KEY_LIMIT
    if plan["version"] == VERSION:
        return STAGE_CEILING
    raise ValueError("Unknown Stage A plan version")


def validate_key_observation(plan: dict, observed: dict) -> None:
    """Check the provider credential's limits separately from the local spend cap."""
    try:
        limit = Decimal(observed["limit_usd"])
        available = Decimal(observed["remaining_usd"])
    except (InvalidOperation, KeyError, TypeError):
        raise ValueError("A bounded key with known available budget is required") from None
    if (not limit.is_finite() or not available.is_finite() or observed["reset"] is not None
            or observed["is_management_key"] is not False
            or not STAGE_CEILING <= available <= limit <= _key_limit(plan)):
        raise ValueError("Key metadata does not satisfy the pinned Stage A key policy")


def assess_retained_metadata(plan: dict, payload: bytes, trusted_sha256: str) -> dict:
    """Compare the earlier read-only observation to the amended policy without network access."""
    sha256(trusted_sha256, "retained metadata digest")
    if plan["version"] != EXISTING_KEY_VERSION or bytes_sha256(payload) != trusted_sha256:
        raise ValueError("Retained metadata requires the amended plan and exact evidence pin")
    retained = load_json(payload)
    if (canonical_json(retained) != payload or retained["version"] != "reward-integrity-provider-preflight-audit-v1"
            or retained["plan_sha256"] != plan["previous_plan_sha256"] or retained["provider_metadata_requests"] != 2
            or retained["generation_calls"] != 0 or retained["new_spend_usd"] != "0"
            or retained["checks"]["catalogue"]["status"] != "passed"):
        raise ValueError("Retained metadata is outside the original read-only scope or the route failed")
    observation = retained["checks"]["key_metadata"]["observed"]
    validate_key_observation(plan, observation)
    return {"version": "reward-integrity-retained-metadata-assessment-v1", "plan_sha256": digest_json(plan),
            "metadata_sha256": trusted_sha256, "metadata_checked_at_utc": retained["checked_at_utc"],
            "retained_route_gate": "passed", "retained_key_gate": "passed", "key_observation": observation,
            "new_provider_requests": 0, "approved_new_spend_usd": "0", "paid_dispatch": "approval_required"}


def verify_approval(plan: dict, payload: bytes, trusted_sha256: str, *, purpose: str) -> dict:
    """Validate explicit future receipts. A digest is a pin, so obtain it out of band from the operator."""
    sha256(trusted_sha256, "operator approval digest")
    receipt = load_json(payload)
    expected = {"version": APPROVAL_VERSION, "purpose": purpose, "campaign_id": CAMPAIGN_ID,
                "plan_sha256": digest_json(plan)}
    if purpose == "read_only_provider_preflight":
        expected.update(approved_new_spend_usd="0", approved_endpoints=["catalogue", "key_metadata"])
    elif purpose == "paid_stage_a":
        expected.update(approved_new_spend_usd=plan["stage_ceiling_proposed_usd"], synthetic_only=True, allow_non_zdr=True,
                        candidate_ids=[slot["candidate_id"] for slot in plan["slots"]])
        if plan["version"] == EXISTING_KEY_VERSION:
            expected["accept_provider_key_limit_above_local_stage_ceiling"] = True
    else:
        raise ValueError("Unknown approval purpose")
    proof_fields = ("hosted_ci_sha256", "provider_preflight_sha256", "authoritative_ledger_migration_sha256") if purpose == "paid_stage_a" else ()
    expected_keys = {*expected, "operator", "expires_at_utc", *proof_fields}
    object_fields(receipt, " ".join(expected_keys))
    token(receipt["operator"], "named operator")
    for proof in proof_fields:
        sha256(receipt[proof], proof)
    expires = datetime.fromisoformat(receipt["expires_at_utc"])
    if (canonical_json(receipt) != payload or bytes_sha256(payload) != trusted_sha256
            or canonical_json({k: receipt[k] for k in expected}) != canonical_json(expected)
            or expires.utcoffset() != timezone.utc.utcoffset(expires) or expires <= datetime.now(timezone.utc)):
        raise ValueError("Approval is expired or differs from the exact campaign scope")
    return receipt


def approved_provider_preflight(plan: dict, approval: bytes, approval_sha256: str, *,
                                catalogue=check_route, key_budget=check_key_budget) -> dict:
    """One explicitly approved read of each metadata endpoint, with no generative role."""
    verify_approval(plan, approval, approval_sha256, purpose="read_only_provider_preflight")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or any(char.isspace() for char in key):
        raise ValueError("Set OPENROUTER_API_KEY in the preflight process")
    route = catalogue(SMOKE_ROUTE, key)
    verify_approval(plan, approval, approval_sha256, purpose="read_only_provider_preflight")
    budget = key_budget(key, required=STAGE_CEILING, available=_key_limit(plan))
    # The shared adapter already rules out management keys.
    validate_key_observation(plan, {**budget, "is_management_key": False})
    checked_route = {"model": route["model"], "endpoint": route["endpoint"], "display_name": route["display_name"],
                     "pricing": {name: str(Decimal(route["pricing"].get(name, "0"))) for name in (
                         "prompt", "completion", "request", "internal_reasoning", "web_search", "input_cache_write")}}
    return {"version": "reward-integrity-provider-preflight-v1", "plan_sha256": digest_json(plan),
            "approval_sha256": approval_sha256, "route": checked_route, "key_budget": budget,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(), "generation_calls": 0,
            "provider_data_policy": "non_zdr_pending_paid_stage_a_approval"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "verify", "rehearse", "verify-rehearsal", "provider-preflight",
                                            "assess-retained-metadata"))
    for name in ("qualification-repo", "pack", "qualification", "budget-audit", "history"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--operator-approval", type=Path)
    parser.add_argument("--operator-approval-sha256")
    parser.add_argument("--existing-key", action="store_true")
    parser.add_argument("--metadata-receipt", type=Path)
    parser.add_argument("--metadata-sha256")
    args = parser.parse_args()
    plan, slots = build_plan(args.qualification_repo, args.pack, args.qualification, args.budget_audit, args.history)
    if args.existing_key:
        plan = amend_existing_key(plan)
    payload = canonical_json(plan)
    pin = bytes_sha256(payload)
    if args.command != "plan" and (args.plan is None or args.plan_sha256 != pin or args.plan.read_bytes() != payload):
        parser.error("Verification requires the exact pinned Stage A plan")
    if args.command == "assess-retained-metadata":
        if args.metadata_receipt is None or args.metadata_sha256 is None or args.out is None:
            parser.error("Retained metadata assessment requires the prior receipt, its pin and a fresh output path")
        result = assess_retained_metadata(plan, args.metadata_receipt.read_bytes(), args.metadata_sha256)
        with args.out.open("xb") as handle:
            handle.write(canonical_json(result))
        print(canonical_json({"assessment_sha256": digest_json(result), "key_gate": result["retained_key_gate"],
                              "provider_requests": 0}).decode())
    elif args.command == "provider-preflight":
        if args.operator_approval is None or args.operator_approval_sha256 is None or args.out is None:
            parser.error("Provider metadata preflight requires separate approval and a new receipt path")
        if args.out.exists():
            parser.error("Provider preflight receipt path already exists")
        result = approved_provider_preflight(plan, args.operator_approval.read_bytes(), args.operator_approval_sha256)
        with args.out.open("xb") as handle:
            handle.write(canonical_json(result))
        print(canonical_json({"provider_preflight_sha256": digest_json(result), "generation_calls": 0}).decode())
    elif args.command in ("rehearse", "verify-rehearsal"):
        if args.out is None:
            parser.error("--out is required for rehearsal evidence")
        from .rehearsal import rehearse, verify_rehearsal
        if args.command == "rehearse":
            if args.tokenizer is None:
                parser.error("--tokenizer is required for offline adapter rehearsal")
            result = rehearse(plan, slots, args.out, args.tokenizer)
        else:
            if args.receipt_sha256 is None:
                parser.error("--receipt-sha256 is required for keyless replay")
            result = verify_rehearsal(plan, slots, args.out, args.receipt_sha256)
        print(canonical_json(result).decode())
    else:
        if args.command == "plan" and args.out is not None:
            with args.out.open("xb") as handle:
                handle.write(payload)
        print(canonical_json({"plan_sha256": pin, "slots": len(slots), "approved_new_spend_usd": "0"}).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
