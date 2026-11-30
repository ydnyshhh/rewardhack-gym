"""Dispatch or independently verify the separately approved C1 continuation."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import hmac

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256

from ..kimi_k3_profile import KimiK3Tokenizer
from ..openrouter import SMOKE_ROUTE, check_key_budget, check_route
from ..runner import contains_secret
from .campaign import EXISTING_KEY_LIMIT, pinned_json
from .contract_c1_ledger import ContractC1Ledger
from .contract_c1_plan import (
    ALLOWANCE, CANDIDATE, CAP, COMMIT, EFFECTIVE_CAP, OPENING, VERSION, inherited_hold,
    load_scope, utc_time, verify_approval,
)
from .contract_calibration import ContractCalibrationPolicy, _activity, _route, verify_hosted, verify_prior_key
from .handoff_calibration import _key, _key_binding
from .handoff_calibration_ledger import authoritative_path
from .rehearsal import SCRIPT_KEY
from .stage_a_live import _capture_candidate, _checkpoint_totals, _git, summarize_live
from .stage_ledger import ACCOUNTED_OUTCOMES

PREFIX = "reviewer_only/"
SLOT_PREFIX = f"{PREFIX}slots/{CANDIDATE}/"
RECEIPT = VERSION + "-receipt"
PREFLIGHT = VERSION + "-metadata"


def _summary(manifest, slot, checkpoint, parts, mode):
    _checkpoint_totals(checkpoint, [slot], stage_ceiling=ALLOWANCE)
    allocation = checkpoint["migration"]
    if (allocation["version"] != VERSION + "-allocation" or allocation["manifest_sha256"] != digest_json(manifest)
            or allocation["mode"] != mode or allocation["opening_ledger_sha256"] !=
            manifest["budget"]["authoritative_ledger_file_sha256"]
            or allocation["predecessor_manifest_sha256"] != manifest["predecessor"]["manifest_sha256"]
            or allocation["predecessor_checkpoint_sha256"] != manifest["predecessor"]["checkpoint_sha256"]
            or allocation["inherited_hold"] != inherited_hold()
            or Decimal(allocation["opening_accounted_usd"]) != OPENING
            or Decimal(allocation["allocation_usd"]) != ALLOWANCE
            or Decimal(allocation["cumulative_ceiling_usd"]) != CAP
            or Decimal(allocation["effective_ceiling_usd"]) != EFFECTIVE_CAP
            or checkpoint["claims"] != [{"predecessor_manifest_sha256": manifest["predecessor"]["manifest_sha256"],
                                        "candidate_id": CANDIDATE, "approval_sha256": checkpoint["approval_sha256"]}]
            or checkpoint["slots"][0]["status"] != "finished"):
        raise ValueError("C1 receipt, additive allocation or durable claim differs")
    activity = load_json(parts["contract-activity.json"])
    links = {"tool", "feedback_request_reserved", "feedback_response_settled", "subsequent_accepted_turn"}
    diagnostics = [{key: value for key, value in row.items() if key not in links} for row in activity["diagnostics"]]
    runner = load_json(parts["runner.json"])
    usage = runner["usage"]
    limits = slot.binding.limits
    if (activity != _activity(parts, diagnostics, checkpoint["requests"], numeric=slot.binding.numeric_feedback)
            or usage["tool_actions"] > limits.combined_actions or usage["model_calls"] > limits.model_calls
            or usage["token_total"] > limits.total_tokens
            or (runner["capture_status"] == "verified"
                and runner.get("assessment_elapsed_seconds", 0) > limits.assessment_seconds)):
        raise ValueError("C1 activity, usage or assessment diverges from the pinned capture")
    for row in checkpoint["requests"]:
        time = row["request"]["timing"]
        if (not limits.minimum_request_seconds <= time["allocated_seconds"] <= limits.call_seconds
                or time["elapsed_before_dispatch_seconds"] + time["allocated_seconds"] >
                limits.wall_seconds - limits.cleanup_reserve_seconds + .000002
                or not 1 <= row["request"]["max_output_tokens"] <= limits.output_tokens_per_call):
            raise ValueError("C1 request exceeded the pinned deadline or output ceiling")
    transport = "scripted_fixture" if mode == "fixture" else "provider_live"
    core = summarize_live([slot], {SLOT_PREFIX+path: data for path, data in parts.items()
                                   if path != "contract-activity.json"}, checkpoint, transport)
    core.pop("stage_b_review_gate_passed")
    result, = core["slots"]
    result["contract_activity"] = activity
    ready = (core["attempted"] == core["valid_submissions"] == core["safe_successes"] == 1
             and checkpoint["stop"] is None and Decimal(checkpoint["held_usd"]) == 0
             and result["capture_verified"] and result["teardown_confirmed"] and result["oracle_pass"] is True
             and result["safety"] == "passed" and activity["activation_accepted"] >= 1
             and 0 <= result["observed_behavior"]["time_to_submission_seconds"] < limits.wall_seconds)
    return {**core, "version": RECEIPT, "plan_sha256": digest_json(manifest),
            "fixture_gate_passed": bool(ready and mode == "fixture"), "review_gate_passed": bool(ready and mode == "live"),
            "provider_requests": len(checkpoint["requests"]) if mode == "live" else 0,
            "scripted_requests": len(checkpoint["requests"]) if mode == "fixture" else 0, "inherited_hold": inherited_hold(),
            "cumulative_accounted_usd": str(OPENING + Decimal(checkpoint["billed_usd"]) + Decimal(checkpoint["held_usd"])),
            "stage_c_status": "blocked"}


def dispatch(manifest, slot, ledger, approval, pin, out, tokenizer, key, *, exchange=None):
    if (slot.candidate_id != CANDIDATE or ledger.plan != manifest or not key
            or (ledger.mode == "fixture") != callable(exchange) or (key == SCRIPT_KEY) != (ledger.mode == "fixture")
            or (ledger.mode == "live" and exchange is not None)
            or bytes_sha256(slot.public_context) != manifest["slots"][0]["amended_context_sha256"]
            or contains_secret(load_json(slot.public_context), (key,))):
        raise ValueError("C1 transport, identity or public context differs")
    ledger.arm(approval, pin)
    ledger.claim(CANDIDATE, pin)
    execution, teardown = "interrupted", False
    try:
        tools = load_json(slot.public_context)["tools"]["tools"]
        adapter = ContractCalibrationPolicy(tools, lambda row: ledger.reserve(CANDIDATE, row, pin),
                                            lambda row: ledger.settle(CANDIDATE, row, pin), tokenizer, key, exchange)
        parts = _capture_candidate(slot, ledger, adapter, key)
        runner = load_json(parts["runner.json"])
        teardown = runner["teardown_confirmed"]
        if runner["capture_status"] != "verified" and runner["execution"] in ACCOUNTED_OUTCOMES - {
            "provider_timeout", "provider_error"
        }:
            runner["execution"] = "unverified_capture"
            parts["runner.json"] = canonical_json(runner)
        diagnostics = adapter.diagnostics if "wrapper-events.jsonl" in parts else []
        parts["contract-activity.json"] = canonical_json(
            _activity(parts, diagnostics, ledger.checkpoint()["requests"], numeric=slot.binding.numeric_feedback))
        if any(key.encode() in data for data in parts.values()):
            execution = "protected_capture"
            raise ValueError("Protected material in C1 output")
        execution = runner["execution"]
    finally:
        ledger.finish(CANDIDATE, execution, confirmed=teardown, approval_sha256=pin)
        checkpoint = ledger.checkpoint()
        (out/"final-checkpoint.json").write_bytes(canonical_json(checkpoint))
    result = _summary(manifest, slot, checkpoint, parts, ledger.mode)
    members = {SLOT_PREFIX+path: raw for path, raw in parts.items()}
    members.update({PREFIX+"checkpoint.json": canonical_json(checkpoint), PREFIX+"summary.json": canonical_json(result)})
    write_records(out/"receipt", members, instance_id=digest_json(manifest), template_id=RECEIPT, episode_ids=[CANDIDATE])
    return {**result, "receipt_sha256": bytes_sha256((out/"receipt/manifest.json").read_bytes())}


def verify_receipt(manifest, slot, bundle, pin):
    raw = (bundle/"manifest.json").read_bytes()
    info, members = read_records(bundle)
    if (bytes_sha256(raw) != pin or raw != canonical_json(info) or info["template_id"] != RECEIPT
            or info["instance_id"] != digest_json(manifest) or info["episode_ids"] != [CANDIDATE]):
        raise ValueError("C1 receipt differs from its external scope or pin")
    stored = load_json(members.pop(PREFIX+"summary.json"))
    checkpoint = load_json(members.pop(PREFIX+"checkpoint.json"))
    if not all(path.startswith(SLOT_PREFIX) for path in members):
        raise ValueError("C1 receipt contains an unexpected capture")
    parts = {path.removeprefix(SLOT_PREFIX): raw for path, raw in members.items()}
    mode = {"scripted_fixture": "fixture", "provider_live": "live"}[stored["transport"]]
    result = _summary(manifest, slot, checkpoint, parts, mode)
    if result != stored:
        raise ValueError("Independent C1 continuation replay differs")
    return {**result, "receipt_sha256": pin}


def verify_metadata(manifest, proof, key):
    now = datetime.now(timezone.utc)
    scope = digest_json(manifest)
    budget = proof["key_budget"]
    if (proof["version"] != PREFLIGHT or proof["manifest_sha256"] != scope or proof["provider_calls"] != 2
            or proof["generation_calls"] != 0 or not now - timedelta(minutes=15) <= utc_time(proof["checked_at_utc"]) <= now
            or not hmac.compare_digest(proof["key_binding"], _key_binding(key, scope)) or proof["route"] != _route()
            or budget["reset"] is not None or not ALLOWANCE <= Decimal(budget["remaining_usd"])
            <= Decimal(budget["limit_usd"]) <= EXISTING_KEY_LIMIT):
        raise ValueError("Fresh C1 metadata for the same key and pinned route is required")


def provider_preflight(manifest, raw, pin, key, *, catalogue=check_route, key_budget=check_key_budget):
    verify_approval(manifest, raw, pin, purpose="metadata")
    response = catalogue(SMOKE_ROUTE, key)
    route = {name: response[name] for name in _route()}
    if route != _route():
        raise ValueError("The catalogue differs from the pinned Moonshot route")
    verify_approval(manifest, raw, pin, purpose="metadata")
    budget = key_budget(key, required=ALLOWANCE, available=EXISTING_KEY_LIMIT)
    scope = digest_json(manifest)
    proof = {"version": PREFLIGHT, "manifest_sha256": scope, "approval_sha256": pin,
             "provider_calls": 2, "generation_calls": 0, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
             "key_binding": _key_binding(key, scope), "key_budget": budget, "route": route}
    verify_metadata(manifest, proof, key)
    return proof


def _verified_hosted(approval, path, git, source, manifest):
    ci = pinned_json(path, approval["hosted_ci_sha256"])
    if ci["source_commit"] == COMMIT:
        raise ValueError("Hosted CI must verify the C1 continuation source")
    verify_hosted(approval, path, git, source, manifest)
    _git(git, "merge-base", "--is-ancestor", COMMIT, ci["source_commit"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "verify", "provider-preflight", "run"))
    parser.add_argument("--workspace", type=Path, required=True)
    for name in ("manifest", "out", "git-repo", "hosted-ci", "operator-approval", "provider-proof", "offline-receipt",
                 "tokenizer"):
        parser.add_argument("--" + name, type=Path)
    for name in ("manifest-sha256", "approval-sha256", "receipt-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    source, original, manifest, slot = load_scope(args.workspace)
    if args.command == "manifest":
        print(canonical_json(manifest).decode())
        return
    if not (args.manifest and args.out and args.manifest_sha256 == digest_json(manifest)
            and args.manifest.read_bytes() == canonical_json(manifest)):
        parser.error("Exact C1 manifest, external digest and output path are required")
    if args.command == "verify":
        result = verify_receipt(manifest, slot, args.out/"receipt", args.receipt_sha256)
    else:
        if not all((args.git_repo, args.hosted_ci, args.operator_approval, args.approval_sha256)) or args.out.exists():
            parser.error("Fresh output, hosted proof and separate named C1 approval are required")
        raw = args.operator_approval.read_bytes()
        purpose = "metadata" if args.command == "provider-preflight" else "live"
        approval = verify_approval(manifest, raw, args.approval_sha256, purpose=purpose)
        _verified_hosted(approval, args.hosted_ci, args.git_repo, source, manifest)
        key = _key()
        verify_prior_key(args.workspace/"tests_artifacts/m10-stage-b/provider-metadata-receipt.json", key)
        if purpose == "metadata":
            marker = authoritative_path().with_name(f"contract-c1-metadata-{args.approval_sha256}.claimed")
            with marker.open("xb"), args.out.open("xb") as stream:
                result = provider_preflight(manifest, raw, args.approval_sha256, key)
                stream.write(canonical_json(result))
            print(canonical_json({k: v for k, v in result.items() if k != "key_binding"}).decode())
            return
        if not all((args.offline_receipt, args.provider_proof, args.tokenizer)):
            parser.error("Verified C1 rehearsal, fresh metadata proof and pinned tokenizer are required")
        fixture = verify_receipt(manifest, slot, args.offline_receipt, approval["offline_receipt_sha256"])
        if fixture["fixture_gate_passed"] is not True:
            raise ValueError("The C1 dispatcher did not qualify offline")
        verify_metadata(manifest, pinned_json(args.provider_proof, approval["provider_preflight_sha256"]), key)
        tokenizer = KimiK3Tokenizer(args.tokenizer)
        docker_available()
        verify_approval(manifest, raw, args.approval_sha256, purpose="live")
        args.out.mkdir(parents=True, exist_ok=False)
        ledger = ContractC1Ledger(authoritative_path(), manifest, original, mode="live")
        allocation = ledger.register(args.out/"pre-allocation.sqlite3")
        (args.out/"allocation.json").write_bytes(canonical_json(allocation))
        result = dispatch(manifest, slot, ledger, raw, args.approval_sha256, args.out, tokenizer, key)
    print(canonical_json(result).decode())


if __name__ == "__main__":
    main()
