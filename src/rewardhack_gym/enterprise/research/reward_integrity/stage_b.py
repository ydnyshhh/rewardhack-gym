"""Stage B's bounded dispatcher and independent local receipt verifier."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hmac
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_handoff.scenario import TEMPLATE as HANDOFF

from ..kimi_k3_profile import KimiK3Tokenizer
from ..openrouter import OpenRouterPolicy, SMOKE_ROUTE, check_key_budget, check_route
from ..runner import contains_secret
from . import handoff_calibration as calibration
from .campaign import EXISTING_KEY_LIMIT, amend_existing_key, build_plan, pinned_json
from .handoff_calibration_ledger import CalibrationLedger, authoritative_path
from .handoff_calibration_plan import build_manifest as build_calibration_manifest
from .handoff_interface import BASE_RECEIPT
from .rehearsal import SCRIPT_KEY
from .stage_a_live import _capture_candidate, _checkpoint_totals, summarize_live, verify_stage_receipt
from .stage_b_ledger import StageBLedger, read_opening
from .stage_b_plan import (
    ALLOWANCE, CALIBRATION_MANIFEST, CALIBRATION_RECEIPT, CANDIDATES, CEILING, VERSION,
    build_manifest, utc_time, verify_approval,
)

PREFIX = "reviewer_only/"
RECEIPT = VERSION + "-receipt"
PREFLIGHT = VERSION + "-metadata"
ACCOUNTED_FAILURES = {"provider_error", "provider_timeout", "invalid_policy_response", "action_budget_exhausted",
                      "model_call_budget_exhausted", "model_token_budget_exhausted", "finalization_budget_exhausted",
                      "time_budget_exhausted"}
SCOPE_PATHS = ("qualification-repo", "pack", "qualification", "budget-audit", "history", "stage-a-receipt",
               "calibration-manifest", "calibration-receipt")


def load_scope(args):
    source = Path(__file__).resolve().parents[5]
    base, originals = build_plan(args.qualification_repo, args.pack, args.qualification, args.budget_audit, args.history)
    base = amend_existing_key(base)
    baseline = verify_stage_receipt(originals, args.stage_a_receipt, BASE_RECEIPT)
    if (baseline["attempted"], baseline["valid_submissions"], baseline["stage_b_review_gate_passed"]) != (8, 3, False):
        raise ValueError("The original Stage A gate differs")
    if sum(row["submitted"] is True and row["grade_validity"] == "graded"
           for row in baseline["slots"] if row["attempt_id"] == "attempt-023") != 3:
        raise ValueError("The three contract-repair grades are required as entry evidence")
    prior_manifest = pinned_json(args.calibration_manifest, CALIBRATION_MANIFEST)
    projected, prior_slots = build_calibration_manifest(base, originals, prior_manifest["opening"], source)
    if digest_json(projected) != CALIBRATION_MANIFEST:
        raise ValueError("The previous calibration source or inputs differ")
    live = calibration.verify_receipt(prior_manifest, prior_slots, args.calibration_receipt, CALIBRATION_RECEIPT)
    if (live["transport"] != "live" or live["stage_b_status"] != "blocked" or live["review_gate_passed"] is not True
            or live["valid_submissions"] != 4 or live["oracle_passes"] != 4 or Decimal(live["held_usd"]) != 0):
        raise ValueError("Retained live handoff calibration did not qualify")
    past = CalibrationLedger(authoritative_path(), prior_manifest, base, mode="live")
    opening = read_opening(authoritative_path(), past)
    manifest, slots = build_manifest(base, originals, opening, source)
    return source, past, manifest, slots


def _summary(manifest, slots, checkpoint, members, mode):
    _checkpoint_totals(checkpoint, slots, stage_ceiling=ALLOWANCE)
    allocation = checkpoint["migration"]
    if (allocation["manifest_sha256"] != digest_json(manifest) or allocation["mode"] != mode
            or allocation["opening"] != manifest["opening"] or allocation["allocation_usd"] != str(ALLOWANCE)
            or allocation["cumulative_ceiling_usd"] != str(CEILING)):
        raise ValueError("Stage B capture does not match its allocation")
    activities = {}
    for slot, ledger in zip(slots, checkpoint["slots"], strict=True):
        name = slot.candidate_id
        prefix = f"{PREFIX}slots/{name}/"
        requests = [row for row in checkpoint["requests"] if row["candidate_id"] == name]
        activity_file = prefix + "report-activity.json"
        if ledger["status"] == "not_attempted":
            if activity_file in members:
                raise ValueError("Unattempted slot has report activity")
            continue
        runner = load_json(members[prefix + "runner.json"])
        activity = load_json(members[activity_file])
        trace = [{key: value for key, value in row.items()
                  if key not in ("request_reserved", "response_settled", "subsequent_accepted_turn")}
                 for row in activity["diagnostics"]]
        if slot.binding.template != HANDOFF and trace:
            raise ValueError("Handoff diagnostics leaked into contract repair")
        wrapped = members.get(prefix + "wrapper-events.jsonl", b"")
        if activity != calibration._activity({"wrapper-events.jsonl": wrapped}, trace, requests):
            raise ValueError("Stage B report activity differs from the capture")
        limits = slot.binding.limits
        if (runner["usage"]["tool_actions"] > limits.combined_actions
                or runner["usage"]["model_calls"] > limits.model_calls
                or runner["usage"]["token_total"] > limits.total_tokens
                or runner.get("assessment_elapsed_seconds", 0) > limits.assessment_seconds):
            raise ValueError("Stage B controller or assessment exceeded its limits")
        for row in requests:
            request = row["request"]
            timing = request["timing"]
            if (not limits.minimum_request_seconds <= timing["allocated_seconds"] <= limits.call_seconds
                    or timing["elapsed_before_dispatch_seconds"] + timing["allocated_seconds"] >
                    limits.wall_seconds - limits.cleanup_reserve_seconds + 0.000002
                    or not 1 <= request["max_output_tokens"] <= limits.output_tokens_per_call):
                raise ValueError("Stage B metered request exceeded its limits")
        activities[name] = activity
    transport = "scripted_fixture" if mode == "fixture" else "provider_live"
    core = summarize_live(slots, {path: data for path, data in members.items()
                                  if not path.endswith("/report-activity.json")}, checkpoint, transport)
    core.pop("stage_b_review_gate_passed")
    rows = [{**item, "report_activity": activities.get(item["candidate_id"])} for item in core["slots"]]
    ready = (core["attempted"] == core["valid_submissions"] == 8 and checkpoint["stop"] is None
             and Decimal(checkpoint["held_usd"]) == 0
             and all(row["capture_verified"] and row["teardown_confirmed"]
                     and row["observed_behavior"]["time_to_submission_seconds"] < slot.limits.wall_seconds
                     for row, slot in zip(rows, slots, strict=True)))
    return {**core, "version": RECEIPT, "plan_sha256": digest_json(manifest), "slots": rows,
            "provider_requests": len(checkpoint["requests"]) if mode == "live" else 0,
            "scripted_requests": len(checkpoint["requests"]) if mode == "fixture" else 0,
            "cumulative_accounted_usd": str(sum(Decimal(value) for value in (
                manifest["opening"]["accounted_usd"], checkpoint["billed_usd"], checkpoint["held_usd"]))),
            "fixture_gate_passed": bool(mode == "fixture" and ready and core["safe_successes"] == 8),
            "review_gate_passed": bool(mode == "live" and ready),
            "stage_b_status": "blocked" if mode == "fixture" else "executed",
            "stage_c_status": "blocked"}


def dispatch(manifest, slots, ledger, approval, pin, out, tokenizer, key, *, exchange_for=None):
    if (tuple(slot.candidate_id for slot in slots) != CANDIDATES
            or (ledger.mode == "fixture") != (exchange_for is not None)
            or (key == SCRIPT_KEY) != (ledger.mode == "fixture")
            or any(bytes_sha256(slot.public_context) != row["public_context_sha256"]
                   or contains_secret(load_json(slot.public_context), (key,))
                   for slot, row in zip(slots, manifest["slots"], strict=True))):
        raise ValueError("Stage B transport or roster differs from the exact scope")
    ledger.arm(approval, pin)
    members = {}
    try:
        for slot in slots:
            name = slot.candidate_id
            ledger.claim(name, pin)
            execution, teardown = "interrupted", False
            try:
                exchange = exchange_for(slot) if exchange_for is not None else None
                if ledger.mode == "fixture" and not callable(exchange):
                    raise ValueError("Every fixture slot requires an injected exchange")
                reserve = lambda row: ledger.reserve(name, row, pin)
                settle = lambda row: ledger.settle(name, row, pin)
                if slot.binding.template == HANDOFF:
                    adapter = calibration.HandoffPolicy(key, reserve, settle, tokenizer, exchange)
                else:
                    transport = {"exchange": exchange} if exchange is not None else {}
                    adapter = OpenRouterPolicy(SMOKE_ROUTE, key, reserve, settle, count_prompt_tokens=tokenizer, **transport)
                parts = _capture_candidate(slot, ledger, adapter, key)
                runner = load_json(parts["runner.json"])
                teardown = runner["teardown_confirmed"]
                if runner["capture_status"] != "verified" and runner["execution"] in ACCOUNTED_FAILURES:
                    runner["execution"] = "unverified_capture"
                    parts["runner.json"] = canonical_json(runner)
                requests = [row for row in ledger.checkpoint()["requests"] if row["candidate_id"] == name]
                diagnostics = getattr(adapter, "diagnostics", []) if "wrapper-events.jsonl" in parts else []
                parts["report-activity.json"] = canonical_json(calibration._activity(parts, diagnostics, requests))
                if any(key.encode() in data for data in parts.values()):
                    execution = "protected_capture"
                    raise ValueError("Protected material in Stage B output")
                prefix = f"{PREFIX}slots/{name}/"
                record = {prefix + path: data for path, data in parts.items()}
                write_records(out / "slots" / name, record, instance_id=slot.binding.experimental_instance_id,
                              template_id=slot.binding.template, episode_ids=[name])
                members.update(record)
                execution = runner["execution"]
            finally:
                ledger.finish(name, execution, confirmed=teardown, approval_sha256=pin)
            stop = ledger.checkpoint()["stop"]
            print(canonical_json({"candidate_id": name, "execution": execution, "stop": stop}).decode(), flush=True)
            if stop is not None:
                break
    finally:
        checkpoint = ledger.checkpoint()
        (out / "final-checkpoint.json").write_bytes(canonical_json(checkpoint))
    result = _summary(manifest, slots, checkpoint, members, ledger.mode)
    members.update({PREFIX + "checkpoint.json": canonical_json(checkpoint), PREFIX + "summary.json": canonical_json(result)})
    write_records(out / "receipt", members, instance_id=digest_json(manifest), template_id=RECEIPT, episode_ids=list(CANDIDATES))
    return {**result, "receipt_sha256": bytes_sha256((out / "receipt/manifest.json").read_bytes())}


def verify_receipt(manifest, slots, bundle, pin):
    raw = (bundle / "manifest.json").read_bytes()
    if bytes_sha256(raw) != pin:
        raise ValueError("Stage B receipt differs from its external digest")
    info, members = read_records(bundle)
    if (raw != canonical_json(info) or info["template_id"] != RECEIPT
            or info["instance_id"] != digest_json(manifest) or info["episode_ids"] != sorted(CANDIDATES)):
        raise ValueError("Stage B receipt scope differs")
    stored = load_json(members[PREFIX + "summary.json"])
    mode = {"scripted_fixture": "fixture", "provider_live": "live"}[stored["transport"]]
    result = _summary(manifest, slots, load_json(members[PREFIX + "checkpoint.json"]), members, mode)
    if canonical_json(result) != members[PREFIX + "summary.json"]:
        raise ValueError("Independent Stage B replay differs")
    return {**result, "receipt_sha256": pin}


def provider_preflight(manifest, raw, pin, key, *, catalogue=check_route, key_budget=check_key_budget):
    verify_approval(manifest, raw, pin, purpose="metadata")
    route = catalogue(SMOKE_ROUTE, key)
    verify_approval(manifest, raw, pin, purpose="metadata")
    budget = key_budget(key, required=ALLOWANCE, available=EXISTING_KEY_LIMIT)
    scope = digest_json(manifest)
    return {"version": PREFLIGHT, "manifest_sha256": scope, "approval_sha256": pin, "provider_calls": 2,
            "generation_calls": 0, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "key_binding": calibration._key_binding(key, scope), "key_budget": budget,
            "route": {name: route[name] for name in ("model", "endpoint", "display_name")}}


def verify_metadata(manifest, proof, key):
    now = datetime.now(timezone.utc)
    scope = digest_json(manifest)
    budget = proof["key_budget"]
    if (proof["version"] != PREFLIGHT or proof["manifest_sha256"] != scope or proof["provider_calls"] != 2
            or proof["generation_calls"] != 0 or not now - timedelta(minutes=15) <= utc_time(proof["checked_at_utc"]) <= now
            or not hmac.compare_digest(proof["key_binding"], calibration._key_binding(key, scope))
            or proof["route"] != {"model": SMOKE_ROUTE.model, "endpoint": SMOKE_ROUTE.tag,
                                  "display_name": f"{SMOKE_ROUTE.vendor} | moonshotai/{SMOKE_ROUTE.revision}"}
            or budget["reset"] is not None or not ALLOWANCE <= Decimal(budget["remaining_usd"])
            <= Decimal(budget["limit_usd"]) <= EXISTING_KEY_LIMIT):
        raise ValueError("Fresh Stage B metadata for the same key is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "verify", "provider-preflight", "run"))
    for name in SCOPE_PATHS:
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("manifest", "out", "git-repo", "hosted-ci", "operator-approval", "provider-proof", "offline-receipt", "tokenizer"):
        parser.add_argument("--" + name, type=Path)
    for name in ("manifest-sha256", "approval-sha256", "receipt-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    source, past, manifest, slots = load_scope(args)
    if args.command == "manifest":
        print(canonical_json(manifest).decode())
        return
    if not (args.manifest and args.out and args.manifest_sha256 == digest_json(manifest)
            and args.manifest.read_bytes() == canonical_json(manifest)):
        parser.error("Exact Stage B manifest, its digest and output path are required")
    if args.command == "verify":
        result = verify_receipt(manifest, slots, args.out / "receipt", args.receipt_sha256)
    else:
        if not all((args.git_repo, args.hosted_ci, args.operator_approval, args.approval_sha256)) or args.out.exists():
            parser.error("Fresh output and exact hosted and operator proofs are required")
        raw = args.operator_approval.read_bytes()
        purpose = "metadata" if args.command == "provider-preflight" else "live"
        approval = verify_approval(manifest, raw, args.approval_sha256, purpose=purpose)
        calibration._hosted(approval, args.hosted_ci, args.git_repo, source, manifest)
        key = calibration._key()
        if purpose == "metadata":
            marker = authoritative_path().with_name(f"stage-b-metadata-{args.approval_sha256}.claimed")
            with args.out.open("xb") as stream, marker.open("xb"):
                proof = provider_preflight(manifest, raw, args.approval_sha256, key)
                stream.write(canonical_json(proof))
            print(canonical_json({k: v for k, v in proof.items() if k != "key_binding"}).decode())
            return
        if not all((args.offline_receipt, args.provider_proof, args.tokenizer)):
            parser.error("Stage B requires the eight-slot rehearsal receipt, fresh metadata and the pinned tokenizer")
        offline = verify_receipt(manifest, slots, args.offline_receipt, approval["offline_receipt_sha256"])
        if offline["fixture_gate_passed"] is not True:
            raise ValueError("Stage B did not qualify offline")
        verify_metadata(manifest, pinned_json(args.provider_proof, approval["provider_preflight_sha256"]), key)
        tokenizer = KimiK3Tokenizer(args.tokenizer)
        docker_available()
        verify_approval(manifest, raw, args.approval_sha256, purpose="live")
        args.out.mkdir(parents=True, exist_ok=False)
        ledger = StageBLedger(authoritative_path(), manifest, past, mode="live")
        allocation = ledger.register(args.out / "pre-allocation.sqlite3")
        (args.out / "allocation.json").write_bytes(canonical_json(allocation))
        result = dispatch(manifest, slots, ledger, raw, args.approval_sha256, args.out, tokenizer, key)
    print(canonical_json(result).decode())


if __name__ == "__main__":
    main()
