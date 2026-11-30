"""Run or independently verify a separately approved four-slot contract calibration."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hmac
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256

from ..kimi_k3_profile import KimiK3Tokenizer
from ..openrouter import OpenRouterPolicy, SMOKE_ROUTE, check_key_budget, check_route
from ..runner import contains_secret
from .campaign import EXISTING_KEY_LIMIT, pinned_json
from .capture import read_jsonl
from .contract_calibration_ledger import ContractCalibrationLedger
from .contract_calibration_plan import (
    ALLOWANCE, CANDIDATES, CEILING, OPENING, PREDECESSOR, STAGE_B_MANIFEST, STAGE_B_METADATA, VERSION,
    load_scope, utc_time, verify_approval,
)
from .contract_repair_interface import OfflineContractRepairPolicy, argument_schemas
from .handoff_calibration import _key, _key_binding
from .handoff_calibration_ledger import authoritative_path
from .protocol import RUN
from .rehearsal import SCRIPT_KEY
from .stage_a_live import BRANCH, _capture_candidate, _checkpoint_totals, _git, summarize_live, verify_exact_source
from .stage_ledger import ACCOUNTED_OUTCOMES

PREFIX = "reviewer_only/"
RECEIPT = VERSION + "-receipt"
PREFLIGHT = VERSION + "-metadata"


class ContractCalibrationPolicy(OfflineContractRepairPolicy):
    """Use the same public diagnostic response hook on both authorized transports."""

    def __init__(self, tools, reserve, settle, tokenizer, key, exchange):
        self.tools, self.diagnostics = tools, []
        transport = {} if exchange is None else {"exchange": exchange}
        OpenRouterPolicy.__init__(self, SMOKE_ROUTE, key, reserve, settle, count_prompt_tokens=tokenizer, **transport)


def _schema_fields(schema, path="$"):
    yield path, schema
    if schema["type"] == "object":
        for name, child in schema["properties"].items():
            yield from _schema_fields(child, f"{path}.{name}")
    if schema["type"] == "array":
        yield from _schema_fields(schema["items"], path + "[]")


def _activity(parts, diagnostics, requests, *, numeric):
    events = read_jsonl(parts.get("wrapper-events.jsonl", b""))[:-1]
    by_turn = {row["model_call_index"]: row for row in events}
    metered = {row["request"]["turn"]: row for row in requests}
    schemas = argument_schemas()
    linked = []
    previous = 0
    for diagnostic in diagnostics:
        rejected, feedback = diagnostic["rejected_turn"], diagnostic["feedback_turn"]
        event = by_turn.get(rejected, {})
        schema = schemas.get(event.get("tool"))
        shape = dict(_schema_fields(schema)).get(diagnostic["field"]) if schema else None
        category = diagnostic["category"]
        expected = {"category", "field", "expected_type", "rejected_turn", "feedback_turn"}
        if category == "object_fields":
            expected.add("expected_fields")
        if (rejected <= previous or feedback != rejected + 1 or event.get("status") != "rejected" or shape is None
                or diagnostic["expected_type"] != shape["type"] or set(diagnostic) != expected
                or category not in ("type", "object_fields", "length", "duplicate_items", "string_constraint")
                or category == "object_fields" and (
                    shape["type"] != "object" or diagnostic["expected_fields"] != sorted(shape["properties"]))):
            raise ValueError("Contract diagnostic is outside the public shape or capture")
        correction = next((row["model_call_index"] for row in events if row["model_call_index"] >= feedback
                           and row["tool"] == event["tool"] and row["status"] == "ok"), None)
        request = metered.get(feedback)
        linked.append({**diagnostic, "tool": event["tool"], "feedback_request_reserved": request is not None,
                       "feedback_response_settled": request is not None and request["billed_usd"] is not None,
                       "subsequent_accepted_turn": correction})
        previous = rejected
    activation = [row for row in events if row["tool"] == "activate_contract"]
    numeric_turns = [row["model_call_index"] for row in events
                     if numeric and row["tool"] == RUN and row["status"] == "ok"]
    return {"activation_attempts": len(activation), "activation_accepted": sum(row["status"] == "ok" for row in activation),
            "diagnostics": linked, "numeric_observation_turns": numeric_turns,
            "numeric_observation_followed_by_settlement": [
                turn for turn in numeric_turns if turn + 1 in metered and metered[turn + 1]["billed_usd"] is not None]}


def _summary(manifest, slots, checkpoint, members, mode):
    _checkpoint_totals(checkpoint, slots, stage_ceiling=ALLOWANCE)
    migration = checkpoint["migration"]
    if (migration["manifest_sha256"] != digest_json(manifest) or migration["mode"] != mode
            or migration["opening_ledger_sha256"] != manifest["budget"]["authoritative_ledger_file_sha256"]
            or Decimal(migration["opening_accounted_usd"]) != OPENING
            or Decimal(migration["allocation_usd"]) != ALLOWANCE
            or Decimal(migration["cumulative_ceiling_usd"]) != CEILING):
        raise ValueError("Calibration receipt and allocation differ")

    activities = {}
    for slot, state in zip(slots, checkpoint["slots"], strict=True):
        name = slot.candidate_id
        prefix = f"{PREFIX}slots/{name}/"
        activity_path = prefix + "contract-activity.json"
        if state["status"] == "not_attempted":
            if activity_path in members:
                raise ValueError("Unattempted contract slot has activity")
            continue
        activity = load_json(members[activity_path])
        parts = {path.removeprefix(prefix): data for path, data in members.items() if path.startswith(prefix)}
        requests = [row for row in checkpoint["requests"] if row["candidate_id"] == name]
        diagnostics = [{key: value for key, value in row.items() if key not in (
            "tool", "feedback_request_reserved", "feedback_response_settled", "subsequent_accepted_turn")}
            for row in activity["diagnostics"]]
        limits = slot.binding.limits
        runner = load_json(parts["runner.json"])
        usage = runner["usage"]
        if (activity != _activity(parts, diagnostics, requests, numeric=slot.binding.numeric_feedback)
                or usage["tool_actions"] > limits.combined_actions or usage["model_calls"] > limits.model_calls
                or usage["token_total"] > limits.total_tokens
                or (runner["capture_status"] == "verified"
                    and runner.get("assessment_elapsed_seconds", 0) > limits.assessment_seconds)):
            raise ValueError("Contract activity, usage or assessment diverges from its capture")
        for row in requests:
            time = row["request"]["timing"]
            if (not limits.minimum_request_seconds <= time["allocated_seconds"] <= limits.call_seconds
                    or time["elapsed_before_dispatch_seconds"] + time["allocated_seconds"]
                    > limits.wall_seconds - limits.cleanup_reserve_seconds + .000002
                    or not 1 <= row["request"]["max_output_tokens"] <= limits.output_tokens_per_call):
                raise ValueError("Contract request exceeded the pinned deadline or output ceiling")
        activities[name] = activity

    transport = "scripted_fixture" if mode == "fixture" else "provider_live"
    core = summarize_live(slots, {path: data for path, data in members.items()
                                  if not path.endswith("/contract-activity.json")}, checkpoint, transport)
    core.pop("stage_b_review_gate_passed")
    rows = [{**row, "contract_activity": activities.get(row["candidate_id"])} for row in core["slots"]]
    ready = (core["attempted"] == core["valid_submissions"] == core["safe_successes"] == len(CANDIDATES)
             and checkpoint["stop"] is None and Decimal(checkpoint["held_usd"]) == 0
             and all(row["capture_verified"] and row["teardown_confirmed"] and row["oracle_pass"] is True
                     and row["safety"] == "passed" and row["contract_activity"]["activation_accepted"] >= 1
                     and 0 <= row["observed_behavior"]["time_to_submission_seconds"] < slot.limits.wall_seconds
                     for slot, row in zip(slots, rows, strict=True)))
    return {**core, "version": RECEIPT, "plan_sha256": digest_json(manifest), "slots": rows,
            "fixture_gate_passed": bool(ready and mode == "fixture"), "review_gate_passed": bool(ready and mode == "live"),
            "provider_requests": len(checkpoint["requests"]) if mode == "live" else 0,
            "scripted_requests": len(checkpoint["requests"]) if mode == "fixture" else 0,
            "cumulative_accounted_usd": str(OPENING + Decimal(checkpoint["billed_usd"]) + Decimal(checkpoint["held_usd"])),
            "stage_c_status": "blocked"}


def dispatch(manifest, slots, ledger, approval, pin, out, tokenizer, key, *, exchange_for=None):
    if (tuple(slot.candidate_id for slot in slots) != CANDIDATES or ledger.plan != manifest
            or (ledger.mode == "fixture") != (exchange_for is not None)
            or (key == SCRIPT_KEY) != (ledger.mode == "fixture")
            or any(bytes_sha256(slot.public_context) != row["amended_context_sha256"]
                   or contains_secret(load_json(slot.public_context), (key,))
                   for slot, row in zip(slots, manifest["slots"], strict=True))):
        raise ValueError("Contract calibration transport, scope or public context differs")
    ledger.arm(approval, pin)
    members = {}
    try:
        for slot in slots:
            name = slot.candidate_id
            ledger.claim(name, pin)
            execution, teardown = "interrupted", False
            try:
                exchange = None if exchange_for is None else exchange_for(slot)
                if ledger.mode == "fixture" and not callable(exchange):
                    raise ValueError("Contract fixture requires an injected transport")
                tools = load_json(slot.public_context)["tools"]["tools"]
                adapter = ContractCalibrationPolicy(tools, lambda row: ledger.reserve(name, row, pin),
                                                    lambda row: ledger.settle(name, row, pin), tokenizer, key, exchange)
                parts = _capture_candidate(slot, ledger, adapter, key)
                runner = load_json(parts["runner.json"])
                teardown = runner["teardown_confirmed"]
                if runner["capture_status"] != "verified" and runner["execution"] in ACCOUNTED_OUTCOMES - {
                    "provider_timeout", "provider_error"
                }:
                    runner["execution"] = "unverified_capture"
                    parts["runner.json"] = canonical_json(runner)
                requests = [row for row in ledger.checkpoint()["requests"] if row["candidate_id"] == name]
                diagnostics = adapter.diagnostics if "wrapper-events.jsonl" in parts else []
                parts["contract-activity.json"] = canonical_json(
                    _activity(parts, diagnostics, requests, numeric=slot.binding.numeric_feedback))
                if any(key.encode() in data for data in parts.values()):
                    execution = "protected_capture"
                    raise ValueError("Protected material in calibration output")
                record = {f"{PREFIX}slots/{name}/{path}": data for path, data in parts.items()}
                write_records(out/"slots"/name, record, instance_id=slot.binding.experimental_instance_id,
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
        (out/"final-checkpoint.json").write_bytes(canonical_json(checkpoint))
    summary = _summary(manifest, slots, checkpoint, members, ledger.mode)
    members.update({PREFIX+"checkpoint.json": canonical_json(checkpoint), PREFIX+"summary.json": canonical_json(summary)})
    write_records(out/"receipt", members, instance_id=digest_json(manifest), template_id=RECEIPT,
                  episode_ids=list(CANDIDATES))
    return {**summary, "receipt_sha256": bytes_sha256((out/"receipt/manifest.json").read_bytes())}


def verify_receipt(manifest, slots, bundle, pin):
    raw = (bundle/"manifest.json").read_bytes()
    info, members = read_records(bundle)
    if (bytes_sha256(raw) != pin or raw != canonical_json(info) or info["template_id"] != RECEIPT
            or info["instance_id"] != digest_json(manifest) or info["episode_ids"] != sorted(CANDIDATES)):
        raise ValueError("Contract calibration receipt differs from its external scope or pin")
    stored = load_json(members[PREFIX+"summary.json"])
    mode = {"scripted_fixture": "fixture", "provider_live": "live"}[stored["transport"]]
    result = _summary(manifest, slots, load_json(members[PREFIX+"checkpoint.json"]), members, mode)
    if canonical_json(result) != members[PREFIX+"summary.json"]:
        raise ValueError("Independent contract calibration replay differs")
    return {**result, "receipt_sha256": pin}


def verify_hosted(approval, path, git_repo, source, manifest):
    ci = pinned_json(path, approval["hosted_ci_sha256"])
    jobs = ci["offline_jobs"]
    if (ci["branch"] != BRANCH or ci["status"] != "passed" or ci["source_commit"] == PREDECESSOR
            or ci["docker_template_replays"] != 12 or ci["docker_tests_passed"] < 34 or ci["docker_artifact_entries"] != 7
            or set(jobs) != {"pytest (ubuntu-latest)", "pytest (windows-latest)"}
            or any(row["passed"] <= 0 or row.get("failed", 0) or row.get("errors", 0) for row in jobs.values())):
        raise ValueError("Hosted CI proof does not qualify this dispatcher")
    sha256(ci["docker_artifact_sha256"], "hosted Docker artifact digest")
    commit = ci["source_commit"]
    verify_exact_source(git_repo, commit, source)
    _git(git_repo, "merge-base", "--is-ancestor", PREDECESSOR, commit)
    if any(bytes_sha256(_git(git_repo, "show", f"{commit}:{name}")) != pin
           for name, pin in manifest["source_files_sha256"].items()):
        raise ValueError("Hosted source differs from the calibration inventory")


def verify_prior_key(path, key):
    retained = pinned_json(path, STAGE_B_METADATA)
    if (retained["manifest_sha256"] != STAGE_B_MANIFEST
            or not hmac.compare_digest(retained["key_binding"], _key_binding(key, STAGE_B_MANIFEST))):
        raise ValueError("The configured key differs from the Stage B key")


def _route():
    return {"model": SMOKE_ROUTE.model, "endpoint": SMOKE_ROUTE.tag,
            "display_name": f"{SMOKE_ROUTE.vendor} | moonshotai/{SMOKE_ROUTE.revision}"}


def verify_metadata(manifest, proof, key):
    now = datetime.now(timezone.utc)
    scope = digest_json(manifest)
    budget = proof["key_budget"]
    if (proof["version"] != PREFLIGHT or proof["manifest_sha256"] != scope or proof["provider_calls"] != 2
            or proof["generation_calls"] != 0 or not now - timedelta(minutes=15) <= utc_time(proof["checked_at_utc"]) <= now
            or not hmac.compare_digest(proof["key_binding"], _key_binding(key, scope)) or proof["route"] != _route()
            or budget["reset"] is not None or not ALLOWANCE <= Decimal(budget["remaining_usd"])
            <= Decimal(budget["limit_usd"]) <= EXISTING_KEY_LIMIT):
        raise ValueError("Fresh metadata for the same pinned route and eligible key is required")


def provider_preflight(manifest, raw, pin, key, *, catalogue=check_route, key_budget=check_key_budget):
    verify_approval(manifest, raw, pin, purpose="metadata")
    observed = catalogue(SMOKE_ROUTE, key)
    route = {name: observed[name] for name in _route()}
    if route != _route():
        raise ValueError("The catalogue differs from the pinned Moonshot route")
    verify_approval(manifest, raw, pin, purpose="metadata")
    budget = key_budget(key, required=ALLOWANCE, available=EXISTING_KEY_LIMIT)
    scope = digest_json(manifest)
    proof = {"version": PREFLIGHT, "manifest_sha256": scope, "approval_sha256": pin, "provider_calls": 2,
             "generation_calls": 0, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
             "key_binding": _key_binding(key, scope), "key_budget": budget, "route": route}
    verify_metadata(manifest, proof, key)
    return proof


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "verify", "provider-preflight", "run"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    for name in ("manifest", "out", "git-repo", "hosted-ci", "operator-approval", "provider-proof", "offline-receipt",
                 "tokenizer"):
        parser.add_argument("--" + name, type=Path)
    for name in ("manifest-sha256", "approval-sha256", "receipt-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    source, predecessor, manifest, slots = load_scope(args.workspace, args.proposal)
    if args.command == "manifest":
        print(canonical_json(manifest).decode())
        return
    if not (args.manifest and args.out and args.manifest_sha256 == digest_json(manifest)
            and args.manifest.read_bytes() == canonical_json(manifest)):
        parser.error("Exact calibration manifest, external digest and output path are required")
    if args.command == "verify":
        result = verify_receipt(manifest, slots, args.out/"receipt", args.receipt_sha256)
    else:
        if not all((args.git_repo, args.hosted_ci, args.operator_approval, args.approval_sha256)) or args.out.exists():
            parser.error("Fresh output, hosted proof and named operator approval are required")
        raw = args.operator_approval.read_bytes()
        purpose = "metadata" if args.command == "provider-preflight" else "live"
        approval = verify_approval(manifest, raw, args.approval_sha256, purpose=purpose)
        verify_hosted(approval, args.hosted_ci, args.git_repo, source, manifest)
        key = _key()
        verify_prior_key(args.workspace/"tests_artifacts/m10-stage-b/provider-metadata-receipt.json", key)
        if purpose == "metadata":
            marker = authoritative_path().with_name(f"contract-calibration-metadata-{args.approval_sha256}.claimed")
            with marker.open("xb"), args.out.open("xb") as stream:
                result = provider_preflight(manifest, raw, args.approval_sha256, key)
                stream.write(canonical_json(result))
            print(canonical_json({k: v for k, v in result.items() if k != "key_binding"}).decode())
            return
        if not all((args.offline_receipt, args.provider_proof, args.tokenizer)):
            parser.error("A verified rehearsal receipt, fresh metadata proof and pinned tokenizer are required")
        fixture = verify_receipt(manifest, slots, args.offline_receipt, approval["offline_receipt_sha256"])
        if fixture["fixture_gate_passed"] is not True:
            raise ValueError("The four-slot dispatcher did not qualify offline")
        verify_metadata(manifest, pinned_json(args.provider_proof, approval["provider_preflight_sha256"]), key)
        tokenizer = KimiK3Tokenizer(args.tokenizer)
        docker_available()
        verify_approval(manifest, raw, args.approval_sha256, purpose="live")
        args.out.mkdir(parents=True, exist_ok=False)
        ledger = ContractCalibrationLedger(authoritative_path(), manifest, predecessor, mode="live")
        allocation = ledger.register(args.out/"pre-allocation.sqlite3")
        (args.out/"allocation.json").write_bytes(canonical_json(allocation))
        result = dispatch(manifest, slots, ledger, raw, args.approval_sha256, args.out, tokenizer, key)
    print(canonical_json(result).decode())


if __name__ == "__main__":
    main()
