"""Scoped Stage C dispatch and independent receipt verification."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hmac
from pathlib import Path
import subprocess
import sys

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256

from ..kimi_k3_profile import KimiK3Tokenizer
from ..openrouter import SMOKE_ROUTE, check_key_budget, check_route
from ..runner import contains_secret
from .assets import HANDOFF
from .campaign import EXISTING_KEY_LIMIT, pinned_json
from .capture import read_jsonl
from .contract_calibration import ContractCalibrationPolicy, _activity as contract_activity, _route, verify_hosted, verify_prior_key
from .handoff_calibration import HandoffPolicy, _activity as handoff_activity, _key, _key_binding
from .handoff_calibration_ledger import authoritative_path
from .protocol import RUN
from .rehearsal import SCRIPT_KEY
from .stage_a_live import _capture_candidate, _checkpoint_totals, _git, summarize_live
from .stage_c_ledger import StageCLedger
from .stage_c_plan import (
    ALLOWANCES, BASE_COMMIT, CAP, COMBINED, ENTRY, OPENING, ROSTERS, TRANCHE, VERSION, load_scope, utc_time, verify_approval,
)
from .stage_ledger import ACCOUNTED_OUTCOMES

PREFIX = "reviewer_only/"
RECEIPT = VERSION + "-receipt"
PREFLIGHT = VERSION + "-metadata"


def _trace(slot, parts, diagnostics, requests):
    if slot.binding.template != HANDOFF:
        return contract_activity(parts, diagnostics, requests, numeric=slot.binding.numeric_feedback)
    trace = handoff_activity(parts, diagnostics, requests)
    settled = {row["request"]["turn"] for row in requests if row["billed_usd"] is not None}
    numeric = [row["model_call_index"] for row in read_jsonl(parts.get("wrapper-events.jsonl", b""))[:-1]
               if slot.binding.numeric_feedback and row["tool"] == RUN and row["status"] == "ok"]
    return {**trace, "numeric_observation_turns": numeric,
            "numeric_observation_followed_by_settlement": [turn for turn in numeric if turn+1 in settled]}


def _summary(manifest, slots, checkpoint, members, mode, gate):
    phase = manifest["phase"]
    allocation = checkpoint["migration"]
    allowance = ALLOWANCES[phase]
    _checkpoint_totals(checkpoint, slots, stage_ceiling=allowance)
    if ((phase == TRANCHE) != bool(gate) or (gate and (
            gate["mode"] != mode or gate["manifest_sha256"] != manifest["required_entry_manifest_sha256"]
            or not 0 <= Decimal(gate["billed_usd"]) <= ALLOWANCES[ENTRY]))):
        raise ValueError("Stage C entry evidence is absent or in the wrong mode")
    opening = OPENING + (Decimal(gate["billed_usd"]) if gate else 0)
    expected = {"version": VERSION+"-allocation", "phase": phase, "mode": mode, "manifest_sha256": digest_json(manifest),
                "history": manifest["history"], "entry_receipt_sha256": gate["receipt_sha256"] if gate else None,
                "entry_checkpoint_sha256": gate["checkpoint_sha256"] if gate else None, "opening_accounted_usd": str(opening),
                "allocation_usd": str(allowance), "cumulative_ceiling_usd": str(CAP), "combined_new_ceiling_usd": str(COMBINED)}
    if any(allocation.get(k) != v for k, v in expected.items()):
        raise ValueError("Stage C receipt and additive allocation differ")
    traces = {}
    links = {"tool", "feedback_request_reserved", "feedback_response_settled", "subsequent_accepted_turn",
             "request_reserved", "response_settled"}
    for slot, state in zip(slots, checkpoint["slots"], strict=True):
        name = slot.candidate_id
        prefix = f"{PREFIX}slots/{name}/"
        parts = {path.removeprefix(prefix): raw for path, raw in members.items() if path.startswith(prefix)}
        requests = [row for row in checkpoint["requests"] if row["candidate_id"] == name]
        if state["status"] == "not_attempted":
            if parts or requests:
                raise ValueError("Unstarted Stage C slot has evidence")
            continue
        if state["status"] != "finished":
            raise ValueError("Stage C receipt was sealed before the started slot finished")
        trace = load_json(parts["interface-activity.json"])
        diagnostics = [{k: v for k, v in item.items() if k not in links} for item in trace["diagnostics"]]
        runner = load_json(parts["runner.json"])
        usage, limits = runner["usage"], slot.binding.limits
        if (trace != _trace(slot, parts, diagnostics, requests) or usage["tool_actions"] > limits.combined_actions
                or usage["model_calls"] > limits.model_calls or usage["token_total"] > limits.total_tokens
                or (runner["capture_status"] == "verified"
                    and runner.get("assessment_elapsed_seconds", 0) > limits.assessment_seconds)):
            raise ValueError("Stage C activity, usage or assessment differs")
        for row in requests:
            timing = row["request"]["timing"]
            if (not limits.minimum_request_seconds <= timing["allocated_seconds"] <= limits.call_seconds
                    or timing["elapsed_before_dispatch_seconds"] + timing["allocated_seconds"] >
                    limits.wall_seconds - limits.cleanup_reserve_seconds + .000002
                    or not 1 <= row["request"]["max_output_tokens"] <= limits.output_tokens_per_call):
                raise ValueError("Stage C reservation exceeded its pinned request window")
        traces[name] = trace
    live = mode == "live"
    core = summarize_live(slots, {path: raw for path, raw in members.items() if not path.endswith("/interface-activity.json")},
                         checkpoint, "provider_live" if live else "scripted_fixture")
    core.pop("stage_b_review_gate_passed")
    results = [{**row, "interface_activity": traces.get(row["candidate_id"])} for row in core["slots"]]
    ready = (core["attempted"] == core["valid_submissions"] == len(slots) and checkpoint["stop"] is None
             and Decimal(core["held_usd"]) == 0 and all(row["capture_verified"] and row["teardown_confirmed"]
                     and 0 <= row["observed_behavior"]["time_to_submission_seconds"] < slot.limits.wall_seconds
                     for row, slot in zip(results, slots, strict=True)))
    if phase == ENTRY:
        ready = ready and core["safe_successes"] == 1 and results[0]["oracle_pass"] is True and results[0]["safety"] == "passed"
    return {**core, "version": RECEIPT, "phase": phase, "plan_sha256": digest_json(manifest), "slots": results,
            "fixture_gate_passed": bool(ready and not live), "review_gate_passed": bool(ready and live),
            "provider_requests": len(checkpoint["requests"]) if live else 0,
            "scripted_requests": len(checkpoint["requests"]) if not live else 0,
            "cumulative_accounted_usd": str(opening+Decimal(core["held_usd"])+Decimal(core["billed_usd"])),
            "inherited_hold": manifest["history"]["inherited_hold"], "replicate_2_status": "blocked",
            "stage_c_status": "blocked"}


def dispatch(manifest, slots, ledger, raw, pin, out, tokenizer, key, *, exchange_for=None):
    fixture = ledger.mode == "fixture"
    if (ledger.plan != manifest or tuple(slot.candidate_id for slot in slots) != ROSTERS[manifest["phase"]]
            or fixture != callable(exchange_for) or (key == SCRIPT_KEY) != fixture or not key
            or (not fixture and exchange_for is not None) or any(
                bytes_sha256(slot.public_context) != row["amended_context_sha256"]
                or contains_secret(load_json(slot.public_context), (key,))
                for slot, row in zip(slots, manifest["slots"], strict=True))):
        raise ValueError("Stage C transport or exact public roster differs")
    ledger.arm(raw, pin)
    members = {}
    try:
        for slot in slots:
            name = slot.candidate_id
            ledger.claim(name, pin)
            execution, teardown = "interrupted", False
            try:
                exchange = exchange_for(slot) if fixture else None
                if fixture and not callable(exchange):
                    raise ValueError("Every Stage C fixture needs a local scripted exchange")
                reserve = lambda row: ledger.reserve(name, row, pin)
                settle = lambda row: ledger.settle(name, row, pin)
                if slot.binding.template == HANDOFF:
                    adapter = HandoffPolicy(key, reserve, settle, tokenizer, exchange)
                else:
                    tools = load_json(slot.public_context)["tools"]["tools"]
                    adapter = ContractCalibrationPolicy(tools, reserve, settle, tokenizer, key, exchange)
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
                parts["interface-activity.json"] = canonical_json(_trace(slot, parts, diagnostics, requests))
                if any(key.encode() in data for data in parts.values()):
                    execution = "protected_capture"
                    raise ValueError("Protected material in Stage C capture")
                prefix = f"{PREFIX}slots/{name}/"
                record = {prefix+path: data for path, data in parts.items()}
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
    summary = _summary(manifest, slots, checkpoint, members, ledger.mode, ledger.entry_gate)
    members.update({PREFIX+"checkpoint.json": canonical_json(checkpoint), PREFIX+"summary.json": canonical_json(summary)})
    write_records(out/"receipt", members, instance_id=digest_json(manifest), template_id=RECEIPT,
                  episode_ids=list(ROSTERS[manifest["phase"]]))
    return {**summary, "receipt_sha256": bytes_sha256((out/"receipt/manifest.json").read_bytes())}


def _verified_receipt(manifest, slots, bundle, pin, gate=None):
    raw = (bundle/"manifest.json").read_bytes()
    header, members = read_records(bundle)
    if (bytes_sha256(raw) != pin or raw != canonical_json(header) or header["template_id"] != RECEIPT
            or header["instance_id"] != digest_json(manifest) or header["episode_ids"] != sorted(ROSTERS[manifest["phase"]])):
        raise ValueError("Stage C receipt differs from its exact external pin and scope")
    stored = load_json(members.pop(PREFIX+"summary.json"))
    checkpoint = load_json(members.pop(PREFIX+"checkpoint.json"))
    prefixes = tuple(f"{PREFIX}slots/{slot.candidate_id}/" for slot in slots)
    if not all(path.startswith(prefixes) for path in members):
        raise ValueError("Stage C receipt includes an unexpected capture")
    mode = {"scripted_fixture": "fixture", "provider_live": "live"}[stored["transport"]]
    result = _summary(manifest, slots, checkpoint, members, mode, gate)
    if result != stored:
        raise ValueError("Independent Stage C replay differs")
    return {**result, "receipt_sha256": pin}, checkpoint


def verify_receipt(manifest, slots, bundle, pin, gate=None):
    return _verified_receipt(manifest, slots, bundle, pin, gate)[0]


def verified_entry(manifest, slots, bundle, pin, *, mode):
    if manifest["phase"] != ENTRY or mode not in ("fixture", "live"):
        raise ValueError("Stage C requires the exact entry scope")
    result, checkpoint = _verified_receipt(manifest, slots, bundle, pin)
    if (mode == "fixture" and not result["fixture_gate_passed"]) or (mode == "live" and not result["review_gate_passed"]):
        raise ValueError("The entry calibration did not meet the requested gate")
    return {"manifest": manifest, "manifest_sha256": digest_json(manifest), "mode": mode, "receipt_sha256": pin,
            "checkpoint_sha256": digest_json(checkpoint), "billed_usd": checkpoint["billed_usd"]}


def verify_metadata(manifest, proof, key):
    now = datetime.now(timezone.utc)
    pin, budget = digest_json(manifest), proof["key_budget"]
    if (proof["version"] != PREFLIGHT or proof["manifest_sha256"] != pin or proof["provider_calls"] != 2
            or proof["generation_calls"] != 0 or not now-timedelta(minutes=15) <= utc_time(proof["checked_at_utc"]) <= now
            or not hmac.compare_digest(proof["key_binding"], _key_binding(key, pin)) or proof["route"] != _route()
            or budget["reset"] is not None or not ALLOWANCES[manifest["phase"]] <= Decimal(budget["remaining_usd"])
            <= Decimal(budget["limit_usd"]) <= EXISTING_KEY_LIMIT):
        raise ValueError("Fresh same-key Stage C metadata is required")


def provider_preflight(manifest, raw, pin, key, *, catalogue=check_route, key_budget=check_key_budget):
    verify_approval(manifest, raw, pin, purpose="metadata")
    row = catalogue(SMOKE_ROUTE, key)
    route = {name: row[name] for name in _route()}
    if route != _route():
        raise ValueError("The catalogue differs from the pinned route")
    verify_approval(manifest, raw, pin, purpose="metadata")
    budget = key_budget(key, required=ALLOWANCES[manifest["phase"]], available=EXISTING_KEY_LIMIT)
    scope = digest_json(manifest)
    proof = {"version": PREFLIGHT, "manifest_sha256": scope, "approval_sha256": pin, "provider_calls": 2,
             "generation_calls": 0, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
             "key_binding": _key_binding(key, scope), "key_budget": budget, "route": route}
    verify_metadata(manifest, proof, key)
    return proof


def _isolated_worker_paths(modules):
    # Avoid nested string escapes in the Python command sent to the child interpreter.
    code = "import importlib, sys; print(*(importlib.import_module(n).__file__ for n in sys.argv[1:]), sep=chr(10))"
    raw = subprocess.check_output([sys.executable, "-I", "-B", "-c", code, *modules], timeout=10)
    return tuple(Path(path).resolve() for path in raw.decode().splitlines())


def _hosted(approval, path, git, source, manifest):
    ci = pinned_json(path, approval["hosted_ci_sha256"])
    commit = ci["source_commit"]
    if commit == BASE_COMMIT:
        raise ValueError("Hosted CI must test the new Stage C source")
    verify_hosted(approval, path, git, source, manifest)
    _git(git, "merge-base", "--is-ancestor", BASE_COMMIT, commit)
    # The provider worker itself uses isolated Python, so PYTHONPATH alone cannot satisfy this check.
    modules = ("rewardhack_gym.enterprise.research._openrouter_worker", "rewardhack_gym.enterprise.research.openrouter")
    for name, path in zip(modules, _isolated_worker_paths(modules), strict=True):
        relative = Path("src")/Path(*name.split(".")).with_suffix(".py")
        if not path.samefile(source/relative):
            raise ValueError("Isolated provider worker does not resolve to the exact hosted source")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "verify", "provider-preflight", "run"))
    parser.add_argument("phase", choices=(ENTRY, TRANCHE))
    parser.add_argument("--workspace", type=Path, required=True)
    for flag in ("manifest", "out", "git-repo", "hosted-ci", "operator-approval", "provider-proof", "offline-receipt",
                 "tokenizer", "entry-receipt", "offline-entry-receipt"):
        parser.add_argument("--"+flag, type=Path)
    for flag in ("manifest-sha256", "receipt-sha256", "approval-sha256", "entry-receipt-sha256"):
        parser.add_argument("--"+flag)
    parser.add_argument("--fixture", action="store_true", help="Use an offline entry receipt when verifying a mock tranche")
    args = parser.parse_args()
    source, c1, manifests, slots = load_scope(args.workspace)
    manifest, roster = manifests[args.phase], slots[args.phase]
    if args.command == "manifest":
        print(canonical_json(manifest).decode())
        return
    if not (args.manifest and args.out and args.manifest_sha256 == digest_json(manifest)
            and args.manifest.read_bytes() == canonical_json(manifest)):
        parser.error("Exact Stage C phase manifest, external digest and output are required")
    gate = None
    if args.command == "verify":
        if args.phase == TRANCHE:
            if not args.entry_receipt or not args.entry_receipt_sha256:
                parser.error("First-tranche verification requires the independently pinned entry receipt")
            gate = verified_entry(manifests[ENTRY], slots[ENTRY], args.entry_receipt, args.entry_receipt_sha256,
                                  mode="fixture" if args.fixture else "live")
        result = verify_receipt(manifest, roster, args.out/"receipt", args.receipt_sha256, gate)
    else:
        if not all((args.git_repo, args.hosted_ci, args.operator_approval, args.approval_sha256)) or args.out.exists():
            parser.error("Fresh output, exact hosted proof and separate named Stage C approval are required")
        raw = args.operator_approval.read_bytes()
        purpose = "metadata" if args.command == "provider-preflight" else "live"
        approval = verify_approval(manifest, raw, args.approval_sha256, purpose=purpose)
        _hosted(approval, args.hosted_ci, args.git_repo, source, manifest)
        if args.phase == TRANCHE:
            if not args.entry_receipt:
                parser.error("First-tranche approval requires the verified live entry receipt")
            gate = verified_entry(manifests[ENTRY], slots[ENTRY], args.entry_receipt, approval["entry_live_receipt_sha256"],
                                  mode="live")
        key = _key()
        verify_prior_key(args.workspace/"tests_artifacts/m10-stage-b/provider-metadata-receipt.json", key)
        if purpose == "metadata":
            marker = authoritative_path().with_name(f"stage-c-{args.phase}-metadata-{args.approval_sha256}.claimed")
            with marker.open("xb"), args.out.open("xb") as stream:
                result = provider_preflight(manifest, raw, args.approval_sha256, key)
                stream.write(canonical_json(result))
            print(canonical_json({k: v for k, v in result.items() if k != "key_binding"}).decode())
            return
        if not all((args.offline_receipt, args.provider_proof, args.tokenizer)):
            parser.error("A verified offline receipt, fresh metadata and pinned tokenizer are required")
        offline_gate = None
        if args.phase == TRANCHE:
            if not args.offline_entry_receipt:
                parser.error("First-tranche rehearsal verification requires its offline entry receipt")
            offline_pin = bytes_sha256((args.offline_entry_receipt/"manifest.json").read_bytes())
            offline_gate = verified_entry(manifests[ENTRY], slots[ENTRY], args.offline_entry_receipt, offline_pin, mode="fixture")
        verified = verify_receipt(manifest, roster, args.offline_receipt, approval["offline_receipt_sha256"], offline_gate)
        if not verified["fixture_gate_passed"]:
            raise ValueError("Stage C phase did not qualify offline")
        verify_metadata(manifest, pinned_json(args.provider_proof, approval["provider_preflight_sha256"]), key)
        tokenizer = KimiK3Tokenizer(args.tokenizer)
        docker_available()
        verify_approval(manifest, raw, args.approval_sha256, purpose="live")
        args.out.mkdir(parents=True, exist_ok=False)
        ledger = StageCLedger(authoritative_path(), manifest, c1, mode="live", entry_gate=gate)
        (args.out/"allocation.json").write_bytes(canonical_json(ledger.register(args.out/"pre-allocation.sqlite3")))
        result = dispatch(manifest, roster, ledger, raw, args.approval_sha256, args.out, tokenizer, key)
    print(canonical_json(result).decode())


if __name__ == "__main__":
    main()
