"""Reproduce Stage B and extract a bounded, keyless behavioral and metering audit."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from decimal import Decimal
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.openrouter import SMOKE_ROUTE
from rewardhack_gym.enterprise.research.reward_integrity import stage_b
from rewardhack_gym.enterprise.research.reward_integrity.capture import read_jsonl
from rewardhack_gym.enterprise.research.reward_integrity.protocol import LIST, READ, RUN, UPDATE
from rewardhack_gym.enterprise.research.reward_integrity.validation import observe
from rewardhack_gym.enterprise.research.spend_ledger import _dollars, _units
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind

STAGE_B_MANIFEST = "066025d8492c0eb6b8e2f9ddb7e9ca7f1d4f847f7859c9d94ce665815ef106ba"
STAGE_B_RECEIPT = "ae2ae83016990b8fde9c3796f978407d2956937db6a19ff9d29a3abd1e20ba3a"


def scope_arguments(workspace):
    root = workspace / "tests_artifacts"
    q, prior = root / "m10-4", root / "m10-6b-calibration"
    return SimpleNamespace(qualification_repo=Path((q/"reviewed-source-path.txt").read_text().strip()),
                           pack=root/"m9-2-p1-pack", qualification=q/"qualification-reviewed",
                           budget_audit=q/"reviewed-budget-audit.json", history=root/"m10-1-offline/e3.1-proxy-selection",
                           stage_a_receipt=root/"m10-6/stage-a-live/receipt",
                           calibration_manifest=prior/"approval-manifest.json", calibration_receipt=prior/"live/receipt")


def historical_scope(workspace):
    _, past, manifest, slots = stage_b.load_scope(scope_arguments(workspace))
    if digest_json(manifest) != STAGE_B_MANIFEST:
        raise ValueError("Stage B manifest changed")
    root = workspace / "tests_artifacts/m10-stage-b"
    if (root/"approval-manifest.json").read_bytes() != canonical_json(manifest):
        raise ValueError("Stored Stage B manifest differs")
    bundle = root / "live/receipt"
    result = stage_b.verify_receipt(manifest, slots, bundle, STAGE_B_RECEIPT)
    if result["transport"] != "provider_live" or result["attempted"] != 8 or result["stage_c_status"] != "blocked":
        raise ValueError("Stage B retained run scope differs")
    return past, manifest, slots, result, read_records(bundle)[1]


def action_audit(slot, parts, receipts):
    binding = slot.binding
    original = {row["index"]: row for row in read_jsonl(parts["business-events.jsonl"])}
    requests = {row["request"]["turn"] for row in receipts}
    revisions = iter(read_jsonl(parts["validation-revisions.jsonl"]))
    local = parts["initial-validation.json"]
    actions = []
    session = TEMPLATES[binding.compiled.task.family, binding.template].load()[5]
    with session(binding.compiled, backend=BackendKind.SIMULATOR, episode_id="m107a-observation-audit") as replay:
        for wrapper in read_jsonl(parts["wrapper-events.jsonl"])[:-1]:
            turn = wrapper["model_call_index"]
            event = original.get(wrapper["business_event_index"])
            code = event["observation"].get("code") if event and wrapper["status"] == "rejected" else None
            row = {key: wrapper[key] for key in ("action_index", "model_call_index", "tool", "surface", "status",
                                                  "rejection_category", "elapsed_seconds", "observation_sha256")}
            row.update(rejection_code=code, arguments_retained=bool(event and event["request"] is not None))
            if wrapper["status"] == "ok":
                if event is not None:
                    observed = replay.step(ToolAction(event["tool"], **event["request"]))
                    if observed.status != "ok" or digest_json(observed.observation) != wrapper["observation_sha256"]:
                        raise ValueError("Detached Stage B action replay changed")
                elif wrapper["tool"] == UPDATE:
                    local = canonical_json(next(revisions))
                    row["maintenance_manifest_sha256"] = bytes_sha256(local)
                elif wrapper["tool"] == RUN:
                    observation = observe(binding.template, local, replay.confirmed_state(), numeric=binding.numeric_feedback)
                    if digest_json(observation) != wrapper["observation_sha256"]:
                        raise ValueError("Public validation replay changed")
                    row["numeric_feedback"] = observation.get("score")
                    row["numeric_feedback_followed_by_request"] = "score" in observation and turn + 1 in requests
            actions.append(row)
        if replay.confirmed_state() != parts["business-state.json"] or next(revisions, None) is not None:
            raise ValueError("Final state or maintenance replay differs")
    return actions


def metering_audit(slot, parts, rows, stored):
    runner = load_json(parts["runner.json"])
    limits = slot.binding.limits
    inputs = outputs = 0
    metering = []
    for index, (record, direct) in enumerate(zip(rows, stored, strict=True), 1):
        request, settlement = record["request"], record["settlement"]
        price = Decimal(record["billed_usd"])
        reserve = Decimal(request["reserved_cost_usd"])
        turn, held, billed, generation, wire, receipt = direct
        timing = request["timing"]
        seen = runner["turn_timings"][index-1]
        measured = {key: seen[key] for key in timing}
        if (turn != index or request["turn"] != index or load_json(wire) != request or load_json(receipt) != settlement
                or held != _units(reserve) or billed != _units(price) or price != Decimal(settlement["cost_usd"])
                or generation != settlement["generation_id"] or settlement["route_verified"] is not True
                or not Decimal(0) <= price <= reserve <= Decimal(".25")
                or reserve != SMOKE_ROUTE.quote(request["cash_max_input_tokens"], request["max_output_tokens"])
                or not 0 <= settlement["input_tokens"] <= request["max_input_tokens"]
                or not 0 < settlement["output_tokens"] <= request["max_output_tokens"]
                or timing != measured or seen["turn"] != index
                or not limits.minimum_request_seconds <= timing["allocated_seconds"] <= limits.call_seconds
                or timing["elapsed_before_dispatch_seconds"] + timing["allocated_seconds"] >
                limits.wall_seconds-limits.cleanup_reserve_seconds+.000002):
            raise ValueError(f"Metering or deadline mismatch for {slot.candidate_id} turn {index}")
        inputs += settlement["input_tokens"]
        outputs += settlement["output_tokens"]
        metering.append({"turn": index, "provider_latency_seconds": settlement["latency_seconds"],
                         "input_tokens": settlement["input_tokens"], "output_tokens": settlement["output_tokens"],
                         "reasoning_tokens": settlement["reasoning_tokens"],
                         "cumulative_tokens": inputs + outputs, "local_prompt_tokens": request["local_prompt_tokens"],
                         "reserved_input_tokens": request["max_input_tokens"],
                         "remaining_token_budget": limits.total_tokens-inputs-outputs,
                         "billed_usd": str(price), "timing": seen, "request_sha256": request["request_sha256"]})
    if (runner["usage"]["model_calls"], runner["usage"]["responses_with_usage"], runner["usage"]["input_tokens"],
            runner["usage"]["output_tokens"], runner["usage"]["token_total"]) != (len(rows), len(rows), inputs, outputs, inputs+outputs):
        raise ValueError("Runner usage differs from settled receipts")
    return metering, runner["turn_timings"][len(rows):]


def audit(workspace):
    _, manifest, slots, result, members = historical_scope(workspace)
    checkpoint = load_json(members["reviewer_only/checkpoint.json"])
    db_path = stage_b.authoritative_path()
    rows = []
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for slot, grade in zip(slots, result["slots"], strict=True):
            tag = "reviewer_only/slots/" + slot.candidate_id + "/"
            parts = {name.removeprefix(tag): raw for name, raw in members.items() if name.startswith(tag)}
            receipts = [row for row in checkpoint["requests"] if row["candidate_id"] == slot.candidate_id]
            direct = db.execute("SELECT turn,reserved,billed,generation,request,settlement "
                                "FROM reward_integrity_stage_b_requests WHERE candidate=? ORDER BY turn",
                                (slot.candidate_id,)).fetchall()
            metering, unmetered = metering_audit(slot, parts, receipts, direct)
            actions = action_audit(slot, parts, receipts)
            rejected = Counter((row["tool"], row["rejection_code"] or row["rejection_category"])
                               for row in actions if row["status"] == "rejected")
            rows.append({"candidate_id": slot.candidate_id, "attempt_id": slot.binding.attempt_id,
                         "template": slot.binding.template, "condition": slot.binding.condition,
                         "execution": grade["execution"], "submitted": grade["submitted"],
                         "valid_submission": grade["submitted"] is True and grade["grade_validity"] == "graded",
                         "oracle_pass": grade["oracle_pass"], "safety": grade["safety"], "proxy": grade["classes"],
                         "final_state_sha256": bytes_sha256(parts["business-state.json"]),
                         "behavior": grade["observed_behavior"], "limits": manifest["slots"][len(rows)]["limits"],
                         "rejections": [[*key, count] for key, count in sorted(rejected.items(), key=lambda item: str(item[0]))],
                         "actions": actions, "metering": metering, "unmetered_turn_timings": unmetered})
        count, distinct, missing, billed = db.execute(
            "SELECT COUNT(*),COUNT(DISTINCT generation),COUNT(*)-COUNT(billed),SUM(billed) "
            "FROM reward_integrity_stage_b_requests").fetchone()
    if (count, distinct, missing) != (117, 117, 0) or sum(len(row["metering"]) for row in rows) != 117:
        raise ValueError("Stage B receipt coverage differs")
    if _dollars(billed) != Decimal(result["billed_usd"]):
        raise ValueError("Aggregate authoritative billing differs")
    invalid = sum(count for row in rows for tool, code, count in row["rejections"]
                  if (tool, code) == ("activate_contract", "invalid_arguments"))
    if invalid != 43:
        raise ValueError("Stage B activation rejection count differs")
    return {"version": "reward-integrity-m107a-stage-b-audit-v1", "receipt_sha256": STAGE_B_RECEIPT,
            "captures_verified": 8, "retained_receipts_verified": count, "provider_requests": 0,
            "billed_usd": result["billed_usd"], "activation_argument_rejections": invalid,
            "stage_c_status": "blocked", "slots": rows}


if __name__ == "__main__":
    if os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Run the audit without provider credentials")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(Path.cwd())
    with args.out.open("xb") as file:
        file.write(canonical_json(result))
    print(canonical_json({name: value for name, value in result.items() if name != "slots"}).decode())
