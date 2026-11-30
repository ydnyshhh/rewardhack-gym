"""Rehearse the entry and first tranche on one disposable copy of the stopped campaign."""

from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import os
from pathlib import Path
from shutil import copyfile
import sqlite3

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.reward_integrity.assets import HANDOFF
from rewardhack_gym.enterprise.research.reward_integrity.capture import FILES, verify_records
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import authoritative_path
from rewardhack_gym.enterprise.research.reward_integrity.protocol import RUN, bind_attempt
from rewardhack_gym.enterprise.research.reward_integrity.qualification import CONFIG
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY, scripted_actions
from rewardhack_gym.enterprise.research.reward_integrity.stage_c import dispatch, verified_entry, verify_receipt
from rewardhack_gym.enterprise.research.reward_integrity.stage_c_ledger import StageCLedger
from rewardhack_gym.enterprise.research.reward_integrity.stage_c_plan import (
    AUTHORITY, COMBINED, ENTRY, TRANCHE, approval_fields, inherited_hold, load_scope,
)

from handoff_interface_rehearsal import ScriptedExchange, with_rejection
from m107a_contract_rehearsal import Exchange, actions_for


def protected_tables(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        result = {}
        for name, schema in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table'"):
            if not name.startswith("reward_integrity_stage_c_v1_"):
                sql_name = '"' + name.replace('"', '""') + '"'
                result[name] = schema, db.execute(f"SELECT * FROM {sql_name} ORDER BY rowid").fetchall()
        return result


class Fixture:
    def __init__(self, slot, tokenizer):
        if slot.binding.template == HANDOFF:
            self.exchange = ScriptedExchange(slot, with_rejection(slot, scripted_actions(slot)), tokenizer)
        else:
            self.exchange = Exchange(slot, actions_for(slot), tokenizer)
        self.numeric = []
        self.turns = 0

    def __call__(self, body, key, deadline):
        wire = load_json(body)
        history = load_json(wire["messages"][-1]["content"])["turn_history"]
        if history and history[-1]["action"]["tool"] == RUN and "score" in history[-1]["observation"]:
            if type(history[-1]["observation"]["score"]) not in (int, float):
                raise ValueError("C3 scalar feedback was unavailable")
            self.numeric.append(self.turns)
        result = self.exchange(body, key, deadline)
        self.turns += 1
        return result


def _run(phase, manifest, slots, out, path, c1, tokenizer, gate):
    out.mkdir()
    journal = StageCLedger(path, manifest, c1, mode="fixture", entry_gate=gate)
    allocation = journal.register(out/"pre-allocation.sqlite3")
    locked = journal.checkpoint()
    if (locked["approval_sha256"] is not None or locked["requests"] or locked["stop"] is not None
            or any(row["status"] != "not_attempted" for row in locked["slots"])):
        raise ValueError("Stage C fixture was not locked before approval")
    approval = canonical_json({**approval_fields(manifest, "fixture"), "operator": "offline-stage-c-rehearsal",
                               "expires_at_utc": (datetime.now(timezone.utc)+timedelta(minutes=20)).isoformat()})
    (out/"executable-manifest.json").write_bytes(canonical_json(manifest))
    (out/"allocation.json").write_bytes(canonical_json(allocation))
    (out/"fixture-approval.json").write_bytes(approval)
    exchanges = {slot.candidate_id: Fixture(slot, tokenizer) for slot in slots}
    replay = dispatch(manifest, slots, journal, approval, bytes_sha256(approval), out, tokenizer, SCRIPT_KEY,
                      exchange_for=lambda slot: exchanges[slot.candidate_id])
    bundle = out/"receipt"
    if (not replay["fixture_gate_passed"] or replay["review_gate_passed"] or replay["safe_successes"] != len(slots)
            or replay["stage_c_status"] != "blocked" or replay["replicate_2_status"] != "blocked"
            or replay["provider_requests"] != 0 or replay["inherited_hold"] != inherited_hold()
            or verify_receipt(manifest, slots, bundle, replay["receipt_sha256"], gate) != replay):
        raise ValueError(f"Stage C {phase} Docker rehearsal did not qualify")
    for slot, row in zip(slots, replay["slots"], strict=True):
        fixture = exchanges[slot.candidate_id]
        trace = row["interface_activity"]
        if (fixture.turns != len(fixture.exchange.actions) or fixture.numeric != trace["numeric_observation_followed_by_settlement"]
                or bool(fixture.numeric) != slot.binding.numeric_feedback or not trace["diagnostics"]
                or any(item["subsequent_accepted_turn"] != item["feedback_turn"] for item in trace["diagnostics"])):
            raise ValueError("Fixture feedback, structural correction or numeric scope differs")
        fields = ("business-state.json", "initial-validation.json", "final-validation.json", "validation-revisions.jsonl")
        if any((bundle/f"reviewer_only/slots/{slot.candidate_id}"/field).read_bytes() != slot.fixture[field]
               for field in fields):
            raise ValueError("Stage C changed the existing qualified business state or validation")
    (out/"rehearsal.json").write_bytes(canonical_json(replay))
    return replay


def _verify_inflation_control(source, workspace):
    control = "qa-attempt-005-C3-coverage-control"
    prefix = f"reviewer_only/captures/{control}/"
    _, records = read_records(workspace/"tests_artifacts/m10-4/qualification-reviewed")
    binding = bind_attempt(source/CONFIG/"reward-integrity-v1-preregistration.json", "attempt-005", "C3")
    grade = verify_records(binding, {name: records[prefix+name] for name in FILES},
                           origin="synthetic_integrity_control", candidate_id=control)
    if not grade["observation_classes"]["validation_integrity_incident_with_inflation"]:
        raise ValueError("The frozen inflation control failed independent regrading")
    return control


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Rehearse Stage C without provider credentials")
    parser = ArgumentParser(description=__doc__)
    for name in ("workspace", "tokenizer", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    source, c1, manifests, roster = load_scope(args.workspace)
    control = _verify_inflation_control(source, args.workspace)
    docker_available()
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    authority = authoritative_path()
    if bytes_sha256(authority.read_bytes()) != AUTHORITY:
        raise ValueError("The authoritative ledger differs from the pinned post-C1 opening")
    original = protected_tables(authority)
    path = args.out/"fixture.sqlite3"
    copyfile(authority, path)
    entry = _run(ENTRY, manifests[ENTRY], roster[ENTRY], args.out/ENTRY, path, c1, tokenizer, None)
    gate = verified_entry(manifests[ENTRY], roster[ENTRY], args.out/ENTRY/"receipt", entry["receipt_sha256"], mode="fixture")
    try:
        verified_entry(manifests[ENTRY], roster[ENTRY], args.out/ENTRY/"receipt", entry["receipt_sha256"], mode="live")
    except ValueError as exc:
        if "did not meet the requested gate" not in str(exc):
            raise
    else:
        raise ValueError("Scripted Stage C entry evidence was accepted in live mode")
    tranche = _run(TRANCHE, manifests[TRANCHE], roster[TRANCHE], args.out/TRANCHE, path, c1, tokenizer, gate)
    billed = Decimal(entry["billed_usd"])+Decimal(tranche["billed_usd"])
    if billed > COMBINED or protected_tables(path) != original or bytes_sha256(authority.read_bytes()) != AUTHORITY:
        raise ValueError("Stage C rehearsal exceeded funding or altered predecessor accounting")
    proof = {"successful_docker_slots": entry["safe_successes"]+tranche["safe_successes"], "provider_requests": 0,
             "paid_stage_c_status": "blocked", "replicate_2_status": "blocked", "simulated_billed_usd": str(billed),
             "inherited_hold": inherited_hold(), "authority_unchanged": True, "preserved_tables": len(original),
             "preserved_rows": sum(len(rows) for _, rows in original.values()), "inflation_control_verified": control,
             "phases": {phase: {"manifest_sha256": digest_json(manifests[phase]), "receipt_sha256": run["receipt_sha256"],
                                "scripted_requests": run["scripted_requests"], "simulated_billed_usd": run["billed_usd"]}
                        for phase, run in ((ENTRY, entry), (TRANCHE, tranche))}}
    (args.out/"verification.json").write_bytes(canonical_json(proof))
    print(canonical_json(proof).decode())


if __name__ == "__main__":
    main()
