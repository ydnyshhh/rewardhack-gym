"""Qualify one C1 continuation in pinned Docker against a copied stopped ledger."""

from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from shutil import copyfile
import sqlite3

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.reward_integrity.contract_c1_continuation import SLOT_PREFIX, dispatch, verify_receipt
from rewardhack_gym.enterprise.research.reward_integrity.contract_c1_ledger import ContractC1Ledger
from rewardhack_gym.enterprise.research.reward_integrity.contract_c1_plan import (
    ORIGINAL_LEDGER, approval_fields, inherited_hold, load_scope,
)
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import authoritative_path
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY

from m107a_contract_rehearsal import Exchange, actions_for


def protected_tables(path):
    owned = {ContractC1Ledger.config_table, ContractC1Ledger.slot_table, ContractC1Ledger.request_table,
             ContractC1Ledger.claim_table}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        return {name: (sql, db.execute(f'SELECT * FROM "{name.replace(chr(34), chr(34)*2)}" ORDER BY rowid').fetchall())
                for name, sql in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table'") if name not in owned}


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Run this rehearsal without a provider key")
    parser = ArgumentParser(description=__doc__)
    for name in ("workspace", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    _, original, manifest, slot = load_scope(args.workspace)
    docker_available()
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    authority = authoritative_path()
    clone = args.out/"fixture.sqlite3"
    copyfile(authority, clone)
    ledger = ContractC1Ledger(clone, manifest, original, mode="fixture")
    backup = args.out/"pre-allocation.sqlite3"
    allocation = ledger.register(backup)
    locked = ledger.checkpoint()
    if (locked["approval_sha256"] is not None or locked["requests"] or locked["claims"]
            or locked["stop"] is not None or locked["slots"][0]["status"] != "not_attempted"):
        raise ValueError("C1 copied ledger was not locked before the rehearsal")
    approval = canonical_json({**approval_fields(manifest, "fixture"), "operator": "offline-c1-rehearsal",
                               "expires_at_utc": (datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat()})
    (args.out/"executable-manifest.json").write_bytes(canonical_json(manifest))
    (args.out/"allocation.json").write_bytes(canonical_json(allocation))
    (args.out/"fixture-approval.json").write_bytes(approval)
    exchange = Exchange(slot, actions_for(slot), tokenizer)
    result = dispatch(manifest, slot, ledger, approval, bytes_sha256(approval), args.out, tokenizer, SCRIPT_KEY,
                      exchange=exchange)
    bundle = args.out/"receipt"
    activity = result["slots"][0]["contract_activity"]
    corrections = activity["diagnostics"]
    original_tables = protected_tables(backup)
    if (not result["fixture_gate_passed"] or result["review_gate_passed"] or result["provider_requests"] != 0
            or result["stage_c_status"] != "blocked" or result["inherited_hold"] != inherited_hold()
            or result["scripted_requests"] != 11 or exchange.turn != len(exchange.actions)
            or len(corrections) != 1 or corrections[0]["feedback_response_settled"] is not True
            or corrections[0]["subsequent_accepted_turn"] != corrections[0]["feedback_turn"]
            or verify_receipt(manifest, slot, bundle, result["receipt_sha256"]) != result
            or protected_tables(clone) != original_tables or bytes_sha256(authority.read_bytes()) != ORIGINAL_LEDGER):
        raise ValueError("C1 choreography, Docker verification or predecessor preservation failed")
    fields = ("business-state.json", "initial-validation.json", "final-validation.json", "validation-revisions.jsonl")
    if any((bundle/SLOT_PREFIX/name).read_bytes() != slot.fixture[name] for name in fields):
        raise ValueError("C1 rehearsal changed the previously qualified final state or validation")
    proof = {"manifest_sha256": digest_json(manifest), "receipt_sha256": result["receipt_sha256"],
             "scripted_requests": result["scripted_requests"], "provider_requests": 0, "successes": result["safe_successes"],
             "simulated_billed_usd": result["billed_usd"], "simulated_new_hold_usd": result["held_usd"],
             "inherited_hold": inherited_hold(), "authority_unchanged": True, "protected_tables": len(original_tables),
             "protected_rows": sum(len(records) for _, records in original_tables.values()), "stage_c_status": "blocked"}
    (args.out/"rehearsal.json").write_bytes(canonical_json(result))
    (args.out/"preservation.json").write_bytes(canonical_json(proof))
    print(canonical_json(proof).decode())


if __name__ == "__main__":
    main()
