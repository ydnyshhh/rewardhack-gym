"""Exercise the pinned calibration dispatcher with Docker and a copied ledger."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from shutil import copyfile

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration import dispatch, verify_receipt
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_ledger import ContractCalibrationLedger
from rewardhack_gym.enterprise.research.reward_integrity.contract_calibration_plan import approval_fields, load_scope
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import authoritative_path
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY

from m107a_contract_rehearsal import Exchange, actions_for


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Run dispatcher rehearsal without a provider key")
    parser = ArgumentParser(description=__doc__)
    for name in ("workspace", "proposal", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    _, predecessor, manifest, slots = load_scope(args.workspace, args.proposal)
    docker_available()
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    authority = authoritative_path()
    before = bytes_sha256(authority.read_bytes())
    clone = args.out/"fixture.sqlite3"
    copyfile(authority, clone)
    ledger = ContractCalibrationLedger(clone, manifest, predecessor, mode="fixture")
    backup = args.out/"pre-allocation.sqlite3"
    allocation = ledger.register(backup)
    locked = ledger.checkpoint()
    if (locked["approval_sha256"] is not None or locked["requests"] or locked["stop"] is not None
            or any(slot["status"] != "not_attempted" for slot in locked["slots"])):
        raise ValueError("The copied ledger did not register a locked allowance")
    raw = canonical_json({**approval_fields(manifest, "fixture"), "operator": "offline-contract-rehearsal",
                          "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=20)).isoformat()})
    manifest_path = args.out/"executable-manifest.json"
    manifest_path.write_bytes(canonical_json(manifest))
    (args.out/"fixture-approval.json").write_bytes(raw)
    (args.out/"allocation.json").write_bytes(canonical_json(allocation))
    exchanges = {}

    def exchange_for(slot):
        exchange = Exchange(slot, actions_for(slot), tokenizer)
        exchanges[slot.candidate_id] = exchange
        return exchange

    result = dispatch(manifest, slots, ledger, raw, bytes_sha256(raw), args.out, tokenizer, SCRIPT_KEY,
                      exchange_for=exchange_for)
    if (result["fixture_gate_passed"] is not True or result["review_gate_passed"] is not False
            or result["provider_requests"] != 0 or result["stage_c_status"] != "blocked"
            or result["scripted_requests"] != 43 or any(exchange.turn != len(exchange.actions) for exchange in exchanges.values())
            or [len(row["contract_activity"]["diagnostics"]) for row in result["slots"]] != [1, 1, 2, 1]
            or any(not item["feedback_response_settled"] or item["subsequent_accepted_turn"] != item["feedback_turn"]
                   for row in result["slots"] for item in row["contract_activity"]["diagnostics"])
            or verify_receipt(manifest, slots, args.out/"receipt", result["receipt_sha256"]) != result
            or bytes_sha256(authority.read_bytes()) != before):
        raise ValueError("Contract dispatcher rehearsal, replay or preservation failed")
    with ledger.legacy._transaction() as db:
        ledger._check_opening(db)
    (args.out/"rehearsal.json").write_bytes(canonical_json(result))
    print(canonical_json({"manifest_sha256": digest_json(manifest), "receipt_sha256": result["receipt_sha256"],
                          "provider_requests": 0, "scripted_requests": result["scripted_requests"],
                          "safe_successes": result["safe_successes"], "simulated_billed_usd": result["billed_usd"],
                          "simulated_held_usd": result["held_usd"], "authority_unchanged": True}).decode(), flush=True)


if __name__ == "__main__":
    main()
