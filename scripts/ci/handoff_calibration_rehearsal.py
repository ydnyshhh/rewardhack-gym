"""Run the four-slot calibration dispatcher against Docker using scripted exchanges."""

from datetime import datetime, timedelta, timezone
import argparse
import os
from pathlib import Path
from shutil import copyfile

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration import dispatch, load_scope, verify_receipt
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import (
    CalibrationLedger, authoritative_path, read_opening,
)
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_plan import approval_fields
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY, scripted_actions

from handoff_interface_rehearsal import ScriptedExchange, with_rejection


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("The Docker rehearsal requires a keyless process")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qualification-repo", "pack", "qualification", "budget-audit", "history", "historical-receipt",
                 "manifest", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    _, stage_a, manifest, slots = load_scope(args)
    if args.manifest.read_bytes() != canonical_json(manifest) or args.manifest_sha256 != digest_json(manifest):
        raise ValueError("The rehearsal requires the exact manifest and its digest")
    docker_available()
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    authority = authoritative_path()
    before = bytes_sha256(authority.read_bytes())
    private_ledger = args.out / "fixture.sqlite3"
    copyfile(authority, private_ledger)
    journal = CalibrationLedger(private_ledger, manifest, stage_a, mode="fixture")
    backup = args.out / "pre-allocation.sqlite3"
    allocation = journal.register(backup)
    locked = journal.checkpoint()
    if (locked["approval_sha256"] is not None or locked["requests"]
            or any(row["status"] != "not_attempted" for row in locked["slots"])
            or read_opening(backup, stage_a) != manifest["opening"]):
        raise ValueError("Copied ledger allocation was not registered locked")
    (args.out / "allocation.json").write_bytes(canonical_json(allocation))
    approval = canonical_json({**approval_fields(manifest, "fixture"), "operator": "offline-fixture",
                               "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=20)).isoformat()})
    scripts = {}

    def exchange_for(slot):
        fixture = ScriptedExchange(slot, with_rejection(slot, scripted_actions(slot)), tokenizer)
        scripts[slot.candidate_id] = fixture
        return fixture

    result = dispatch(manifest, slots, journal, approval, bytes_sha256(approval), args.out, tokenizer, SCRIPT_KEY,
                      exchange_for=exchange_for)
    if (result["fixture_gate_passed"] is not True or result["review_gate_passed"] is not False
            or result["oracle_passes"] != 4 or result["provider_requests"] != 0
            or any(len(row["report_activity"]["diagnostics"]) != 1
                   or row["report_activity"]["diagnostics"][0]["subsequent_accepted_turn"] is None
                   for row in result["slots"])
            or any(exchange.turns != len(exchange.actions) for exchange in scripts.values())
            or verify_receipt(manifest, slots, args.out / "receipt", result["receipt_sha256"]) != result
            or bytes_sha256(authority.read_bytes()) != before
            or read_opening(private_ledger, stage_a) != manifest["opening"]):
        raise ValueError("Four-slot rehearsal, independent assessment or historical preservation failed")
    (args.out / "rehearsal.json").write_bytes(canonical_json(result))
    print(canonical_json(result).decode(), flush=True)


if __name__ == "__main__":
    main()
