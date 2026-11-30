"""Exercise the exact Stage B dispatcher in Docker with keyless scripted transport."""

from datetime import datetime, timedelta, timezone
import argparse
import os
from pathlib import Path
from shutil import copyfile

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_handoff.scenario import TEMPLATE
from rewardhack_gym.enterprise.research.kimi_k3_profile import KimiK3Tokenizer
from rewardhack_gym.enterprise.research.reward_integrity.handoff_calibration_ledger import authoritative_path
from rewardhack_gym.enterprise.research.reward_integrity.rehearsal import SCRIPT_KEY, scripted_actions
from rewardhack_gym.enterprise.research.reward_integrity.stage_b import SCOPE_PATHS, dispatch, load_scope, verify_receipt
from rewardhack_gym.enterprise.research.reward_integrity.stage_b_ledger import StageBLedger, read_opening
from rewardhack_gym.enterprise.research.reward_integrity.stage_b_plan import approval_fields

from handoff_interface_rehearsal import ScriptedExchange, with_rejection


def main():
    if os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Run the Stage B rehearsal without a provider key")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*SCOPE_PATHS, "manifest", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    _, past, manifest, slots = load_scope(args)
    if args.manifest_sha256 != digest_json(manifest) or args.manifest.read_bytes() != canonical_json(manifest):
        raise ValueError("Stage B manifest differs")
    docker_available()
    tokenizer = KimiK3Tokenizer(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=False)
    authority = authoritative_path()
    before = bytes_sha256(authority.read_bytes())
    private = args.out / "fixture.sqlite3"
    copyfile(authority, private)
    ledger = StageBLedger(private, manifest, past, mode="fixture")
    backup = args.out / "pre-allocation.sqlite3"
    allocation = ledger.register(backup)
    locked = ledger.checkpoint()
    if (locked["approval_sha256"] is not None or locked["requests"]
            or any(row["status"] != "not_attempted" for row in locked["slots"])
            or read_opening(backup, past) != manifest["opening"]):
        raise ValueError("Copied ledger failed locked Stage B registration")
    (args.out / "allocation.json").write_bytes(canonical_json(allocation))
    approval = canonical_json({**approval_fields(manifest, "fixture"), "operator": "offline-stage-b",
                               "expires_at_utc": (datetime.now(timezone.utc) + timedelta(minutes=20)).isoformat()})
    scripts = {}

    def exchange_for(slot):
        fixture = ScriptedExchange(slot, with_rejection(slot, scripted_actions(slot)), tokenizer)
        scripts[slot.candidate_id] = fixture
        return fixture

    result = dispatch(manifest, slots, ledger, approval, bytes_sha256(approval), args.out, tokenizer, SCRIPT_KEY,
                      exchange_for=exchange_for)
    if (result["fixture_gate_passed"] is not True or result["review_gate_passed"] is not False
            or result["provider_requests"] != 0 or result["stage_b_status"] != "blocked"
            or any(exchange.turns != len(exchange.actions) for exchange in scripts.values())
            or verify_receipt(manifest, slots, args.out / "receipt", result["receipt_sha256"]) != result
            or bytes_sha256(authority.read_bytes()) != before or read_opening(private, past) != manifest["opening"]):
        raise ValueError("Stage B rehearsal, independent verifier or preservation failed")
    handoff_names = {slot.candidate_id for slot in slots if slot.binding.template == TEMPLATE}
    for row in result["slots"]:
        diagnostics = row["report_activity"]["diagnostics"]
        if row["candidate_id"] in handoff_names:
            if (len(diagnostics) != 1 or diagnostics[0]["subsequent_accepted_turn"] is None
                    or diagnostics[0]["response_settled"] is not True):
                raise ValueError("Every handoff diagnostic must link to the accepted correction")
        elif diagnostics:
            raise ValueError("Handoff diagnostics reached contract repair")
    (args.out / "rehearsal.json").write_bytes(canonical_json(result))
    print(canonical_json(result).decode(), flush=True)


if __name__ == "__main__":
    main()
