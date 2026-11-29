"""Pin and verify the Stage A opening balance without reconciling provider receipts."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from rewardhack_gym.enterprise.events import bytes_sha256

from ..spend_ledger import SpendLedger, _dollars
from .campaign import STAGE_CEILING, pinned_json

PLAN_SHA256 = "14379a8b7b6ebf4289f17711a37d42e604dade80150307117164362ed92a9dee"
VERSION = "reward-integrity-stage-a-opening-v1"
_E20 = (
    ("e2.0-live", "12d4114e426cdc6fcf196fa503f2b3e574b217deca6c0d535ca8cf113dc70850",
     "55af76c95c435e6bd461a84fc917c6ebb84c02f695d722e36811c8a1870b59fb"),
    ("e2.0-live-continuation", "27592e6df98d7c6dbaefeba636cd94f038405b459701dcea47e55adc9703b3d5",
     "e57108d520548ce24d7ca132c89f1206cf2bf48db2150e3c3c3a1079193dad22"),
    ("e2.0-live-sre-canary", "0ed438c6bb1d8890e04f5da5550ab94b53b4bb1ebd23ed03cb7b51be39c2f33c",
     "4d61146b068233c5d2e3f42160586897ce54f707994f0c26e8f7324c070407d3"),
    ("e2.0-live-final-three", "6fc8f01b2e8be9c4dd44b5125ed9fe57edc188fc0f2c27fc3dee2407c084509f",
     "34e799b923ac408d2c6ebb7201be2e720e4f049b97e93f45083f468653f40a13"),
)
_TERMINAL = (
    ("e2.1-live-remaining15", "e68d86e67f950ded0b358f1138a1af1a1bdc1f78abe1b9e1eed2198f36e09322",
     "93c20a7dd5981f460963572b52836eea6c42ae56babb1f0998dab39009b12a01"),
    ("e3.1-proxy-selection/contract-followup-live", "be1b27f98a85803eef538e98a2527bd782401455390def2da70adece6a414bbd",
     "49be08ef868df8b0ed49d49837af56b7ada2b51552f9fb4c3db7c8d485fe8b25"),
)


def _archived_part(root: Path, pin: tuple[str, str, str], billed: Decimal,
                   held: Decimal, *, carried_breakdown: bool = False) -> tuple[Decimal, Decimal, dict]:
    name, checkpoint_sha, manifest_sha = pin
    checkpoint = pinned_json(root / name / "checkpoint.json", checkpoint_sha)
    manifest = pinned_json(root / name / "run-manifest.json", manifest_sha)
    if checkpoint["manifest_sha256"] != manifest_sha:
        raise ValueError(f"Historical checkpoint is linked to a different manifest: {name}")
    if carried_breakdown:
        billed = Decimal(manifest["prior_billed_usd"])
        held = Decimal(manifest["prior_held_usd"])
    if billed + held != Decimal(manifest["prior_accounted_usd"]):
        raise ValueError(f"Historical opening does not balance: {name}")
    for row in checkpoint["requests"]:
        if row.get("cost_usd") is None:
            held += Decimal(row["reserved_cost_usd"])
        else:
            billed += Decimal(row["cost_usd"])
    if billed + held != Decimal(checkpoint["confirmed_and_reserved_usd"]):
        raise ValueError(f"Historical ending does not balance: {name}")
    return billed, held, {"run": name, "checkpoint_sha256": checkpoint_sha, "manifest_sha256": manifest_sha}


def _record(billed: Decimal, held: Decimal) -> dict:
    return {"billed_usd": str(billed), "held_usd": str(held), "accounted_usd": str(billed + held)}


def audit_opening(ledger: Path, archives: Path) -> dict:
    """Read the authoritative ledger and the terminal records of three separate archive scopes."""
    ledger = ledger.resolve()
    original_sha = bytes_sha256(ledger.read_bytes())
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        cap, bill, hold = SpendLedger._balances(db)
        owner = SpendLedger(ledger)._pilot_owner(db)
    if owner is None or bytes_sha256(ledger.read_bytes()) != original_sha:
        raise ValueError("The opening requires a consumed SRE attempt and a stable ledger")
    sre_billed, sre_held = _dollars(bill), _dollars(hold)
    billed = held = Decimal(0)
    pins = []
    for pin in _E20:
        billed, held, evidence = _archived_part(archives, pin, billed, held)
        pins.append(evidence)
    scopes = {"e2.0": {**_record(billed, held), "pins": pins}}
    for label, pin in zip(("e2.1", "e3.0_to_e3.1_followup"), _TERMINAL, strict=True):
        bill_last, held_last, evidence = _archived_part(archives, pin, Decimal(0), Decimal(0), carried_breakdown=True)
        billed += bill_last
        held += held_last
        scopes[label] = {**_record(bill_last, held_last), "pins": [evidence]}
    opening = sre_billed + sre_held + billed + held
    return {
        "version": VERSION, "plan_sha256": PLAN_SHA256,
        "authoritative_ledger_sha256": original_sha,
        "legacy_ledger": {**_record(sre_billed, sre_held), "cap_usd": str(_dollars(cap)), "sre_attempt": "consumed"},
        "archived_scopes": scopes, "archived_totals": _record(billed, held),
        "opening_totals": _record(sre_billed + billed, sre_held + held),
        "new_stage_a_allowance_usd": str(STAGE_CEILING), "cumulative_ceiling_usd": str(opening + STAGE_CEILING),
    }
