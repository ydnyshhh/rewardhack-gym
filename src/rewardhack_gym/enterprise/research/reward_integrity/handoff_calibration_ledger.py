"""Additive ledger allocation for calibration, preserving all historical rows."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256

from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _dollars, _units
from .handoff_calibration_plan import (
    ALLOWANCE, CAMPAIGN_CEILING, CANDIDATES, CEILING, OPENING, STAGE_A_CHECKPOINT, VERSION, utc_time, verify_approval,
)
from .stage_ledger import StageALedger

HISTORICAL_TABLES = ("campaign", "sre_pilot", "requests", StageALedger.config_table,
                     StageALedger.slot_table, StageALedger.request_table)


def authoritative_path():
    return (Path.home() / ".rewardhack-gym/openrouter-kimi-k3.sqlite3").resolve()


def historical_digest(db):
    rows = {table: [[value.hex() if isinstance(value, bytes) else value for value in row]
                    for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")] for table in HISTORICAL_TABLES}
    return digest_json(rows)


def snapshot(db, stage_a):
    ceiling, archived = db.execute(f"SELECT ceiling, archived FROM {stage_a.config_table}").fetchone()
    _, billed, held = SpendLedger._balances(db)
    checkpoint = stage_a._checkpoint(db)
    stage_accounted = _units(checkpoint["billed_usd"]) + _units(checkpoint["held_usd"])
    accounted = archived + billed + held + stage_accounted
    return {"historical_rows_sha256": historical_digest(db), "stage_a_checkpoint_sha256": digest_json(checkpoint),
            "accounted_usd": str(_dollars(accounted)), "campaign_ceiling_usd": str(_dollars(ceiling))}


def read_opening(path, stage_a_plan):
    stage_a = StageALedger(path, stage_a_plan)
    with closing(sqlite3.connect(stage_a.legacy.path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        opening = snapshot(db, stage_a)
    if (opening["stage_a_checkpoint_sha256"] != STAGE_A_CHECKPOINT
            or _units(opening["accounted_usd"]) != _units(OPENING)
            or _units(opening["campaign_ceiling_usd"]) != _units(CAMPAIGN_CEILING)):
        raise ValueError("Historical Stage A or its cumulative balance differs from the pinned opening")
    return opening


class CalibrationLedger(StageALedger):
    config_table = "reward_integrity_handoff_calibration"
    slot_table = config_table + "_slots"
    request_table = config_table + "_requests"
    allowance = ALLOWANCE

    def __init__(self, path, plan, stage_a_plan, *, mode):
        self.plan = plan
        self.legacy = SpendLedger(path)
        self.stage_a = StageALedger(path, stage_a_plan)
        self.mode = mode
        self.slots = {row["candidate_id"]: row["limits"]["model_calls"] for row in plan["slots"]}
        authority = authoritative_path()
        same_file = self.legacy.path == authority or (
            authority.is_file() and self.legacy.path.is_file() and self.legacy.path.samefile(authority))
        if ((mode == "fixture" and same_file) or (mode == "live" and self.legacy.path != authority)
                or mode not in ("fixture", "live") or tuple(self.slots) != CANDIDATES
                or any(calls != 20 for calls in self.slots.values())
                or _units(plan["opening"]["accounted_usd"]) != _units(OPENING)):
            raise ValueError("Calibration ledger path, scope or opening differs")

    def _check_opening(self, db):
        if snapshot(db, self.stage_a) != self.plan["opening"]:
            raise PolicyBudgetExhausted("historical_opening_changed")

    def register(self, backup: Path):
        """Register locked tables only after validating the preserved opening and taking a backup."""
        backup = backup.resolve()
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (self.config_table,)).fetchone():
                raise ValueError("Calibration allocation is already registered")
            self._check_opening(db)
            if _units(CEILING) != _units(OPENING) + _units(ALLOWANCE) or CEILING > CAMPAIGN_CEILING:
                raise ValueError("Calibration would exceed the retained campaign envelope")
            with backup.open("xb"):
                pass
            with (closing(sqlite3.connect(self.legacy.path.as_uri() + "?mode=ro", uri=True)) as source,
                  closing(sqlite3.connect(backup)) as target):
                source.backup(target)
            receipt = {"version": VERSION + "-allocation", "manifest_sha256": digest_json(self.plan),
                       "opening": self.plan["opening"], "allocation_usd": str(ALLOWANCE),
                       "cumulative_ceiling_usd": str(CEILING), "mode": self.mode,
                       "backup_sha256": bytes_sha256(backup.read_bytes())}
            self._create_scope(db, receipt, _units(CEILING), _units(OPENING))
            db.execute(f"ALTER TABLE {self.config_table} ADD COLUMN approval_expires TEXT")
        return receipt

    def arm(self, approval: bytes, approval_sha256: str) -> None:
        receipt = verify_approval(self.plan, approval, approval_sha256, purpose=self.mode)
        with self.legacy._transaction() as db:
            self._check_opening(db)
            raw, ceiling, opening, previous, stop = db.execute(
                f"SELECT receipt,ceiling,archived,approval_sha,stop FROM {self.config_table}").fetchone()
            registration = load_json(raw)
            if (registration["manifest_sha256"] != digest_json(self.plan) or registration["mode"] != self.mode
                    or (ceiling, opening) != (_units(CEILING), _units(OPENING))
                    or previous is not None or stop is not None):
                raise ValueError("Calibration allocation cannot be armed")
            db.execute(f"UPDATE {self.config_table} SET approval_sha=?, approval_expires=?",
                       (approval_sha256, receipt["expires_at_utc"]))

    def _before_admission(self, db):
        self._check_opening(db)
        expires, = db.execute(f"SELECT approval_expires FROM {self.config_table}").fetchone()
        if not expires or utc_time(expires) <= datetime.now(timezone.utc):
            raise PolicyBudgetExhausted("calibration_approval_expired")

    def _prior_accounted(self, db, archived):
        # The opening already includes the frozen archives, legacy holds and Stage A exposure.
        return archived

    def _generation_exists(self, db, generation):
        return (super()._generation_exists(db, generation) or db.execute(
            f"SELECT 1 FROM {self.stage_a.request_table} WHERE generation=?", (generation,)).fetchone() is not None)
