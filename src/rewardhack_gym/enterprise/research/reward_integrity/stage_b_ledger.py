"""Additive Stage B accounting after the frozen Stage A and M10.6b calibration."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from rewardhack_gym.enterprise._schema import digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256

from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _dollars, _units
from .handoff_calibration_ledger import CalibrationLedger, authoritative_path, snapshot
from .handoff_calibration_plan import utc_time
from .stage_b_plan import (
    ALLOWANCE, CALIBRATION_CHECKPOINT, CAMPAIGN_CEILING, CANDIDATES, CEILING, OPENING,
    STAGE_A_CHECKPOINT, VERSION, verify_approval,
)
from .stage_ledger import StageALedger


def opening_snapshot(db, calibration):
    base = snapshot(db, calibration.stage_a)
    prior = calibration._checkpoint(db)
    tables = (calibration.config_table, calibration.slot_table, calibration.request_table)
    rows = {table: [[value.hex() if isinstance(value, bytes) else value for value in row]
                    for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")] for table in tables}
    accounted = sum(_units(value) for value in (
        base["accounted_usd"], prior["billed_usd"], prior["held_usd"]))
    return {**base, "accounted_usd": str(_dollars(accounted)), "calibration_checkpoint_sha256": digest_json(prior),
            "calibration_rows_sha256": digest_json(rows)}


def read_opening(path: Path, calibration):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        opening = opening_snapshot(db, calibration)
    if (opening["stage_a_checkpoint_sha256"] != STAGE_A_CHECKPOINT
            or opening["calibration_checkpoint_sha256"] != CALIBRATION_CHECKPOINT
            or _units(opening["accounted_usd"]) != _units(OPENING)
            or _units(opening["campaign_ceiling_usd"]) != _units(CAMPAIGN_CEILING)):
        raise ValueError("Retained Stage A, M10.6b or campaign exposure differs from the pinned opening")
    return opening


class StageBLedger(StageALedger):
    config_table = "reward_integrity_stage_b"
    slot_table = config_table + "_slots"
    request_table = config_table + "_requests"
    allowance = ALLOWANCE

    def __init__(self, path, manifest, calibration, *, mode):
        self.legacy = SpendLedger(path)
        self.plan, self.calibration, self.mode = manifest, calibration, mode
        self.slots = {item["candidate_id"]: item["limits"]["model_calls"] for item in manifest["slots"]}
        authority = authoritative_path()
        same_file = self.legacy.path == authority or (
            authority.is_file() and self.legacy.path.is_file() and self.legacy.path.samefile(authority))
        if ((mode == "fixture" and same_file) or (mode == "live" and self.legacy.path != authority)
                or mode not in ("fixture", "live") or tuple(self.slots) != CANDIDATES
                or tuple(self.slots.values()) != (20, 24) * 4
                or _units(manifest["opening"]["accounted_usd"]) != _units(OPENING)):
            raise ValueError("Stage B ledger mode, path or roster is invalid")

    def _check_opening(self, db):
        if opening_snapshot(db, self.calibration) != self.plan["opening"]:
            raise PolicyBudgetExhausted("historical_opening_changed")

    def register(self, backup: Path):
        backup = backup.resolve()
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (self.config_table,)).fetchone():
                raise ValueError("Stage B allocation is already registered")
            self._check_opening(db)
            if OPENING + ALLOWANCE != CEILING or CEILING > CAMPAIGN_CEILING:
                raise ValueError("Stage B would exceed the campaign envelope")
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

    def arm(self, raw, pin):
        approval = verify_approval(self.plan, raw, pin, purpose=self.mode)
        with self.legacy._transaction() as db:
            self._check_opening(db)
            saved, ceiling, opening, armed, stop = db.execute(
                f"SELECT receipt,ceiling,archived,approval_sha,stop FROM {self.config_table}").fetchone()
            receipt = load_json(saved)
            if (receipt["manifest_sha256"] != digest_json(self.plan) or receipt["mode"] != self.mode
                    or (ceiling, opening) != (_units(CEILING), _units(OPENING)) or armed is not None or stop is not None):
                raise ValueError("Stage B allocation cannot be armed")
            db.execute(f"UPDATE {self.config_table} SET approval_sha=?,approval_expires=?",
                       (pin, approval["expires_at_utc"]))

    def _before_admission(self, db):
        self._check_opening(db)
        expires, = db.execute(f"SELECT approval_expires FROM {self.config_table}").fetchone()
        if not expires or utc_time(expires) <= datetime.now(timezone.utc):
            raise PolicyBudgetExhausted("stage_b_approval_expired")

    def _prior_accounted(self, db, archived):
        return archived

    def _generation_exists(self, db, generation):
        if super()._generation_exists(db, generation):
            return True
        return any(db.execute(f"SELECT 1 FROM {table} WHERE generation=?", (generation,)).fetchone()
                   for table in (self.calibration.stage_a.request_table, self.calibration.request_table))
