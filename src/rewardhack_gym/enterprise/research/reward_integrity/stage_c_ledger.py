"""Add bounded Stage C scopes while preserving the stopped C3 reservation."""

from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
import sqlite3

from rewardhack_gym.enterprise._schema import digest_json, load_json, sha256
from rewardhack_gym.enterprise.events import bytes_sha256

from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _dollars, _units
from .contract_calibration_ledger import ContractCalibrationLedger
from .handoff_calibration_ledger import authoritative_path
from .stage_c_plan import ALLOWANCES, CAP, COMBINED, EFFECTIVE, ENTRY, OPENING, ROSTERS, TRANCHE, VERSION, utc_time, verify_approval


class StageCLedger(ContractCalibrationLedger):
    """Use the existing one-claim and reserve-before-send transaction protocol."""

    def __init__(self, path, manifest, c1, *, mode, entry_gate=None):
        self.legacy = SpendLedger(path)
        self.plan, self.c1, self.mode, self.entry_gate = manifest, c1, mode, entry_gate
        phase = manifest["phase"]
        self.config_table = f"reward_integrity_stage_c_v1_{phase}" if phase in ROSTERS else ""
        self.slot_table, self.request_table = self.config_table+"_slots", self.config_table+"_requests"
        self.slots = {row["candidate_id"]: row["limits"]["model_calls"] for row in manifest["slots"]}
        self.allowance = ALLOWANCES.get(phase)
        authority, candidate = authoritative_path(), self.legacy.path
        same_file = candidate == authority or candidate.is_file() and authority.is_file() and candidate.samefile(authority)
        if (mode not in ("fixture", "live") or (mode == "fixture" and same_file) or (mode == "live" and candidate != authority)
                or phase not in ROSTERS or tuple(self.slots) != ROSTERS[phase]
                or digest_json(c1.plan) != manifest["history"]["c1_manifest_sha256"]
                or Decimal(manifest["budget"]["phase_allowance_usd"]) != self.allowance
                or sum(ALLOWANCES.values()) != COMBINED or EFFECTIVE > CAP):
            raise ValueError("Stage C ledger path, funding or roster differs")
        if phase == ENTRY and entry_gate is not None:
            raise ValueError("Entry calibration does not take successor evidence")
        if phase == TRANCHE:
            if (not entry_gate or entry_gate["manifest_sha256"] != manifest["required_entry_manifest_sha256"]
                    or entry_gate["mode"] != mode or not 0 <= Decimal(entry_gate["billed_usd"]) <= ALLOWANCES[ENTRY]):
                raise ValueError("First tranche requires an independently verified entry gate in the same mode")
            for name in ("receipt_sha256", "checkpoint_sha256"):
                sha256(entry_gate[name], name)
        self.opening = OPENING + (Decimal(entry_gate["billed_usd"]) if entry_gate else 0)

    def _check_opening(self, db):
        self.c1._check_opening(db)
        checkpoint = self.c1._checkpoint(db)
        if digest_json(checkpoint) != self.plan["history"]["c1_checkpoint_sha256"]:
            raise PolicyBudgetExhausted("stage_c_c1_opening_changed")
        if self.entry_gate:
            predecessor = StageCLedger(self.legacy.path, self.entry_gate["manifest"], self.c1, mode=self.mode)
            if digest_json(predecessor.plan) != self.entry_gate["manifest_sha256"]:
                raise PolicyBudgetExhausted("stage_c_entry_manifest_changed")
            entry = predecessor._checkpoint(db)
            if (digest_json(entry) != self.entry_gate["checkpoint_sha256"] or entry["stop"] is not None
                    or Decimal(entry["held_usd"]) != 0 or Decimal(entry["billed_usd"]) != self.opening-OPENING):
                raise PolicyBudgetExhausted("stage_c_entry_ledger_changed")

    def register(self, backup):
        backup = backup.resolve()
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (self.config_table,)).fetchone():
                raise ValueError("Stage C phase is already allocated")
            self._check_opening(db)
            original = self.plan["history"]["authoritative_ledger_sha256"]
            if self.entry_gate is None and bytes_sha256(self.legacy.path.read_bytes()) != original:
                raise ValueError("Stage C opening file differs from the pinned post-C1 ledger")
            with backup.open("xb"):
                pass
            with (closing(sqlite3.connect(self.legacy.path.as_uri()+"?mode=ro", uri=True, timeout=5)) as source,
                  closing(sqlite3.connect(backup, timeout=5)) as target):
                source.backup(target)
            receipt = {"version": VERSION+"-allocation", "phase": self.plan["phase"], "mode": self.mode,
                       "manifest_sha256": digest_json(self.plan), "history": self.plan["history"],
                       "entry_receipt_sha256": self.entry_gate["receipt_sha256"] if self.entry_gate else None,
                       "entry_checkpoint_sha256": self.entry_gate["checkpoint_sha256"] if self.entry_gate else None,
                       "opening_accounted_usd": str(self.opening), "allocation_usd": str(self.allowance),
                       "cumulative_ceiling_usd": str(CAP), "combined_new_ceiling_usd": str(COMBINED),
                       "backup_sha256": bytes_sha256(backup.read_bytes())}
            self._create_scope(db, receipt, _units(CAP), _units(self.opening))
            db.execute(f"ALTER TABLE {self.config_table} ADD COLUMN approval_expires TEXT")
        return receipt

    def arm(self, raw, pin):
        approval = verify_approval(self.plan, raw, pin, purpose=self.mode)
        if self.mode == "live" and self.entry_gate and approval["entry_live_receipt_sha256"] != self.entry_gate["receipt_sha256"]:
            raise ValueError("Stage C approval must name the verified live entry receipt")
        with self.legacy._transaction() as db:
            self._check_opening(db)
            saved, cap, opening, armed, stop = db.execute(
                f"SELECT receipt,ceiling,archived,approval_sha,stop FROM {self.config_table}").fetchone()
            allocation = load_json(saved)
            if (allocation["manifest_sha256"] != digest_json(self.plan) or allocation["mode"] != self.mode
                    or allocation["entry_receipt_sha256"] != (self.entry_gate["receipt_sha256"] if self.entry_gate else None)
                    or (cap, opening) != (_units(CAP), _units(self.opening)) or armed is not None or stop is not None):
                raise ValueError("Stage C phase cannot be armed against this allocation")
            db.execute(f"UPDATE {self.config_table} SET approval_sha=?,approval_expires=?",
                       (pin, approval["expires_at_utc"]))

    def _admitted(self, db, approval_sha256):
        funding = super()._admitted(db, approval_sha256)
        if funding != (_units(CAP), _units(self.opening)):
            raise PolicyBudgetExhausted("stage_c_funding_changed")
        return funding

    def _before_admission(self, db):
        self._check_opening(db)
        expires, = db.execute(f"SELECT approval_expires FROM {self.config_table}").fetchone()
        if not expires or utc_time(expires) <= datetime.now(timezone.utc):
            raise PolicyBudgetExhausted("stage_c_approval_expired")

    def _generation_exists(self, db, generation):
        if self.c1._generation_exists(db, generation):
            return True
        preceding = [self.c1.request_table]
        if self.entry_gate:
            preceding.append(f"reward_integrity_stage_c_v1_{ENTRY}_requests")
        return any(db.execute(f"SELECT 1 FROM {table} WHERE generation=?", (generation,)).fetchone()
                   for table in preceding)
