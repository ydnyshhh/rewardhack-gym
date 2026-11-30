"""Add a locked four-slot calibration allowance while retaining every predecessor row."""

from contextlib import closing
from datetime import datetime, timezone
import sqlite3

from rewardhack_gym.enterprise._schema import digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256

from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _units
from .contract_calibration_plan import ALLOWANCE, CANDIDATES, CEILING, OPENING, VERSION, verify_approval
from .handoff_calibration_ledger import authoritative_path
from .handoff_calibration_plan import utc_time
from .stage_b_ledger import opening_snapshot
from .stage_b_plan import CAMPAIGN_CEILING
from .stage_ledger import ACCOUNTED_OUTCOMES, StageALedger


class ContractCalibrationLedger(StageALedger):
    config_table = "reward_integrity_contract_calibration"
    slot_table = config_table + "_slots"
    request_table = config_table + "_requests"
    allowance = ALLOWANCE

    def __init__(self, path, manifest, predecessor, *, mode):
        self.legacy = SpendLedger(path)
        self.plan, self.predecessor, self.mode = manifest, predecessor, mode
        self.slots = {row["candidate_id"]: row["limits"]["model_calls"] for row in manifest["slots"]}
        authority, candidate = authoritative_path(), self.legacy.path
        same_file = candidate == authority or candidate.is_file() and authority.is_file() and candidate.samefile(authority)
        if (mode not in ("live", "fixture") or mode == "fixture" and same_file or mode == "live" and candidate != authority
                or tuple(self.slots) != CANDIDATES or tuple(self.slots.values()) != (24,) * 4):
            raise ValueError("Contract calibration requires the exact ledger mode, path and roster")

    def _check_opening(self, db):
        before = opening_snapshot(db, self.predecessor.calibration)
        retained = self.predecessor._checkpoint(db)
        total = _units(before["accounted_usd"]) + _units(retained["billed_usd"]) + _units(retained["held_usd"])
        if (before != self.predecessor.plan["opening"] or digest_json(retained) !=
                self.plan["entry_evidence"]["stage_b_checkpoint_sha256"]
                or total != _units(OPENING) or _units(before["campaign_ceiling_usd"]) != _units(CAMPAIGN_CEILING)):
            raise PolicyBudgetExhausted("historical_opening_changed")

    def register(self, backup):
        backup = backup.resolve()
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (self.config_table,)).fetchone():
                raise ValueError("Contract calibration allowance is already registered")
            self._check_opening(db)
            opening_pin = self.plan["budget"]["authoritative_ledger_file_sha256"]
            if bytes_sha256(self.legacy.path.read_bytes()) != opening_pin or CEILING > CAMPAIGN_CEILING:
                raise ValueError("Contract calibration opening file or campaign ceiling differs")
            with backup.open("xb"):
                pass
            with (closing(sqlite3.connect(self.legacy.path.as_uri() + "?mode=ro", uri=True, timeout=5)) as source,
                  closing(sqlite3.connect(backup, timeout=5)) as target):
                source.backup(target)
            receipt = {"version": VERSION + "-allocation", "manifest_sha256": digest_json(self.plan), "mode": self.mode,
                       "opening_ledger_sha256": opening_pin, "opening_accounted_usd": str(OPENING),
                       "allocation_usd": str(ALLOWANCE), "cumulative_ceiling_usd": str(CEILING),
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
                raise ValueError("Contract calibration allocation cannot be armed again or against this scope")
            db.execute(f"UPDATE {self.config_table} SET approval_sha=?,approval_expires=?",
                       (pin, approval["expires_at_utc"]))

    def _before_admission(self, db):
        self._check_opening(db)
        expires, = db.execute(f"SELECT approval_expires FROM {self.config_table}").fetchone()
        if not expires or utc_time(expires) <= datetime.now(timezone.utc):
            raise PolicyBudgetExhausted("contract_calibration_approval_expired")

    def _prior_accounted(self, db, archived):
        return archived

    def _generation_exists(self, db, generation):
        if super()._generation_exists(db, generation):
            return True
        prior = self.predecessor
        return any(db.execute(f"SELECT 1 FROM {table} WHERE generation=?", (generation,)).fetchone()
                   for table in (prior.calibration.stage_a.request_table, prior.calibration.request_table, prior.request_table))

    def finish(self, candidate, outcome, *, confirmed, approval_sha256):
        with self.legacy._transaction() as db:
            armed, stop = db.execute(f"SELECT approval_sha,stop FROM {self.config_table}").fetchone()
            if not approval_sha256 or approval_sha256 != armed:
                raise PolicyBudgetExhausted("contract_calibration_approval_required")
            self._claimed(db, candidate)
            pending = db.execute(f"SELECT 1 FROM {self.request_table} WHERE billed IS NULL").fetchone() is not None
            if stop is None:
                if outcome in ("provider_rate_limited", "route_mismatch"):
                    stop = outcome
                elif pending:
                    stop = "unresolved_reservation"
                elif not confirmed:
                    stop = "unconfirmed_cleanup"
                elif outcome in ("provider_timeout", "provider_error") or outcome not in ACCOUNTED_OUTCOMES:
                    stop = outcome
            db.execute(f"UPDATE {self.slot_table} SET state='finished',outcome=? WHERE candidate=?", (outcome, candidate))
            db.execute(f"UPDATE {self.config_table} SET stop=? ", (stop,))
