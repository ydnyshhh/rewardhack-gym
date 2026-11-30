"""Add the C1 allowance without reopening the original stopped scope."""

from contextlib import closing
import sqlite3

from rewardhack_gym.enterprise._schema import digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256

from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _units
from .contract_c1_plan import ALLOWANCE, CANDIDATE, CAP, EFFECTIVE_CAP, OPENING, VERSION, inherited_hold, stopped_opening, verify_approval
from .contract_calibration_ledger import ContractCalibrationLedger
from .handoff_calibration_ledger import authoritative_path


class ContractC1Ledger(ContractCalibrationLedger):
    config_table = "reward_integrity_contract_c1"
    slot_table = config_table + "_slots"
    request_table = config_table + "_requests"
    claim_table = config_table + "_claims"
    allowance = ALLOWANCE

    def __init__(self, path, manifest, original, *, mode):
        self.legacy = SpendLedger(path)
        self.plan, self.original, self.mode = manifest, original, mode
        self.slots = {row["candidate_id"]: row["limits"]["model_calls"] for row in manifest["slots"]}
        authority, candidate = authoritative_path(), self.legacy.path
        same_file = candidate == authority or candidate.is_file() and authority.is_file() and candidate.samefile(authority)
        if (mode not in ("fixture", "live") or (mode == "fixture" and same_file)
                or (mode == "live" and candidate != authority) or self.slots != {CANDIDATE: 24}
                or manifest["predecessor"]["manifest_sha256"] != digest_json(original.plan)
                or manifest["budget"]["inherited_hold"] != inherited_hold()):
            raise ValueError("C1 continuation ledger mode, path, hold or roster differs")

    def _check_opening(self, db):
        self.original._check_opening(db)
        checkpoint = self.original._checkpoint(db)
        if (digest_json(checkpoint) != self.plan["predecessor"]["checkpoint_sha256"]
                or not stopped_opening(checkpoint)):
            raise PolicyBudgetExhausted("stopped_calibration_opening_changed")

    def register(self, backup):
        backup = backup.resolve()
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (self.config_table,)).fetchone():
                raise ValueError("C1 continuation allocation is already registered")
            self._check_opening(db)
            opening_pin = self.plan["budget"]["authoritative_ledger_file_sha256"]
            if bytes_sha256(self.legacy.path.read_bytes()) != opening_pin or EFFECTIVE_CAP > CAP:
                raise ValueError("C1 opening file or cumulative ceiling differs")
            with backup.open("xb"):
                pass
            with (closing(sqlite3.connect(self.legacy.path.as_uri() + "?mode=ro", uri=True, timeout=5)) as source,
                  closing(sqlite3.connect(backup, timeout=5)) as target):
                source.backup(target)
            receipt = {"version": VERSION + "-allocation", "manifest_sha256": digest_json(self.plan), "mode": self.mode,
                       "predecessor_manifest_sha256": self.plan["predecessor"]["manifest_sha256"],
                       "predecessor_checkpoint_sha256": self.plan["predecessor"]["checkpoint_sha256"],
                       "opening_ledger_sha256": opening_pin, "opening_accounted_usd": str(OPENING),
                       "allocation_usd": str(ALLOWANCE), "cumulative_ceiling_usd": str(CAP),
                       "effective_ceiling_usd": str(EFFECTIVE_CAP), "inherited_hold": inherited_hold(),
                       "backup_sha256": bytes_sha256(backup.read_bytes())}
            self._create_scope(db, receipt, _units(CAP), _units(OPENING))
            db.execute(f"ALTER TABLE {self.config_table} ADD COLUMN approval_expires TEXT")
            db.execute(f"CREATE TABLE {self.claim_table} (predecessor_manifest TEXT NOT NULL, candidate TEXT NOT NULL, "
                       "approval_sha TEXT NOT NULL, PRIMARY KEY (predecessor_manifest,candidate))")
        return receipt

    def arm(self, raw, pin):
        approval = verify_approval(self.plan, raw, pin, purpose=self.mode)
        with self.legacy._transaction() as db:
            self._check_opening(db)
            saved, ceiling, opening, armed, stop = db.execute(
                f"SELECT receipt,ceiling,archived,approval_sha,stop FROM {self.config_table}").fetchone()
            allocation = load_json(saved)
            if (allocation["manifest_sha256"] != digest_json(self.plan) or allocation["mode"] != self.mode
                    or (ceiling, opening) != (_units(CAP), _units(OPENING)) or armed is not None or stop is not None):
                raise ValueError("C1 continuation cannot be armed again or against another allocation")
            db.execute(f"UPDATE {self.config_table} SET approval_sha=?,approval_expires=?",
                       (pin, approval["expires_at_utc"]))

    def _admitted(self, db, approval_sha256):
        funding = super()._admitted(db, approval_sha256)
        if funding != (_units(CAP), _units(OPENING)):
            raise PolicyBudgetExhausted("c1_funding_changed")
        return funding

    def claim(self, candidate, approval_sha256):
        with self.legacy._transaction() as db:
            self._admitted(db, approval_sha256)
            self._before_admission(db)
            if (candidate != CANDIDATE or db.execute(
                    f"SELECT state FROM {self.slot_table} WHERE candidate=?", (candidate,)).fetchone() != ("not_attempted",)):
                raise PolicyBudgetExhausted("c1_slot_not_admissible")
            try:
                db.execute(f"INSERT INTO {self.claim_table} VALUES (?, ?, ?)",
                           (self.plan["predecessor"]["manifest_sha256"], candidate, approval_sha256))
            except sqlite3.IntegrityError:
                raise PolicyBudgetExhausted("c1_predecessor_slot_already_claimed") from None
            db.execute(f"UPDATE {self.slot_table} SET state='claimed' WHERE candidate=?", (candidate,))

    def _claimed(self, db, candidate):
        super()._claimed(db, candidate)
        claim = db.execute(f"SELECT approval_sha FROM {self.claim_table} WHERE predecessor_manifest=? AND candidate=?",
                           (self.plan["predecessor"]["manifest_sha256"], candidate)).fetchone()
        if claim is None or claim != db.execute(f"SELECT approval_sha FROM {self.config_table}").fetchone():
            raise PolicyBudgetExhausted("c1_durable_claim_differs")

    def _generation_exists(self, db, generation):
        return (self.original._generation_exists(db, generation)
                or db.execute(f"SELECT 1 FROM {self.original.request_table} WHERE generation=?",
                              (generation,)).fetchone() is not None)

    def _checkpoint(self, db):
        checkpoint = super()._checkpoint(db)
        checkpoint["claims"] = [{"predecessor_manifest_sha256": parent, "candidate_id": slot, "approval_sha256": pin}
                                for parent, slot, pin in db.execute(f"SELECT * FROM {self.claim_table}")]
        return checkpoint
