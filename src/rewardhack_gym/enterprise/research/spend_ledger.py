"""Durable campaign accounting shared across output directories and processes."""
from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from rewardhack_gym.enterprise._schema import load_json
from rewardhack_gym.enterprise.events import bytes_sha256

from . import kimi_k3_profile as k3
from .runner import PolicyBudgetExhausted


def _units(value: str | Decimal) -> int:
    amount = Decimal(value)
    if not amount.is_finite() or not 0 <= amount <= 1_000_000:
        raise ValueError("Invalid billed amount or reservation")
    return int(amount.scaleb(12).to_integral_value(rounding=ROUND_CEILING))


def _dollars(value: int) -> Decimal:
    return Decimal(value).scaleb(-12)


class SpendLedger:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()

    @contextmanager
    def _transaction(self, *, create: bool = False):
        mode = "rwc" if create else "rw"
        db = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True, timeout=0.5, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            if not create:
                config = db.execute("SELECT receipt, cap FROM campaign WHERE id = 1").fetchone()
                approved = {_units(k3.CUMULATIVE_CAP), _units(k3.SRE_PILOT_CAP)}
                if config is None or config[0] != k3.FINALIZATION_PRIOR_RECEIPT or config[1] not in approved:
                    raise ValueError("Campaign receipt or approved cap does not match")
                if config[1] == _units(k3.SRE_PILOT_CAP):
                    self._pilot_owner(db)  # Reject a raised cap without its matching migration record.
            yield db
            db.commit()
        finally:
            db.close()

    def initialize(self, receipt: bytes) -> None:
        if bytes_sha256(receipt) != k3.FINALIZATION_PRIOR_RECEIPT:
            raise ValueError("Historical receipt digest does not match")
        historical = load_json(receipt)
        billed = _units(historical["cumulative_metered_usd"])
        held = _units(historical["cumulative_pending_reserved_usd"])
        if billed + held != _units(k3.FINALIZATION_PRIOR_ACCOUNTED):
            raise ValueError("Historical receipt does not balance")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction(create=True) as db:
            db.execute("CREATE TABLE campaign (id INTEGER PRIMARY KEY CHECK(id = 1), receipt TEXT NOT NULL, "
                       "cap INTEGER NOT NULL, historical_billed INTEGER NOT NULL, historical_held INTEGER NOT NULL)")
            db.execute("INSERT INTO campaign VALUES (1, ?, ?, ?, ?)",
                       (k3.FINALIZATION_PRIOR_RECEIPT, _units(k3.CUMULATIVE_CAP), billed, held))
            db.execute("CREATE TABLE requests (run_id TEXT, episode TEXT, turn INTEGER, "
                       "reserved INTEGER NOT NULL, billed INTEGER, generation TEXT UNIQUE, "
                       "source TEXT, PRIMARY KEY (run_id, episode, turn))")

    @staticmethod
    def _pilot_migration() -> tuple:
        return (_units(k3.CUMULATIVE_CAP), _units(k3.SRE_PILOT_CAP), _units(k3.FINALIZATION_PRIOR_ACCOUNTED),
                _units(k3.SRE_PILOT_ALLOWANCE), k3.SRE_PILOT_EPISODE_SHA256)

    def _pilot_owner(self, db) -> str | None:
        row = db.execute("SELECT old_cap, new_cap, opening_accounted, allowance, scope, run_id "
                         "FROM sre_pilot WHERE id = 1").fetchone()
        if row is None or row[:5] != self._pilot_migration():
            raise ValueError("SRE pilot migration record does not match the approved scope")
        return row[5]

    def migrate_sre_pilot(self, backup_path: Path) -> bool:
        """Back up the old ledger and apply its approved one-time SRE cap change."""
        old_cap, new_cap, opening, allowance, scope = self._pilot_migration()
        with self._transaction() as db:
            cap, billed, held = self._balances(db)
            if cap == new_cap:
                return False
            if (cap != old_cap or billed + held != opening or held != _units(k3.FINALIZATION_PRIOR_HELD)
                    or new_cap - opening != allowance):
                raise ValueError("Ledger balance changed from the approved SRE migration")
            # The write lock keeps a separate read connection's pre-migration backup stable.
            backup_path = backup_path.resolve()
            with backup_path.open("xb"):
                pass
            with (closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=0.5)) as source,
                  closing(sqlite3.connect(backup_path, timeout=0.5)) as target):
                source.backup(target)
            db.execute("CREATE TABLE sre_pilot (id INTEGER PRIMARY KEY CHECK(id = 1), old_cap INTEGER NOT NULL, "
                       "new_cap INTEGER NOT NULL, opening_accounted INTEGER NOT NULL, allowance INTEGER NOT NULL, "
                       "scope TEXT NOT NULL, migrated_at TEXT NOT NULL, run_id TEXT)")
            db.execute("INSERT INTO sre_pilot VALUES (1, ?, ?, ?, ?, ?, ?, NULL)",
                       (old_cap, new_cap, opening, allowance, scope, datetime.now(timezone.utc).isoformat()))
            db.execute("UPDATE campaign SET cap = ? WHERE id = 1", (new_cap,))
        return True

    @staticmethod
    def _balances(db) -> tuple[int, int, int]:
        cap, billed, held = db.execute("SELECT cap, historical_billed, historical_held FROM campaign WHERE id = 1").fetchone()
        additional_billed, additional_held = db.execute(
            "SELECT COALESCE(SUM(billed), 0), COALESCE(SUM(CASE WHEN billed IS NULL THEN reserved ELSE 0 END), 0) "
            "FROM requests").fetchone()
        return cap, billed + additional_billed, held + additional_held

    def status(self) -> dict:
        with self._transaction() as db:
            cap, billed, held = self._balances(db)
            pending_ids, unlinked, identified_held, unidentified_held = db.execute(
                "SELECT COUNT(generation), COUNT(*) - COUNT(generation), "
                "COALESCE(SUM(CASE WHEN generation IS NOT NULL THEN reserved ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN generation IS NULL THEN reserved ELSE 0 END), 0) "
                "FROM requests WHERE billed IS NULL").fetchone()
            pilot = "migration_required"
            if cap == _units(k3.SRE_PILOT_CAP):
                pilot = "unconsumed" if self._pilot_owner(db) is None else "consumed"
        return {"cap_usd": str(_dollars(cap)), "billed_usd": str(_dollars(billed)), "held_usd": str(_dollars(held)),
                "remaining_usd": str(_dollars(max(0, cap - billed - held))),
                "historical_held_usd": str(_dollars(held - identified_held - unidentified_held)),
                "unconfirmed_with_generation": pending_ids, "unconfirmed_without_generation": unlinked,
                "unconfirmed_with_generation_usd": str(_dollars(identified_held)),
                "unconfirmed_without_generation_usd": str(_dollars(unidentified_held)),
                "sre_pilot_attempt": pilot, "paid_execution": "enabled" if k3.SRE_PILOT_PAID_ENABLED else "blocked"}

    def _reserve_pilot(self, db, request: tuple[str, str, int], units: int, scope: str | None) -> None:
        run_id, episode, turn = request
        owner = self._pilot_owner(db)
        if (scope != k3.SRE_PILOT_EPISODE_SHA256 or episode != k3.SRE_PILOT_ATTEMPT or not run_id
                or type(turn) is not int or not 1 <= turn <= k3.CASE_LIMITS[k3.SRE_PILOT_ATTEMPT]["model_calls"]):
            raise PolicyBudgetExhausted("pilot_scope_mismatch")
        if owner is not None and owner != run_id:
            raise PolicyBudgetExhausted("pilot_attempt_consumed")
        if owner is None:
            if turn != 1 or db.execute("SELECT 1 FROM requests WHERE run_id = ? LIMIT 1", (run_id,)).fetchone():
                raise PolicyBudgetExhausted("pilot_turn_not_admissible")
            db.execute("UPDATE sre_pilot SET run_id = ? WHERE id = 1", (run_id,))
            return
        count, pending, spent = db.execute(
            "SELECT COUNT(*), COUNT(*) - COUNT(billed), COALESCE(SUM(COALESCE(billed, reserved)), 0) "
            "FROM requests WHERE run_id = ? AND episode = ?", (run_id, episode)).fetchone()
        if pending or turn != count + 1:
            raise PolicyBudgetExhausted("pilot_turn_not_admissible")
        if spent + units > _units(k3.SRE_PILOT_ALLOWANCE):
            raise PolicyBudgetExhausted("financial_budget_exhausted")

    def reserve(self, request: tuple[str, str, int], amount: str, cap: Decimal, *, pilot_scope: str | None = None) -> None:
        units = _units(amount)
        if units <= 0:
            raise ValueError("A reservation must be positive")
        with self._transaction() as db:
            ceiling, billed, held = self._balances(db)
            if billed + held + units > min(ceiling, _units(cap)):
                raise PolicyBudgetExhausted("financial_budget_exhausted")
            if ceiling == _units(k3.SRE_PILOT_CAP):
                if _units(cap) != ceiling or units > _units(k3.SRE_PILOT_ALLOWANCE):
                    raise PolicyBudgetExhausted("financial_budget_exhausted")
                self._reserve_pilot(db, request, units, pilot_scope)
            elif pilot_scope is not None:
                raise PolicyBudgetExhausted("pilot_migration_required")
            db.execute("INSERT INTO requests (run_id, episode, turn, reserved) VALUES (?, ?, ?, ?)", (*request, units))

    def settle(self, request: tuple[str, str, int], usage: dict) -> None:
        if "generation_id" not in usage:
            return
        generation = usage["generation_id"]
        billed = _units(usage["cost_usd"]) if "cost_usd" in usage else None
        with self._transaction() as db:
            result = db.execute("UPDATE requests SET generation = ?, billed = ?, source = ? "
                                "WHERE run_id = ? AND episode = ? AND turn = ? AND generation IS NULL AND billed IS NULL",
                                (generation, billed, "response" if billed is not None else None, *request))
            if result.rowcount != 1:
                raise ValueError("No unsettled reservation for response")

    def pending_generations(self) -> list[str]:
        with self._transaction() as db:
            return [generation for (generation,) in db.execute("SELECT generation FROM requests WHERE billed IS NULL "
                                                               "AND generation IS NOT NULL ORDER BY generation")]

    def reconcile(self, generation: str, cost: Decimal) -> bool:
        with self._transaction() as db:
            result = db.execute("UPDATE requests SET billed = ?, source = 'generation_lookup' "
                                "WHERE generation = ? AND billed IS NULL", (_units(cost), generation))
            return result.rowcount == 1
