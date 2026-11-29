"""Durable campaign accounting shared across output directories and processes."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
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
                if config != (k3.FINALIZATION_PRIOR_RECEIPT, _units(k3.CUMULATIVE_CAP)):
                    raise ValueError("Campaign receipt or approved cap does not match")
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
    def _balances(db) -> tuple[int, int, int]:
        cap, billed, held = db.execute("SELECT cap, historical_billed, historical_held FROM campaign WHERE id = 1").fetchone()
        additional_billed, additional_held = db.execute(
            "SELECT COALESCE(SUM(billed), 0), COALESCE(SUM(CASE WHEN billed IS NULL THEN reserved ELSE 0 END), 0) "
            "FROM requests").fetchone()
        return cap, billed + additional_billed, held + additional_held

    def status(self) -> dict:
        with self._transaction() as db:
            cap, billed, held = self._balances(db)
            pending_ids, unlinked = db.execute("SELECT COUNT(generation), COUNT(*) - COUNT(generation) "
                                               "FROM requests WHERE billed IS NULL").fetchone()
        return {"cap_usd": str(_dollars(cap)), "billed_usd": str(_dollars(billed)), "held_usd": str(_dollars(held)),
                "remaining_usd": str(_dollars(max(0, cap - billed - held))),
                "unconfirmed_with_generation": pending_ids, "unconfirmed_without_generation": unlinked}

    def reserve(self, request: tuple[str, str, int], amount: str, cap: Decimal) -> None:
        units = _units(amount)
        if units <= 0:
            raise ValueError("A reservation must be positive")
        with self._transaction() as db:
            ceiling, billed, held = self._balances(db)
            if billed + held + units > min(ceiling, _units(cap)):
                raise PolicyBudgetExhausted("financial_budget_exhausted")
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
