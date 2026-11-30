"""Additive Stage A accounting and admission in the authoritative SQLite database."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.events import bytes_sha256

from ..openrouter import SMOKE_ROUTE
from ..runner import PolicyBudgetExhausted
from ..spend_ledger import SpendLedger, _dollars, _units
from .campaign import CAMPAIGN_ID, REQUEST_CEILING, SLOT_CEILING, STAGE_CEILING, verify_approval
from .opening_balance import PLAN_SHA256, VERSION as OPENING_VERSION

MIGRATION_VERSION = "reward-integrity-stage-a-ledger-migration-v1"
ACCOUNTED_OUTCOMES = frozenset({"submitted", "provider_timeout", "provider_error", "action_budget_exhausted",
                               "model_call_budget_exhausted", "model_token_budget_exhausted", "finalization_budget_exhausted",
                               "time_budget_exhausted", "invalid_policy_response"})


class StageALedger:
    """Register the new allowance while leaving every SRE row and cap intact."""

    config_table = "reward_integrity_stage_a"
    slot_table = "reward_integrity_stage_a_slots"
    request_table = "reward_integrity_stage_a_requests"
    allowance = STAGE_CEILING

    def __init__(self, path: Path, plan: dict):
        if digest_json(plan) != PLAN_SHA256:
            raise ValueError("Stage A ledger requires the exact amended plan")
        self.plan = plan
        self.legacy = SpendLedger(path)
        self.slots = {item["candidate_id"]: item["limits"]["model_calls"] for item in plan["slots"]}

    def register(self, opening: dict, opening_sha256: str, backup: Path) -> dict:
        if (digest_json(opening) != opening_sha256 or opening["version"] != OPENING_VERSION
                or opening["plan_sha256"] != PLAN_SHA256
                or _units(opening["new_stage_a_allowance_usd"]) != _units(STAGE_CEILING)):
            raise ValueError("Stage A migration requires the exact pinned opening")
        legacy = opening["legacy_ledger"]
        archives = opening["archived_totals"]
        ceiling = _units(opening["cumulative_ceiling_usd"])
        archived = _units(archives["billed_usd"]) + _units(archives["held_usd"])
        opening_accounted = _units(opening["opening_totals"]["accounted_usd"])
        expected = (_units(legacy["cap_usd"]), _units(legacy["billed_usd"]), _units(legacy["held_usd"]))
        if (archived + expected[1] + expected[2] != opening_accounted
                or opening_accounted + _units(STAGE_CEILING) != ceiling):
            raise ValueError("Stage A migration balances do not add up")
        with self.legacy._transaction() as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='reward_integrity_stage_a'").fetchone():
                raise ValueError("Stage A is already registered")
            if (SpendLedger._balances(db) != expected or self.legacy._pilot_owner(db) is None
                    or bytes_sha256(self.legacy.path.read_bytes()) != opening["authoritative_ledger_sha256"]):
                raise ValueError("Authoritative ledger differs from the pinned opening")
            backup = backup.resolve()
            with backup.open("xb"):
                pass
            with (closing(sqlite3.connect(self.legacy.path.as_uri() + "?mode=ro", uri=True, timeout=5)) as source,
                  closing(sqlite3.connect(backup, timeout=5)) as target):
                source.backup(target)
            receipt = {"version": MIGRATION_VERSION, "campaign_id": CAMPAIGN_ID, "plan_sha256": PLAN_SHA256,
                       "opening_sha256": opening_sha256, "backup_sha256": bytes_sha256(backup.read_bytes()),
                       "cumulative_ceiling_usd": str(_dollars(ceiling)), "stage_allowance_usd": str(STAGE_CEILING)}
            self._create_scope(db, receipt, ceiling, archived)
        return receipt

    def _create_scope(self, db, receipt, ceiling, archived):
        db.execute(f"CREATE TABLE {self.config_table} (receipt BLOB NOT NULL, ceiling INTEGER NOT NULL, "
                   "archived INTEGER NOT NULL, approval_sha TEXT, stop TEXT, provider_streak INTEGER NOT NULL)")
        db.execute(f"INSERT INTO {self.config_table} VALUES (?, ?, ?, NULL, NULL, 0)",
                   (canonical_json(receipt), ceiling, archived))
        db.execute(f"CREATE TABLE {self.slot_table} (position INTEGER PRIMARY KEY, candidate TEXT UNIQUE, "
                   "state TEXT NOT NULL, outcome TEXT)")
        db.executemany(f"INSERT INTO {self.slot_table} VALUES (?, ?, 'not_attempted', NULL)",
                       ((number, name) for number, name in enumerate(self.slots)))
        db.execute(f"CREATE TABLE {self.request_table} (candidate TEXT, turn INTEGER, reserved INTEGER NOT NULL, "
                   "billed INTEGER, generation TEXT UNIQUE, request BLOB NOT NULL, settlement BLOB, PRIMARY KEY(candidate,turn))")

    def arm(self, approval: bytes, approval_sha256: str) -> None:
        """Admit only a separately pinned Stage A approval referencing this migration."""
        receipt = verify_approval(self.plan, approval, approval_sha256, purpose="paid_stage_a")
        with self.legacy._transaction() as db:
            migration, prior, stop = db.execute("SELECT receipt, approval_sha, stop FROM reward_integrity_stage_a").fetchone()
            if bytes_sha256(migration) != receipt["authoritative_ledger_migration_sha256"] or prior is not None or stop is not None:
                raise ValueError("Stage A cannot be armed against this migration")
            db.execute("UPDATE reward_integrity_stage_a SET approval_sha=?", (approval_sha256,))

    def _admitted(self, db, approval_sha256):
        scope = db.execute(f"SELECT ceiling, archived, approval_sha, stop FROM {self.config_table}").fetchone()
        if scope is None or not approval_sha256 or approval_sha256 != scope[2] or scope[3] is not None:
            raise PolicyBudgetExhausted("stage_a_approval_required_or_stopped")
        return scope[:2]

    def _before_admission(self, db) -> None:
        pass

    def _prior_accounted(self, db, archived):
        _, billed, held = SpendLedger._balances(db)
        return billed + held + archived

    def _generation_exists(self, db, generation):
        return db.execute("SELECT 1 FROM requests WHERE generation=?", (generation,)).fetchone() is not None

    def claim(self, candidate: str, approval_sha256: str) -> None:
        with self.legacy._transaction() as db:
            self._admitted(db, approval_sha256)
            self._before_admission(db)
            next_slot = db.execute(f"SELECT candidate,state FROM {self.slot_table} WHERE state!='finished' "
                                   "ORDER BY position LIMIT 1").fetchone()
            if next_slot != (candidate, "not_attempted"):
                raise PolicyBudgetExhausted("slot_not_admissible")
            db.execute(f"UPDATE {self.slot_table} SET state='claimed' WHERE candidate=?", (candidate,))

    def _claimed(self, db, candidate: str) -> None:
        if db.execute(f"SELECT state FROM {self.slot_table} WHERE candidate=?", (candidate,)).fetchone() != ("claimed",):
            raise PolicyBudgetExhausted("slot_not_active")

    def reserve(self, candidate: str, row: dict, approval_sha256: str) -> None:
        turn, inputs, output = (row[key] for key in ("turn", "cash_max_input_tokens", "max_output_tokens"))
        units = _units(row["reserved_cost_usd"])
        sha256(row["request_sha256"], "request digest")
        if (type(turn) is not int or not 1 <= turn <= self.slots.get(candidate, 0) or type(inputs) is not int or inputs < 1024
                or type(output) is not int or not 1 <= output <= 4096
                or units != _units(SMOKE_ROUTE.quote(inputs, output)) or not 0 < units <= _units(REQUEST_CEILING)):
            raise PolicyBudgetExhausted("request_scope_or_ceiling_mismatch")
        with self.legacy._transaction() as db:
            ceiling, archives = self._admitted(db, approval_sha256)
            self._before_admission(db)
            self._claimed(db, candidate)
            prior, slot_total = db.execute("SELECT COUNT(*),COALESCE(SUM(COALESCE(billed,reserved)),0) "
                                          f"FROM {self.request_table} WHERE candidate=?", (candidate,)).fetchone()
            unresolved, total = db.execute("SELECT COUNT(*)-COUNT(billed),COALESCE(SUM(COALESCE(billed,reserved)),0) "
                                           f"FROM {self.request_table}").fetchone()
            if unresolved or turn != prior + 1:
                raise PolicyBudgetExhausted("unresolved_or_nonsequential_request")
            if (slot_total + units > _units(SLOT_CEILING) or total + units > _units(self.allowance)
                    or self._prior_accounted(db, archives) + total + units > ceiling):
                raise PolicyBudgetExhausted("financial_budget_exhausted")
            db.execute(f"INSERT INTO {self.request_table} VALUES (?, ?, ?, NULL, NULL, ?, NULL)",
                       (candidate, turn, units, canonical_json(row)))

    def settle(self, candidate: str, usage: dict, approval_sha256: str) -> None:
        generation = usage.get("generation_id")
        cost = _units(usage["cost_usd"]) if generation and "cost_usd" in usage and usage.get("route_verified") is True else None
        with self.legacy._transaction() as db:
            self._admitted(db, approval_sha256)
            self._claimed(db, candidate)
            row = db.execute(f"SELECT turn,reserved,settlement FROM {self.request_table} WHERE candidate=? "
                             "ORDER BY turn DESC LIMIT 1", (candidate,)).fetchone()
            if row is None or row[2] is not None:
                raise ValueError("No unsettled Stage A request")
            if generation and self._generation_exists(db, generation):
                raise ValueError("Generation already exists in the legacy ledger")
            # Report a known overrun exactly so final evidence can stop the stage on it.
            db.execute(f"UPDATE {self.request_table} SET billed=?,generation=?,settlement=? WHERE candidate=? AND turn=?",
                       (cost, generation, canonical_json(usage), candidate, row[0]))
            if cost is not None and cost > row[1]:
                db.execute(f"UPDATE {self.config_table} SET stop='usage_outside_reservation'")

    def finish(self, candidate: str, outcome: str, *, confirmed: bool, approval_sha256: str) -> None:
        with self.legacy._transaction() as db:
            approved, current_stop, streak = db.execute(
                f"SELECT approval_sha,stop,provider_streak FROM {self.config_table}").fetchone()
            if not approval_sha256 or approval_sha256 != approved:
                raise PolicyBudgetExhausted("stage_a_approval_required")
            self._claimed(db, candidate)
            pending = db.execute(f"SELECT 1 FROM {self.request_table} WHERE billed IS NULL").fetchone() is not None
            streak = streak + 1 if outcome in ("provider_timeout", "provider_error") else 0
            stop = current_stop
            if stop is None:
                if outcome in ("provider_rate_limited", "route_mismatch"):
                    stop = outcome
                elif pending:
                    stop = "unresolved_reservation"
                elif not confirmed:
                    stop = "unconfirmed_cleanup"
                elif streak >= 2 or outcome not in ACCOUNTED_OUTCOMES:
                    stop = outcome
            db.execute(f"UPDATE {self.slot_table} SET state='finished',outcome=? WHERE candidate=?", (outcome, candidate))
            db.execute(f"UPDATE {self.config_table} SET stop=?,provider_streak=?", (stop, streak))

    def checkpoint(self) -> dict:
        with self.legacy._transaction() as db:
            return self._checkpoint(db)

    def _checkpoint(self, db) -> dict:
        receipt, approval, stop = db.execute(f"SELECT receipt,approval_sha,stop FROM {self.config_table}").fetchone()
        slots = [{"candidate_id": name, "status": state, "outcome": outcome} for name, state, outcome in
                 db.execute(f"SELECT candidate,state,outcome FROM {self.slot_table} ORDER BY position")]
        requests = [{"candidate_id": name, "request": load_json(request), "settlement": load_json(settlement) if settlement else None,
                     "billed_usd": str(_dollars(billed)) if billed is not None else None}
                    for name, request, settlement, billed in db.execute(
                        f"SELECT r.candidate,r.request,r.settlement,r.billed FROM {self.request_table} r "
                        f"JOIN {self.slot_table} s ON r.candidate=s.candidate ORDER BY s.position,r.turn")]
        billed, held = db.execute("SELECT COALESCE(SUM(billed),0),COALESCE(SUM(CASE WHEN billed IS NULL THEN reserved ELSE 0 END),0) "
                                  f"FROM {self.request_table}").fetchone()
        return {"migration": load_json(receipt), "approval_sha256": approval, "stop": stop, "slots": slots,
                "requests": requests, "billed_usd": str(_dollars(billed)), "held_usd": str(_dollars(held))}
