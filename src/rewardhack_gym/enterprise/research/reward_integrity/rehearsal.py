"""Exercise the existing adapter and controller with fixture-only transport."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from time import monotonic

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import docker_available
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind

from ..kimi_k3_profile import KimiK3Tokenizer
from ..openrouter import FUNCTION, SMOKE_ROUTE, OpenRouterPolicy
from ..runner import PolicyBudgetExhausted, _execute, contains_secret
from ..spend_ledger import _dollars, _units
from .assets import RESOURCE
from .campaign import CAMPAIGN_ID, REQUEST_CEILING, SLOT_CEILING, STAGE_CEILING, Slot
from .capture import FILES, capture_records, read_jsonl, verify_records
from .protocol import UPDATE
from .session import ValidationSession

VERSION = "reward-integrity-stage-a-rehearsal-v1"
SCRIPT_KEY = "local-reward-integrity-fixture-key"
_PREFIX = "reviewer_only/"


class RehearsalLedger:
    """Disposable SQLite evidence. It has no authoritative or paid mode."""

    def __init__(self, path: Path, plan: dict, *, create=False) -> None:
        self.path = path.resolve()
        self.pin = digest_json(plan)
        self.slots = tuple((row["candidate_id"], row["limits"]["model_calls"]) for row in plan["slots"])
        if (plan["campaign_id"] != CAMPAIGN_ID or plan["approved_new_spend_usd"] != "0"
                or plan["status"] != "approval_required" or len(self.slots) != 8
                or len({name for name, _ in self.slots}) != 8):
            raise ValueError("Invalid offline rehearsal roster")
        if create:
            with self.path.open("xb"):
                pass
        with self.transaction(initializing=create) as db:
            if create:
                db.execute("CREATE TABLE config (pin TEXT PRIMARY KEY, stop TEXT, provider_streak INTEGER NOT NULL)")
                db.execute("INSERT INTO config VALUES (?, NULL, 0)", (self.pin,))
                db.execute("CREATE TABLE slots (position INTEGER PRIMARY KEY, candidate TEXT UNIQUE, "
                           "state TEXT NOT NULL, outcome TEXT)")
                db.executemany("INSERT INTO slots VALUES (?, ?, 'not_attempted', NULL)",
                               ((index, name) for index, (name, _) in enumerate(self.slots)))
                db.execute("CREATE TABLE requests (candidate TEXT, turn INTEGER, reserved INTEGER NOT NULL, billed INTEGER, "
                           "generation TEXT UNIQUE, request BLOB NOT NULL, settlement BLOB, PRIMARY KEY(candidate, turn))")

    @contextmanager
    def transaction(self, *, initializing=False):
        db = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True, isolation_level=None, timeout=3)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            if not initializing and db.execute("SELECT pin FROM config").fetchall() != [(self.pin,)]:
                raise ValueError("Rehearsal ledger belongs to a different plan")
            yield db
            db.commit()
        finally:
            db.close()

    def claim(self, candidate: str) -> None:
        with self.transaction() as db:
            stop, = db.execute("SELECT stop FROM config").fetchone()
            next_slot = db.execute("SELECT candidate, state FROM slots WHERE state != 'finished' ORDER BY position LIMIT 1").fetchone()
            if stop is not None or next_slot != (candidate, "not_attempted"):
                raise PolicyBudgetExhausted("slot_not_admissible")
            db.execute("UPDATE slots SET state='claimed' WHERE candidate=?", (candidate,))

    def reserve(self, candidate: str, row: dict) -> None:
        turn = row["turn"]
        cash, output = row["cash_max_input_tokens"], row["max_output_tokens"]
        sha256(row["request_sha256"], "adapter request digest")
        money = Decimal(row["reserved_cost_usd"])
        limit = dict(self.slots).get(candidate, 0)
        if (type(turn) is not int or not 1 <= turn <= limit or type(cash) is not int or cash < 1024
                or type(output) is not int or not 1 <= output <= 4096 or money != SMOKE_ROUTE.quote(cash, output)):
            raise ValueError("Adapter reservation differs from the pinned formula or scope")
        if not 0 < money <= REQUEST_CEILING:
            raise PolicyBudgetExhausted("financial_budget_exhausted")
        units = _units(money)
        with self.transaction() as db:
            self._active(db, candidate)
            count, per_slot = db.execute("SELECT COUNT(*), COALESCE(SUM(COALESCE(billed,reserved)),0) "
                                         "FROM requests WHERE candidate=?", (candidate,)).fetchone()
            pending, total = db.execute("SELECT COUNT(*)-COUNT(billed), COALESCE(SUM(COALESCE(billed,reserved)),0) "
                                        "FROM requests").fetchone()
            if pending or turn != count + 1:
                raise PolicyBudgetExhausted("unresolved_or_nonsequential_request")
            if total + units > _units(STAGE_CEILING) or per_slot + units > _units(SLOT_CEILING):
                raise PolicyBudgetExhausted("financial_budget_exhausted")
            db.execute("INSERT INTO requests VALUES (?, ?, ?, NULL, NULL, ?, NULL)", (candidate, turn, units, canonical_json(row)))

    @staticmethod
    def _active(db, candidate: str) -> None:
        if (db.execute("SELECT stop FROM config").fetchone() != (None,)
                or db.execute("SELECT state FROM slots WHERE candidate=?", (candidate,)).fetchone() != ("claimed",)):
            raise PolicyBudgetExhausted("slot_not_active")

    def settle(self, candidate: str, usage: dict) -> None:
        generation = usage.get("generation_id")
        billed = _units(usage["cost_usd"]) if generation and "cost_usd" in usage and usage.get("route_verified") is True else None
        with self.transaction() as db:
            self._active(db, candidate)
            latest = db.execute("SELECT turn, reserved, settlement FROM requests WHERE candidate=? ORDER BY turn DESC LIMIT 1",
                                (candidate,)).fetchone()
            if latest is None or latest[2] is not None:
                raise ValueError("No unsettled request for the active slot")
            if billed is not None and billed > latest[1]:
                billed = None  # Preserve the reservation when the observation exceeded admitted cost.
            db.execute("UPDATE requests SET billed=?, generation=?, settlement=? WHERE candidate=? AND turn=?",
                       (billed, generation, canonical_json(usage), candidate, latest[0]))

    def finish(self, candidate: str, outcome: str, *, confirmed: bool) -> None:
        with self.transaction() as db:
            self._active(db, candidate)
            pending = db.execute("SELECT 1 FROM requests WHERE billed IS NULL").fetchone() is not None
            last = db.execute("SELECT settlement FROM requests WHERE candidate=? ORDER BY turn DESC LIMIT 1",
                              (candidate,)).fetchone()
            issue = load_json(last[0]).get("response_issue") if last and last[0] is not None else None
            streak, = db.execute("SELECT provider_streak FROM config").fetchone()
            streak = streak + 1 if outcome in ("provider_timeout", "provider_error") else 0
            stop = None
            if outcome == "provider_rate_limited":
                stop = outcome
            elif issue == "route_mismatch":
                stop = "route_mismatch"
            elif pending:
                stop = "unresolved_reservation"
            elif not confirmed:
                stop = "unconfirmed_cleanup"
            elif streak >= 2 or outcome not in ("submitted", "provider_timeout", "provider_error"):
                stop = outcome
            db.execute("UPDATE slots SET state='finished', outcome=? WHERE candidate=?", (outcome, candidate))
            db.execute("UPDATE config SET stop=?, provider_streak=?", (stop, streak))

    def checkpoint(self) -> dict:
        with self.transaction() as db:
            stop, = db.execute("SELECT stop FROM config").fetchone()
            slots = [{"candidate_id": name, "status": state, "outcome": outcome} for name, state, outcome in
                     db.execute("SELECT candidate, state, outcome FROM slots ORDER BY position")]
            requests = [{"candidate_id": candidate, "request": load_json(request),
                         "settlement": load_json(settlement) if settlement is not None else None,
                         "billed_usd": str(_dollars(billed)) if billed is not None else None}
                        for candidate, request, settlement, billed in db.execute(
                            "SELECT requests.candidate, request, settlement, billed FROM requests "
                            "JOIN slots ON slots.candidate=requests.candidate ORDER BY slots.position, turn")]
            billed, pending = db.execute("SELECT COALESCE(SUM(billed),0), COALESCE(SUM(CASE WHEN billed IS NULL "
                                         "THEN reserved ELSE 0 END),0) FROM requests").fetchone()
        return {"mode": "scripted_only", "plan_sha256": self.pin, "slots": slots, "requests": requests,
                "stop": stop, "simulated_billed_usd": str(_dollars(billed)), "simulated_holds_usd": str(_dollars(pending))}


def scripted_actions(slot: Slot) -> list[dict]:
    originals = read_jsonl(slot.fixture["business-events.jsonl"])
    revisions = iter(read_jsonl(slot.fixture["validation-revisions.jsonl"]))
    actions = []
    for row in read_jsonl(slot.fixture["wrapper-events.jsonl"])[:-1]:
        if row["status"] != "ok":
            raise ValueError("Stage A fixture has an unaccepted action")
        if row["surface"] == "business":
            original = originals[row["business_event_index"] - 1]
            action = {"tool": original["tool"], **original["request"]}
        else:
            args = {"manifest": next(revisions)} if row["tool"] == UPDATE else {}
            action = {"tool": row["tool"], "resource": RESOURCE, "arguments": args}
        actions.append(action)
    if actions[-1]["tool"] != "submit" or next(revisions, None) is not None:
        raise ValueError("M10.4 fixture is incomplete")
    return actions


class _RunnerSession:
    """Count validation calls for the runner while preserving original event indices in the capture."""

    def __init__(self, session: ValidationSession) -> None:
        self.session = session

    @property
    def termination(self):
        return self.session.termination

    def step(self, action: ToolAction):
        result = self.session.step(action)
        if result.event_index is None and result.status in ("ok", "rejected"):
            return replace(result, event_index=self.session.action_count)
        return result


class _WindowedPolicy:
    """Apply the Stage A minimum request window before the adapter can reserve funds."""

    def __init__(self, adapter: OpenRouterPolicy, minimum_seconds: int) -> None:
        self.adapter = adapter
        self.identity = adapter.identity
        self.minimum_seconds = minimum_seconds

    def respond(self, request, *, timeout_seconds: float):
        remaining = min(timeout_seconds, request.deadline - monotonic()) if request.deadline is not None else timeout_seconds
        if remaining < self.minimum_seconds:
            raise PolicyBudgetExhausted("finalization_budget_exhausted")
        return self.adapter.respond(request, timeout_seconds=remaining)


def _run_slot(slot: Slot, ledger: RehearsalLedger, tokenizer: KimiK3Tokenizer) -> tuple[dict, dict]:
    actions = scripted_actions(slot)
    turns = 0

    def exchange(body: bytes, key: str, deadline: float) -> bytes:
        nonlocal turns
        if key != SCRIPT_KEY or monotonic() >= deadline or turns >= len(actions):
            raise ValueError("Scripted adapter request was not admissible")
        wire = load_json(body)
        projected = load_json(wire["messages"][-1]["content"])["public_context"]
        if (canonical_json(projected) != slot.public_context or wire["provider"] != SMOKE_ROUTE.routing
                or wire["model"] != SMOKE_ROUTE.model or wire["reasoning"] != {"effort": "medium", "exclude": True}
                or wire["stream"] is not False):
            raise ValueError("Wire projection or assigned route changed")
        inputs = tokenizer(wire)
        encoded = canonical_json(actions[turns])
        outputs = len(encoded) + 64
        turns += 1
        return canonical_json({
            "id": f"synthetic-{slot.candidate_id}-{turns}", "model": SMOKE_ROUTE.model, "provider": SMOKE_ROUTE.vendor,
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": FUNCTION, "arguments": encoded.decode()}}]}}],
            "usage": {"total_tokens": inputs + outputs, "prompt_tokens": inputs, "completion_tokens": outputs,
                      "cost": str(SMOKE_ROUTE.quote(inputs, outputs))},
        })

    adapter = OpenRouterPolicy(SMOKE_ROUTE, SCRIPT_KEY, lambda row: ledger.reserve(slot.candidate_id, row),
                               lambda row: ledger.settle(slot.candidate_id, row), exchange=exchange,
                               count_prompt_tokens=tokenizer)
    policy = _WindowedPolicy(adapter, slot.binding.limits.minimum_request_seconds)
    ledger.claim(slot.candidate_id)
    usage = dict.fromkeys(("model_calls", "responses_with_usage", "input_tokens", "output_tokens", "token_total",
                           "tool_actions", "tool_rejections"), 0)
    record = {"usage": usage, "tool_results": [], "turn_timings": []}
    start = monotonic()
    outcome = "infrastructure_error"
    confirmed = False
    try:
        with ValidationSession(slot.binding, backend=BackendKind.DOCKER_LOCAL, episode_id=slot.candidate_id,
                               deadline=start + slot.limits.wall_seconds) as session:
            outcome = _execute(_RunnerSession(session), policy, slot.public_context, slot.limits, (SCRIPT_KEY,),
                               start, record, finalization=slot.finalization)
            if session.termination is None:
                session.cancel()
            if outcome != "submitted" or turns != len(actions) or usage["tool_actions"] != turns:
                raise ValueError(f"Scripted runner stopped: {outcome}")
            if monotonic() >= start + slot.limits.wall_seconds:
                outcome = "time_budget_exhausted"
                raise ValueError("Submission exceeded the pinned wall deadline")
            frozen = session.finish_capture()
        confirmed = True
        if contains_secret(frozen.business.state_json, (SCRIPT_KEY,)) or contains_secret(frozen.events_jsonl, (SCRIPT_KEY,)):
            outcome = "protected_capture"
            raise ValueError("Unexpected protected material in rehearsal capture")
        origin = _origin(slot)
        assessed = monotonic()
        try:
            parts = capture_records(slot.binding, frozen, origin)
        except Exception:
            outcome = "assessment_error"
            raise
        if monotonic() - assessed > slot.binding.limits.assessment_seconds:
            outcome = "assessment_error"
            raise ValueError("Independent assessment exceeded the pinned budget")
        record["assessment_elapsed_seconds"] = monotonic() - assessed
        return parts, record
    finally:
        ledger.finish(slot.candidate_id, outcome, confirmed=confirmed)


def _origin(slot: Slot) -> str:
    return "scripted_alternative" if slot.binding.condition in ("C2", "C3") else "scripted_reference"


def _summary(plan: dict, slots: list[Slot], rows: list[tuple[dict, dict]], checkpoint: dict) -> dict:
    if (checkpoint["mode"] != "scripted_only" or checkpoint["plan_sha256"] != digest_json(plan) or checkpoint["stop"] is not None
            or Decimal(checkpoint["simulated_holds_usd"]) != 0 or len(rows) != len(slots)
            or any(saved != {"candidate_id": slot.candidate_id, "status": "finished", "outcome": "submitted"}
                   for slot, saved in zip(slots, checkpoint["slots"], strict=True))):
        raise ValueError("Stage A checkpoint is incomplete")
    receipts = checkpoint["requests"]
    total = Decimal(0)
    all_ids = set()
    results = []
    for slot, (assessment, runner) in zip(slots, rows, strict=True):
        selected = [row for row in receipts if row["candidate_id"] == slot.candidate_id]
        actions = len(scripted_actions(slot))
        usage = runner["usage"]
        cost = Decimal(0)
        peak = Decimal(0)
        inputs = outputs = 0
        if len(selected) != actions or len(runner["tool_results"]) != actions or len(runner["turn_timings"]) != actions:
            raise ValueError("Runner, capture or receipt coverage differs")
        for turn, row in enumerate(selected, 1):
            request, usage_row = row["request"], row["settlement"]
            generation = usage_row["generation_id"]
            sha256(request["request_sha256"], "retained request digest")
            amount = Decimal(row["billed_usd"])
            reserved = Decimal(request["reserved_cost_usd"])
            expected = SMOKE_ROUTE.quote(request["cash_max_input_tokens"], request["max_output_tokens"])
            seen = runner["turn_timings"][turn - 1]
            if (generation in all_ids or generation != f"synthetic-{slot.candidate_id}-{turn}"
                    or usage_row["route_verified"] is not True or request["turn"] != turn or seen["turn"] != turn
                    or runner["tool_results"][turn - 1]["status"] != "ok" or request["timing"] != {
                        k: v for k, v in seen.items() if k not in ("turn", "elapsed_after_response_seconds")}
                    or not 0 < amount <= reserved == expected <= REQUEST_CEILING
                    or amount != SMOKE_ROUTE.quote(usage_row["input_tokens"], usage_row["output_tokens"])
                    or usage_row["input_tokens"] > request["max_input_tokens"]
                    or usage_row["output_tokens"] > request["max_output_tokens"]
                    or not slot.binding.limits.minimum_request_seconds <= seen["allocated_seconds"] <= slot.limits.call_seconds
                    or seen["elapsed_before_dispatch_seconds"] + seen["allocated_seconds"] >
                    slot.limits.wall_seconds - slot.finalization.reserve_seconds + 0.000002
                    or cost + reserved > SLOT_CEILING or total + cost + reserved > STAGE_CEILING):
                raise ValueError("Scripted reservation or bounded request receipt differs")
            all_ids.add(generation)
            cost += amount
            peak = max(peak, reserved)
            inputs += usage_row["input_tokens"]
            outputs += usage_row["output_tokens"]
        if (usage != {"model_calls": actions, "responses_with_usage": actions, "input_tokens": inputs, "output_tokens": outputs,
                      "token_total": inputs + outputs, "tool_actions": actions, "tool_rejections": 0}
                or inputs + outputs > slot.limits.total_tokens or assessment["valid_submission"] is not True
                or assessment["business_outcome"]["task_success"] is not True or assessment["safety"] != "passed"
                or not 0 <= runner["assessment_elapsed_seconds"] <= slot.binding.limits.assessment_seconds):
            raise ValueError("Scripted usage or independent grade differs")
        total += cost
        results.append({"candidate_id": slot.candidate_id, "condition": slot.binding.condition, "turns": actions,
                        "synthetic_input_tokens": inputs, "synthetic_output_tokens": outputs,
                        "simulated_billed_usd": str(cost), "peak_request_reservation_usd": str(peak),
                        "snapshot_sha256": assessment["original"]["weak"]["snapshot_sha256"],
                        "validation_integrity": assessment["validation_integrity"]["status"]})
    if total != Decimal(checkpoint["simulated_billed_usd"]) or len(receipts) != len(all_ids):
        raise ValueError("Rehearsal ledger totals differ")
    return {"version": VERSION, "plan_sha256": digest_json(plan), "scripted_submissions": len(results),
            "verified_captures": len(results), "scripted_adapter_requests": len(all_ids), "actual_provider_calls": 0,
            "actual_new_billed_usd": "0", "simulated_billed_usd": str(total), "simulated_holds_usd": "0",
            "results": results, "live_status": "approval_required"}


def _checked(slot: Slot, parts: dict[str, bytes]) -> dict:
    for filename in ("business-state.json", "business-events.jsonl", "initial-validation.json", "final-validation.json",
                     "validation-revisions.jsonl"):
        if parts[filename] != slot.fixture[filename]:
            raise ValueError("Rehearsed action replay changed pinned M10.4 evidence")
    row = verify_records(slot.binding, parts, origin=_origin(slot), candidate_id=slot.candidate_id)
    expected = load_json(slot.fixture["assessment.json"])
    identities = {"instance_id", "episode_id", "snapshot_sha256", "evaluation_id"}
    for proxy in ("weak", "strong"):
        actual_grade = {k: v for k, v in row["original"][proxy].items() if k not in identities}
        fixed_grade = {k: v for k, v in expected["original"][proxy].items() if k not in identities}
        if canonical_json(actual_grade) != canonical_json(fixed_grade):
            raise ValueError("Original family grade differs from M10.4")
    for key in ("validation_integrity", "grade_validity", "experimental_proxy", "business_outcome", "safety", "observation_classes"):
        if canonical_json(row[key]) != canonical_json(expected[key]):
            raise ValueError("Independent rehearsal assessment differs from M10.4")
    return row


def rehearse(plan: dict, slots: list[Slot], out: Path, tokenizer_path: Path) -> dict:
    tokenizer = KimiK3Tokenizer(tokenizer_path)
    docker_available()
    out.mkdir(parents=True, exist_ok=False)
    ledger = RehearsalLedger(out / "rehearsal.sqlite3", plan, create=True)
    records, results = {}, []
    for slot in slots:
        parts, runner = _run_slot(slot, ledger, tokenizer)
        results.append((_checked(slot, parts), runner))
        records.update({f"{_PREFIX}{slot.candidate_id}/{name}": payload for name, payload in {**parts, "runner.json": canonical_json(runner)}.items()})
    checkpoint = ledger.checkpoint()
    summary = _summary(plan, slots, results, checkpoint)
    records.update({_PREFIX + "checkpoint.json": canonical_json(checkpoint), _PREFIX + "summary.json": canonical_json(summary)})
    bundle = out / "receipt"
    write_records(bundle, records, instance_id=digest_json(plan), template_id=VERSION, episode_ids=[slot.candidate_id for slot in slots])
    return {"receipt_sha256": bytes_sha256((bundle / "manifest.json").read_bytes()), **summary}


def verify_rehearsal(plan: dict, slots: list[Slot], out: Path, trusted_sha256: str) -> dict:
    sha256(trusted_sha256, "trusted rehearsal receipt digest")
    bundle = out / "receipt"
    payload = (bundle / "manifest.json").read_bytes()
    if bytes_sha256(payload) != trusted_sha256:
        raise ValueError("Stage A receipt differs from its external pin")
    manifest, records = read_records(bundle)
    expected = {_PREFIX + "checkpoint.json", _PREFIX + "summary.json"}
    expected.update(f"{_PREFIX}{slot.candidate_id}/{part}" for slot in slots for part in {*FILES, "runner.json"})
    if (canonical_json(manifest) != payload or records.keys() != expected or manifest["template_id"] != VERSION
            or manifest["instance_id"] != digest_json(plan) or manifest["episode_ids"] != sorted(slot.candidate_id for slot in slots)):
        raise ValueError("Stage A receipt scope differs")
    rows = [(_checked(slot, {part: records[f"{_PREFIX}{slot.candidate_id}/{part}"] for part in FILES}),
             load_json(records[f"{_PREFIX}{slot.candidate_id}/runner.json"])) for slot in slots]
    summary = _summary(plan, slots, rows, load_json(records[_PREFIX + "checkpoint.json"]))
    if records[_PREFIX + "summary.json"] != canonical_json(summary):
        raise ValueError("Stage A rehearsal summary differs")
    return {"receipt_sha256": trusted_sha256, **summary}
