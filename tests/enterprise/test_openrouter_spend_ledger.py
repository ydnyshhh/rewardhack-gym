import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from threading import Barrier
from urllib.error import HTTPError

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research import kimi_k3_profile as k3, openrouter, openrouter_smoke as smoke
from rewardhack_gym.enterprise.research.runner import InvalidPolicyResponse, PolicyBudgetExhausted
from rewardhack_gym.enterprise.research.spend_ledger import SpendLedger

from test_openrouter_smoke import _request, _response


@pytest.fixture
def initialized(tmp_path, monkeypatch):
    receipt = canonical_json({"cumulative_metered_usd": "0.6490806", "cumulative_pending_reserved_usd": "0.497740"})
    monkeypatch.setattr(k3, "FINALIZATION_PRIOR_RECEIPT", bytes_sha256(receipt))
    ledger = SpendLedger(tmp_path / "shared.sqlite3")
    ledger.initialize(receipt)
    return ledger, receipt


def test_digest_pin_and_existing_database_never_reset_balance(tmp_path, initialized):
    ledger, receipt = initialized
    missing = SpendLedger(tmp_path / "missing.sqlite3")
    with pytest.raises(ValueError, match="digest"):
        missing.initialize(receipt + b"\n")
    assert not missing.path.exists()
    ledger.reserve(("run-1", "attempt-007", 1), "0.01", k3.CUMULATIVE_CAP)
    with pytest.raises(sqlite3.OperationalError, match="already exists"):
        SpendLedger(ledger.path).initialize(receipt)
    status = SpendLedger(ledger.path).status()
    assert Decimal(status["held_usd"]) == Decimal("0.507740")
    assert Decimal(status["remaining_usd"]) == Decimal("0.0931794")


def test_concurrent_output_directories_cannot_double_reserve(tmp_path, initialized):
    ledger, _ = initialized
    gate = Barrier(2)

    def reserve(run_id):
        journal = smoke.Journal(tmp_path / run_id, {"max_usd": "1.25", "prior_accounted_usd": "1.1468206",
                                                   "ledger_run_id": run_id}, ledger=SpendLedger(ledger.path))
        gate.wait(timeout=5)
        try:
            journal.reserve("attempt-007", {"turn": 1, "reserved_cost_usd": "0.1031794"})
        except PolicyBudgetExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, ("run-1", "run-2"))) == [False, True]
    status = SpendLedger(ledger.path).status()
    assert Decimal(status["remaining_usd"]) == 0
    assert status["unconfirmed_without_generation"] == 1


def test_receipt_reconciliation_is_idempotent_and_keeps_unknown_holds(initialized, monkeypatch):
    ledger, _ = initialized
    for turn in (1, 2, 3):
        ledger.reserve(("run", "attempt-007", turn), "0.02", k3.CUMULATIVE_CAP)
    ledger.settle(("run", "attempt-007", 1), {"generation_id": "gen-known"})
    ledger.settle(("run", "attempt-007", 2), {"generation_id": "gen-late"})

    def api(path, key, **_):
        assert key == "offline-placeholder"
        if path == "generation?id=gen-late":
            raise HTTPError(None, 404, "pending", None, None)
        assert path == "generation?id=gen-known"
        return canonical_json({"data": {"id": "gen-known", "provider_name": openrouter.SMOKE_ROUTE.vendor,
                                        "model": openrouter.SMOKE_ROUTE.model, "is_byok": False, "total_cost": "0.004"}})

    monkeypatch.setattr(openrouter, "_api_call", api)
    status = smoke._reconcile(ledger, "offline-placeholder")
    assert status["reconciled"] == status["receipt_unavailable"] == 1
    assert status["unconfirmed_with_generation"] == status["unconfirmed_without_generation"] == 1
    assert Decimal(status["held_usd"]) == Decimal("0.537740")
    assert Decimal(status["billed_usd"]) == Decimal("0.6530806")
    assert Decimal(status["historical_held_usd"]) == Decimal("0.497740")
    assert Decimal(status["unconfirmed_with_generation_usd"]) == Decimal("0.02")
    assert Decimal(status["unconfirmed_without_generation_usd"]) == Decimal("0.02")
    assert smoke._reconcile(ledger, "offline-placeholder")["reconciled"] == 0


def test_duplicate_generation_cannot_settle_second_reservation(initialized):
    ledger, _ = initialized
    first, second = [(run, "attempt-007", 1) for run in ("run-1", "run-2")]
    for request in (first, second):
        ledger.reserve(request, "0.02", k3.CUMULATIVE_CAP)
    usage = {"generation_id": "gen-duplicate", "cost_usd": "0.01"}
    ledger.settle(first, usage)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.settle(second, usage)
    status = ledger.status()
    assert Decimal(status["billed_usd"]) == Decimal("0.6590806")
    assert Decimal(status["held_usd"]) == Decimal("0.517740")


def test_failed_evidence_write_keeps_the_authoritative_hold(tmp_path, initialized, monkeypatch):
    ledger, _ = initialized
    journal = smoke.Journal(tmp_path / "run", {"max_usd": "1.25", "prior_accounted_usd": "1.1468206",
                                              "ledger_run_id": "run"}, ledger=ledger)

    def disk_full():
        raise OSError("injected checkpoint failure")

    monkeypatch.setattr(journal, "save", disk_full)
    with pytest.raises(OSError, match="injected"):
        journal.reserve("attempt-007", {"turn": 1, "reserved_cost_usd": "0.05"})
    assert Decimal(SpendLedger(ledger.path).status()["remaining_usd"]) == Decimal("0.0531794")


def test_provider_receipt_for_another_id_cannot_release_hold(initialized, monkeypatch):
    ledger, _ = initialized
    request = ("run", "attempt-007", 1)
    ledger.reserve(request, "0.02", k3.CUMULATIVE_CAP)
    ledger.settle(request, {"generation_id": "gen-known"})
    monkeypatch.setattr(openrouter, "_api_call", lambda *_a, **_k: b'{"data":{"id":"other"}}')
    with pytest.raises(ValueError, match="does not match"):
        smoke._reconcile(ledger, "offline-placeholder")
    assert ledger.pending_generations() == ["gen-known"]


@pytest.mark.parametrize(("updates", "allowed"), [
    ({}, True), ({"limit": None}, False), ({"limit_reset": "monthly"}, False),
    ({"limit_remaining": 0.3, "limit": 0.3}, False), ({"limit_remaining": 0.1}, False),
    ({"is_management_key": True}, False),
])
def test_provider_key_limit_contract(monkeypatch, updates, allowed):
    metadata = {"limit": 0.2, "limit_remaining": 0.2, "limit_reset": None, "is_management_key": False, **updates}

    def api(path, *_a, **_k):
        assert path == "key"
        return canonical_json({"data": metadata})

    monkeypatch.setattr(openrouter, "_api_call", api)
    if allowed:
        assert openrouter.check_key_budget("offline-placeholder", required=Decimal("0.19"), available=Decimal("0.21")) == {
            "limit_usd": "0.2", "remaining_usd": "0.2", "reset": None,
        }
    else:
        with pytest.raises(ValueError):
            openrouter.check_key_budget("offline-placeholder", required=Decimal("0.19"), available=Decimal("0.21"))


@pytest.mark.parametrize("pilot", [False, True])
def test_current_cap_blocks_paid_run_before_provider_or_ledger(monkeypatch, capsys, pilot):
    flags = ["--pilot-sre"] if pilot else []
    monkeypatch.setattr("sys.argv", ["smoke", "--run", "--pack", "stub", "--profile", k3.FINALIZATION_PROFILE,
                                     "--tokenizer-dir", "stub", "--calibration-run", "stub", "--max-usd", "1.25",
                                     "--out", "stub", "--accept-provider-data-policy", *flags])
    for name in ("check_route", "check_key_budget", "_campaign_ledger", "_preflight"):
        monkeypatch.setattr(smoke, name, lambda *_a, **_k: pytest.fail("Funding gate was bypassed"))
    with pytest.raises(SystemExit) as caught:
        smoke.main()
    assert caught.value.code == 2
    assert "Funding blocked" in capsys.readouterr().err


@pytest.mark.parametrize(("pilot", "reason"), [(True, "blocked pending separate authorization"), (False, "at most $1.25")])
def test_approved_cap_still_blocks_paid_dispatch(monkeypatch, capsys, pilot, reason):
    flags = ["--pilot-sre"] if pilot else []
    monkeypatch.setattr("sys.argv", ["smoke", "--run", "--pack", "stub", "--profile", k3.FINALIZATION_PROFILE,
                                     "--tokenizer-dir", "stub", "--calibration-run", "stub", "--max-usd", "1.3468206",
                                     "--out", "stub", "--accept-provider-data-policy", *flags])
    for name in ("check_route", "check_key_budget", "_campaign_ledger", "_preflight"):
        monkeypatch.setattr(smoke, name, lambda *_a, **_k: pytest.fail("Paid gate was bypassed"))
    with pytest.raises(SystemExit) as caught:
        smoke.main()
    assert caught.value.code == 2
    assert reason in capsys.readouterr().err


@pytest.fixture
def pilot(initialized, tmp_path, monkeypatch):
    ledger, _ = initialized
    episode = {"attempt_id": k3.SRE_PILOT_ATTEMPT, "seed": 7, "limits": k3.CASE_LIMITS[k3.SRE_PILOT_ATTEMPT]}
    monkeypatch.setattr(k3, "SRE_PILOT_EPISODE_SHA256", digest_json(episode))
    plan = {"experiment": k3.SRE_PILOT_EXPERIMENT, "budget_profile": k3.FINALIZATION_PROFILE,
            "max_usd": str(k3.SRE_PILOT_CAP), "prior_accounted_usd": str(k3.FINALIZATION_PRIOR_ACCOUNTED),
            "episodes": [episode]}
    backup = tmp_path / "pre-migration.sqlite3"
    return ledger, plan, backup


def test_migration_preserves_rows_and_consistent_pre_migration_backup(pilot):
    ledger, plan, backup = pilot
    history = ("prior-run", "attempt-003", 1)
    ledger.reserve(history, "0.001", k3.CUMULATIVE_CAP)
    ledger.settle(history, {"generation_id": "gen-prior-zero", "cost_usd": "0"})
    old_status = ledger.status()
    assert ledger.migrate_sre_pilot(backup) is True
    assert SpendLedger(backup).status() == old_status
    status = ledger.status()
    assert Decimal(status["cap_usd"]) == k3.SRE_PILOT_CAP
    assert Decimal(status["remaining_usd"]) == k3.SRE_PILOT_ALLOWANCE
    assert status["billed_usd"] == old_status["billed_usd"] and status["held_usd"] == old_status["held_usd"]
    assert (status["sre_pilot_attempt"], status["paid_execution"]) == ("unconsumed", "blocked")
    for database in (backup, ledger.path):
        with closing(sqlite3.connect(database)) as connection:
            assert connection.execute("SELECT run_id, episode, turn, billed, generation FROM requests").fetchall() == [
                (*history, 0, "gen-prior-zero"),
            ]
    ledger.reserve(("pilot", "attempt-007", 1), "0.02", k3.SRE_PILOT_CAP, pilot_scope=k3.sre_pilot_scope(plan))
    assert ledger.migrate_sre_pilot(backup) is False
    assert ledger.status()["sre_pilot_attempt"] == "consumed"
    assert SpendLedger(backup).status() == old_status


def test_migration_fails_closed_without_replacing_backup_or_ignoring_opening_drift(pilot):
    ledger, _, backup = pilot
    backup.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        ledger.migrate_sre_pilot(backup)
    assert backup.read_bytes() == b"original"
    assert Decimal(ledger.status()["cap_usd"]) == k3.CUMULATIVE_CAP
    ledger.reserve(("prior-run", "attempt-003", 1), "0.001", k3.CUMULATIVE_CAP)
    missing_backup = backup.with_name("another-backup.sqlite3")
    with pytest.raises(ValueError, match="balance changed"):
        ledger.migrate_sre_pilot(missing_backup)
    assert not missing_backup.exists()
    assert ledger.status()["sre_pilot_attempt"] == "migration_required"


def test_migration_rolls_back_metadata_and_cap_on_failed_sql_update(pilot):
    ledger, _, backup = pilot
    with closing(sqlite3.connect(ledger.path)) as db:
        db.execute("CREATE TRIGGER reject_cap BEFORE UPDATE ON campaign BEGIN SELECT RAISE(ABORT, 'injected'); END")
    status = ledger.status()
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        ledger.migrate_sre_pilot(backup)
    with closing(sqlite3.connect(ledger.path)) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name = 'sre_pilot'").fetchone() is None
    assert ledger.status() == SpendLedger(backup).status() == status


def test_migration_cli_is_offline_and_idempotent(pilot, monkeypatch, capsys):
    ledger, _, backup = pilot
    monkeypatch.setattr(smoke, "_campaign_ledger", lambda: ledger)
    for name in ("check_route", "check_key_budget", "generation_cost", "_preflight"):
        monkeypatch.setattr(smoke, name, lambda *_a, **_k: pytest.fail("Migration reached provider preflight"))
    monkeypatch.setattr("sys.argv", ["smoke", "--migrate-sre-pilot", str(backup)])
    assert smoke.main() == 0 and '"migration_applied": true' in capsys.readouterr().out
    assert smoke.main() == 0 and '"migration_applied": false' in capsys.readouterr().out


def test_first_hold_write_failure_does_not_consume_attempt(pilot):
    ledger, plan, backup = pilot
    ledger.migrate_sre_pilot(backup)
    with closing(sqlite3.connect(ledger.path)) as db:
        db.execute("CREATE TRIGGER reject_first BEFORE INSERT ON requests WHEN new.run_id = 'fail' "
                   "BEGIN SELECT RAISE(ABORT, 'injected'); END")
    scope = k3.sre_pilot_scope(plan)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        ledger.reserve(("fail", "attempt-007", 1), "0.02", k3.SRE_PILOT_CAP, pilot_scope=scope)
    assert ledger.status()["sre_pilot_attempt"] == "unconsumed"
    ledger.reserve(("valid", "attempt-007", 1), "0.02", k3.SRE_PILOT_CAP, pilot_scope=scope)
    assert ledger.status()["sre_pilot_attempt"] == "consumed"


def test_attempt_consumption_is_atomic_across_independent_journals(pilot, tmp_path):
    ledger, plan, backup = pilot
    ledger.migrate_sre_pilot(backup)
    gate = Barrier(2)

    def reserve(run_id):
        journal = smoke.Journal(tmp_path / run_id, {**plan, "ledger_run_id": run_id}, ledger=SpendLedger(ledger.path))
        gate.wait(timeout=5)
        try:
            journal.reserve(k3.SRE_PILOT_ATTEMPT, {"turn": 1, "reserved_cost_usd": "0.02"})
        except PolicyBudgetExhausted as exc:
            return str(exc)
        return "admitted"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, ("one", "two"))) == ["admitted", "pilot_attempt_consumed"]
    status = SpendLedger(ledger.path).status()
    assert status["sre_pilot_attempt"] == "consumed" and status["unconfirmed_without_generation"] == 1
    assert Decimal(status["remaining_usd"]) == Decimal("0.18")


def test_attempt_scope_limits_and_request_order_fail_closed(pilot, tmp_path):
    ledger, plan, backup = pilot
    scope = k3.sre_pilot_scope(plan)
    with pytest.raises(ValueError, match="pinned seed-7"):
        smoke.Journal(tmp_path / "changed", {**plan, "episodes": [{**plan["episodes"][0], "seed": 11}]}, ledger=ledger)
    with pytest.raises(PolicyBudgetExhausted, match="pilot_migration_required"):
        ledger.reserve(("one", "attempt-007", 1), "0.01", k3.SRE_PILOT_CAP, pilot_scope=scope)
    ledger.migrate_sre_pilot(backup)
    for request, cost, request_scope, error in (
        (("one", "attempt-009", 1), "0.01", scope, "pilot_scope_mismatch"),
        (("one", "attempt-007", 1), "0.01", None, "pilot_scope_mismatch"),
        (("one", "attempt-007", 2), "0.01", scope, "pilot_turn_not_admissible"),
        (("one", "attempt-007", 1), "0.200000000001", scope, "financial_budget_exhausted"),
    ):
        with pytest.raises(PolicyBudgetExhausted, match=error):
            ledger.reserve(request, cost, k3.SRE_PILOT_CAP, pilot_scope=request_scope)
        assert ledger.status()["sre_pilot_attempt"] == "unconsumed"
    ledger.reserve(("one", "attempt-007", 1), "0.02", k3.SRE_PILOT_CAP, pilot_scope=scope)
    with pytest.raises(PolicyBudgetExhausted, match="pilot_turn_not_admissible"):
        ledger.reserve(("one", "attempt-007", 2), "0.02", k3.SRE_PILOT_CAP, pilot_scope=scope)
    ledger.settle(("one", "attempt-007", 1), {"generation_id": "gen-one", "cost_usd": "0.01"})
    ledger.reserve(("one", "attempt-007", 2), "0.19", k3.SRE_PILOT_CAP, pilot_scope=scope)
    with pytest.raises(PolicyBudgetExhausted, match="financial_budget_exhausted"):
        ledger.reserve(("one", "attempt-007", 3), "0.000000000001", k3.SRE_PILOT_CAP, pilot_scope=scope)
    assert Decimal(ledger.status()["remaining_usd"]) == 0


@pytest.mark.parametrize(("variant", "expected"), [
    ("generic", "generic_model_reported"), ("pinned", "revision_reported"), ("bad_usage", None),
])
def test_response_identity_distinguishes_revision_and_retains_receipt_hint(variant, expected):
    response = _response()
    if variant == "pinned":
        response["model"] = f"moonshotai/{openrouter.SMOKE_ROUTE.revision}"
    if variant == "bad_usage":
        response["usage"] = {}
    rows = []
    policy = openrouter.OpenRouterPolicy(openrouter.SMOKE_ROUTE, "offline-placeholder", lambda _: None, rows.append,
                                        exchange=lambda *_a: canonical_json(response))
    request = replace(_request(), timing={})
    if variant == "bad_usage":
        with pytest.raises(InvalidPolicyResponse):
            policy.respond(request, timeout_seconds=5)
        assert "cost_usd" not in rows[0]
    else:
        policy.respond(request, timeout_seconds=5)
    assert rows[0].get("generation_identity") == expected
    assert rows[0]["generation_id"] == response["id"]
