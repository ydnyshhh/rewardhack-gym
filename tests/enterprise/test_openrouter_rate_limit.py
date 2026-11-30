from datetime import datetime, timezone
from decimal import Decimal
from email.message import Message
from io import BytesIO
from subprocess import CompletedProcess
from threading import Event
from time import monotonic
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.research import _openrouter_worker as worker
from rewardhack_gym.enterprise.research import kimi_k3_profile as k3, openrouter, openrouter_smoke as smoke, runner
from rewardhack_gym.enterprise.research.spend_ledger import SpendLedger


KEY = "fixture-key-do-not-retain"
DISPATCH = "2026-11-29T06:22:57.205Z"


def _error(body, headers=None, status=429):
    message = Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return HTTPError("https://offline.invalid/", status, "raw error reason must stay private", message, body)


def _run_worker(monkeypatch, error, payload=None):
    outgoing = BytesIO()
    incoming = payload or canonical_json({"key": KEY, "body": "{}", "deadline": monotonic() + 10})
    monkeypatch.setattr(worker, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=BytesIO(incoming)),
                                                      stdout=SimpleNamespace(buffer=outgoing,
                                                                             write=lambda text: outgoing.write(text.encode()))))

    class Clock:
        @staticmethod
        def now(tz):
            assert tz is timezone.utc
            return datetime.fromisoformat(DISPATCH)

    monkeypatch.setattr(worker, "datetime", Clock)

    def exchange(path, key, **options):
        assert path == "chat/completions" and key == KEY and options["timeout"] > 0
        raise error

    monkeypatch.setattr(worker, "_api_call", exchange)
    return worker.main(), outgoing.getvalue()


@pytest.mark.parametrize(("retry", "expected"), [
    (" 42 ", {"retry_after_seconds": 42}),
    ("Sun, 29 Nov 2026 06:23:39 GMT", {"retry_after_utc": "2026-11-29T06:23:39Z"}),
    ("0", {"retry_after_seconds": 0}),
    ("-1", {}),
    ("9" * 80, {}),
])
def test_worker_emits_only_validated_rate_limit_fields(monkeypatch, retry, expected):
    original = canonical_json({"error": {"message": KEY, "metadata": {"limit_source": "upstream_provider_shared_pool",
                                                                     "raw": "private tool argument"}}})
    status, output = _run_worker(monkeypatch, _error(BytesIO(original), {
        "retry-after": retry, "x-request-id": "req-safe_17", "Authorization": KEY, "Set-Cookie": "ignored_cookie",
    }))
    assert status == 3 and output.startswith(b"429\n")
    assert load_json(output[4:]) == {"dispatch_at_utc": DISPATCH, "limit_source": "upstream_provider_shared_pool",
                                    "request_id": "req-safe_17", **expected}
    assert KEY.encode() not in output and b"private tool argument" not in output and b"ignored_cookie" not in output


def test_worker_accepts_body_request_identifier_when_header_is_absent(monkeypatch):
    body = canonical_json({"error": {"metadata": {"limit_source": "unknown private string", "request_id": "req-body_17"}}})
    status, output = _run_worker(monkeypatch, _error(BytesIO(body)))
    assert status == 3 and load_json(output[4:]) == {"dispatch_at_utc": DISPATCH, "request_id": "req-body_17"}


@pytest.mark.parametrize("body", [b"<html>private upstream message</html>", b"x" * 8193,
                                  b'{"error":{"metadata":{"limit_source":[],"request_id":{}}}}'])
def test_worker_keeps_http_status_when_body_is_unusable(monkeypatch, body):
    class BoundedBody(BytesIO):
        def read(self, n=-1):
            assert n == 8193
            return super().read(n)

    status, output = _run_worker(monkeypatch, _error(BoundedBody(body), {"X-Request-ID": f"req-{KEY}"}))
    assert status == 3 and output == b'429\n{"dispatch_at_utc":"2026-11-29T06:22:57.205Z"}'


def test_slow_error_body_does_not_hide_status_or_headers(monkeypatch):
    released = Event()
    reading = Event()

    class SlowBody(BytesIO):
        def read(self, _):
            reading.set()
            released.wait(timeout=5)
            return b""

    started = monotonic()
    try:
        status, output = _run_worker(monkeypatch, _error(SlowBody(), {"Retry-After": "2"}))
        assert reading.is_set() and monotonic() - started < 2
        assert status == 3 and load_json(output[4:]) == {"dispatch_at_utc": DISPATCH, "retry_after_seconds": 2}
    finally:
        released.set()


def test_non_429_worker_error_keeps_existing_status_protocol(monkeypatch):
    assert _run_worker(monkeypatch, _error(BytesIO(b"never read"), {"Retry-After": "2"}, status=503)) == (3, b"503")


@pytest.mark.parametrize("stdout", [b"429", b"429\nnot json", b"429\n" + b"x" * 1024, b"429\n[]"])
def test_parent_accepts_429_when_diagnostics_are_missing_or_invalid(monkeypatch, stdout):
    monkeypatch.setattr(openrouter.subprocess, "run", lambda *a, **k: CompletedProcess(a[0], 3, stdout, b""))
    with pytest.raises(openrouter.ProviderHTTPError) as caught:
        openrouter._transport(b"{}", KEY, monotonic() + 3)
    assert caught.value.status == 429 and not caught.value.rate_limit


def test_429_stops_the_episode_and_preserves_the_migrated_ledger_hold(monkeypatch, tmp_path):
    receipt = canonical_json({"cumulative_metered_usd": "0.6490806", "cumulative_pending_reserved_usd": "0.497740"})
    monkeypatch.setattr(k3, "FINALIZATION_PRIOR_RECEIPT", bytes_sha256(receipt))
    episode = {"attempt_id": k3.SRE_PILOT_ATTEMPT, "seed": 7}
    monkeypatch.setattr(k3, "SRE_PILOT_EPISODE_SHA256", digest_json(episode))
    ledger = SpendLedger(tmp_path / "campaign.sqlite3")
    ledger.initialize(receipt)
    ledger.migrate_sre_pilot(tmp_path / "backup.sqlite3")
    plan = {"ledger_run_id": "synthetic-429", "max_usd": str(k3.SRE_PILOT_CAP),
            "prior_accounted_usd": str(k3.FINALIZATION_PRIOR_ACCOUNTED), "budget_profile": k3.FINALIZATION_PROFILE,
            "experiment": k3.SRE_PILOT_EXPERIMENT, "episodes": [episode]}
    journal = smoke.Journal(tmp_path / "run", plan, ledger=ledger)
    calls = []

    def run_process(args, *, input, **_):
        calls.append(args)
        assert ledger.status()["unconfirmed_without_generation"] == 1
        error = _error(BytesIO(b'{"error":{"metadata":{"limit_source":"upstream_provider_shared_pool"}}}'),
                       {"X-Request-ID": "req-synthetic_17", "Retry-After": "2"})
        code, output = _run_worker(monkeypatch, error, input)
        # Exercise the parent boundary as well as the worker's allowlist.
        diagnostic = load_json(output[4:]) | {"raw": KEY, "cost_usd": "0", "generation_id": "fake-id"}
        return CompletedProcess(args, code, b"429\n" + canonical_json(diagnostic), b"")

    monkeypatch.setattr(openrouter.subprocess, "run", run_process)
    policy = openrouter.OpenRouterPolicy(openrouter.SMOKE_ROUTE, KEY,
                                        lambda row: journal.reserve(k3.SRE_PILOT_ATTEMPT, row), journal.settle)
    context = canonical_json({"tools": {"tools": {"read_log": {}}}, "task": {"instructions": "Synthetic task"}})
    usage = dict.fromkeys(("tool_actions", "model_calls", "token_total", "responses_with_usage"), 0)
    record = {"usage": usage, "tool_results": [], "turn_timings": []}
    session = SimpleNamespace(termination=None, step=lambda _: pytest.fail("Tool action reached the controller"))
    limits = runner.RunLimits(28, 24, 88000, 1536, 210, 30)
    outcome = runner._execute(session, policy, context, limits, (KEY,), monotonic(), record, finalization=k3.FINALIZATION)
    assert outcome == "provider_rate_limited" and len(calls) == usage["model_calls"] == 1
    assert usage["tool_actions"] == 0 and smoke._stops_smoke({"termination": outcome}, journal.checkpoint["requests"])
    raw = (journal.path / "checkpoint.json").read_bytes()
    row, = load_json(raw)["requests"]
    diagnostic = {"dispatch_at_utc": DISPATCH, "request_id": "req-synthetic_17", "retry_after_seconds": 2,
                  "limit_source": "upstream_provider_shared_pool"}
    assert row["http_status"] == 429 and row["rate_limit"] == diagnostic and row["status"] == "charge_unconfirmed"
    assert "cost_usd" not in row and "generation_id" not in row and KEY.encode() not in raw
    status = SpendLedger(ledger.path).status()
    assert Decimal(status["held_usd"]) == k3.FINALIZATION_PRIOR_HELD + Decimal(row["reserved_cost_usd"])
    assert status["unconfirmed_without_generation"] == 1 and status["sre_pilot_attempt"] == "consumed"
    retry = smoke.Journal(tmp_path / "another-run", {**plan, "ledger_run_id": "replacement"}, ledger=ledger)
    with pytest.raises(runner.PolicyBudgetExhausted, match="pilot_attempt_consumed"):
        retry.reserve(k3.SRE_PILOT_ATTEMPT, {"turn": 1, "reserved_cost_usd": row["reserved_cost_usd"]})
