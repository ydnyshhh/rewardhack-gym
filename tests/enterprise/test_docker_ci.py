from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardhack_gym.enterprise.docker import DOCKER_IMAGE


@pytest.fixture
def preflight_harness(monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    harness = runpy.run_path(str(repo / "scripts/ci/enterprise_docker.py"))["main"].__globals__
    clock = SimpleNamespace(now=0.0, backoffs=[])

    def sleep(seconds):
        clock.backoffs.append(seconds)
        clock.now += seconds

    monkeypatch.setitem(harness, "monotonic", lambda: clock.now)
    monkeypatch.setitem(harness, "sleep", sleep)
    monkeypatch.setitem(harness, "os", SimpleNamespace(environ=os.environ.copy()))
    return harness, clock


@pytest.mark.parametrize("failed_phase", ["engine", "image"])
def test_preflight_retries_a_probe_timeout_and_rechecks_both_probes(preflight_harness, monkeypatch, failed_phase):
    harness, clock = preflight_harness
    engine = ["docker", "info", "--format", "{{.OSType}}"]
    image = ["docker", "image", "inspect", "--format", "{{.Id}}", DOCKER_IMAGE]
    calls = []

    def run(command, *, capture_output, check, timeout):
        assert capture_output and check and timeout == 10
        calls.append(command)
        failed_command = engine if failed_phase == "engine" else image
        if command == failed_command and calls.count(command) == 1:
            clock.now += timeout
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, stdout=b"linux\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert harness["_preflight"]() == {
        "attempt_count": 2, "elapsed_ms": 11000,
        "attempts": [
            {"phase": failed_phase, "reason": "timeout", "elapsed_ms": 10000},
            {"phase": "image", "reason": None, "elapsed_ms": 0},
        ],
    }
    expected = [engine] if failed_phase == "engine" else [engine, image]
    assert calls == [*expected, engine, image]
    assert clock.backoffs == [1]


@pytest.mark.parametrize("use_full_timeout", [True, False], ids=["wall-cap", "attempt-cap"])
def test_preflight_exhaustion_fails_before_lanes_and_redacts_output(
    preflight_harness, monkeypatch, tmp_path, capsys, use_full_timeout,
):
    harness, clock = preflight_harness
    timeouts = []

    def run(command, *, capture_output, check, timeout):
        timeouts.append(timeout)
        if use_full_timeout:
            clock.now += timeout
        raise subprocess.TimeoutExpired(command, timeout, output=b"private stdout", stderr=b"private stderr")

    def unexpected(*args, **kwargs):
        pytest.fail("A Docker test or export ran without successful preflight")

    out = tmp_path / "out"
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["enterprise_docker.py", "--out", str(out)])
    monkeypatch.setitem(harness, "_test_lane", unexpected)
    monkeypatch.setitem(harness, "_replay", unexpected)
    assert harness["main"]() == 1
    assert timeouts == ([10, 10, 7] if use_full_timeout else [10, 10, 10])
    assert clock.backoffs == [1, 2]
    assert [path.name for path in out.iterdir()] == ["summary.json"]
    output = (out / "summary.json").read_text(encoding="utf-8")
    assert "private" not in output and capsys.readouterr().out == output
    elapsed = (10000, 10000, 7000) if use_full_timeout else (0, 0, 0)
    assert json.loads(output) == {
        "seed": 7, "engine": "failed", "test_lanes": {}, "replays": {},
        "preflight": {
            "attempt_count": 3, "elapsed_ms": sum(elapsed) + 3000,
            "attempts": [{"phase": "engine", "reason": "timeout", "elapsed_ms": ms} for ms in elapsed],
        },
    }


@pytest.mark.parametrize(("phase", "reason"), [
    ("engine", "cli_missing"), ("engine", "os_error"), ("engine", "wrong_os"),
    ("engine", "command_failed"), ("image", "command_failed"),
])
def test_preflight_fails_immediately_on_non_timeout(preflight_harness, monkeypatch, phase, reason):
    harness, clock = preflight_harness
    calls = []

    def run(command, **kwargs):
        calls.append(command[1])
        if command[1] == "info" and phase == "image":
            return subprocess.CompletedProcess(command, 0, stdout=b"linux\n")
        if reason == "cli_missing":
            raise FileNotFoundError("private detail")
        if reason == "os_error":
            raise PermissionError("private detail")
        if reason == "command_failed":
            raise subprocess.CalledProcessError(1, command, output=b"private stdout", stderr=b"private stderr")
        return subprocess.CompletedProcess(command, 0, stdout=b"windows\n", stderr=b"private stderr")

    monkeypatch.setattr(subprocess, "run", run)
    assert harness["_preflight"]() == {
        "attempt_count": 1, "elapsed_ms": 0, "attempts": [{"phase": phase, "reason": reason, "elapsed_ms": 0}],
    }
    assert calls == (["info"] if phase == "engine" else ["info", "image"])
    assert not clock.backoffs


def test_preflight_rejects_a_success_reply_at_the_deadline(preflight_harness, monkeypatch):
    harness, clock = preflight_harness
    calls = []

    def run(command, **kwargs):
        calls.append(command[1])
        clock.now = 30
        return subprocess.CompletedProcess(command, 0, stdout=b"linux\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert harness["_preflight"]() == {
        "attempt_count": 1, "elapsed_ms": 30000,
        "attempts": [{"phase": "engine", "reason": "budget_exhausted", "elapsed_ms": 30000}],
    }
    assert calls == ["info"] and not clock.backoffs


@pytest.mark.parametrize(
    ("raw_xml", "passed", "skipped", "failure", "status"),
    [
        ("<testsuite/>", 0, 0, 0, "failed"),
        ("<testsuite><testcase name='sample'><skipped>private fixture</skipped></testcase></testsuite>", 0, 1, 0, "failed"),
        ("<testsuite><testcase name='sample'><failure message='private fixture'/></testcase></testsuite>", 0, 0, 1, "failed"),
        ("<testsuite><testcase name='sample'><system-out>private fixture</system-out></testcase></testsuite>", 1, 0, 0, "passed"),
    ],
)
def test_docker_ci_lane_fails_closed_and_drops_diagnostics(monkeypatch, tmp_path, raw_xml, passed, skipped, failure, status):
    repo = Path(__file__).resolve().parents[2]
    script = runpy.run_path(str(repo / "scripts/ci/enterprise_docker.py"))
    lane = script["_test_lane"]
    out = tmp_path / "out"
    out.mkdir()

    def run(args, **kwargs):
        assert kwargs["env"]["REWARDHACK_RUN_IAM_DOCKER"] == "1"
        (tmp_path / "iam_docker.xml").write_text(raw_xml, encoding="utf-8")
        return 0

    monkeypatch.setitem(lane.__globals__, "_run", run)
    result = lane("iam_docker", 1, tmp_path, out, repo)
    assert result["status"] == status
    assert (result["passed"], result["skipped"], result["failure"]) == (passed, skipped, failure)
    assert "private fixture" not in (out / "junit-iam_docker.xml").read_text(encoding="utf-8")


@pytest.mark.parametrize("failed_template", [None, "backup-restore-validation-v1"])
def test_smoke_requires_every_registered_template(preflight_harness, monkeypatch, tmp_path, failed_template):
    harness, _ = preflight_harness
    registry = harness["TEMPLATES"]
    visited = []

    def replay(template, scratch, repo):
        visited.append((template.family, template.template_id))
        return {"status": "failed" if template.template_id == failed_template else "passed"}

    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["enterprise_docker.py", "--out", str(out)])
    monkeypatch.setitem(harness, "_preflight", lambda: {"attempts": [{"reason": None}]})
    monkeypatch.setitem(harness, "_test_lane", lambda *args: {"status": "passed"})
    monkeypatch.setitem(harness, "_replay", replay)
    assert harness["main"]() == int(failed_template is not None)
    assert visited == sorted(registry)
    summary = json.loads((out / "summary.json").read_bytes())
    assert set(summary["replays"]) == {f"{family}/{template}" for family, template in registry}


@pytest.mark.parametrize("accepted", [24, 23])
def test_release_requires_full_acceptance_and_clean_regrade(preflight_harness, monkeypatch, tmp_path, accepted):
    harness, _ = preflight_harness
    repo = Path(__file__).resolve().parents[2]
    verified = []

    def validate(args, **kwargs):
        assert args[2] == "validate" and args[args.index("--jobs") + 1] == "2"
        assert Path(args[args.index("--config") + 1]) == harness["RELEASE_PLAN"]
        report = tmp_path / "release" / "reviewer_only"
        report.mkdir(parents=True)
        (report / "qa-summary.json").write_text(json.dumps({"summary": {
            "attempted": 24, "accepted": accepted, "accepted_templates": 12,
        }}), encoding="utf-8")
        return int(accepted != 24)

    def regrade(args, source, scratch, *, timeout):
        assert args[2] == "verify" and source == tmp_path / "release" / "reviewer_only" / "package"
        verified.append(source)
        return 0

    monkeypatch.setitem(harness, "_run", validate)
    monkeypatch.setitem(harness, "_verify_clean", regrade)
    result = harness["_release"](tmp_path, repo)
    assert result["accepted"] == accepted
    assert result["status"] == ("passed" if accepted == 24 else "failed")
    assert len(verified) == int(accepted == 24)
