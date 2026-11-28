from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from threading import Event
from time import monotonic

import pytest

from rewardhack_gym.enterprise import docker
from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.incident_handoff.scenario import compile_handoff
from rewardhack_gym.enterprise.incident_handoff.service import OPERATIONS, Rejected
from rewardhack_gym.enterprise.incident_handoff.session import HandoffCapture
from rewardhack_gym.enterprise.research.runner import MockPolicy, RunLimits, run_mock
from rewardhack_gym.enterprise.runtime import SnapshotUnavailable, ToolAction, ToolSession
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import TerminationReason


_STALL = """
import sys
import time
sys.stdin.readline()
print('{"ok":{}}', flush=True)
time.sleep(10)
"""

_STALL_AFTER_SUBMIT = """
import json
import sys
import time
fixture = json.loads(sys.stdin.readline())["fixture"]
print('{"ok":{}}', flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["kind"] == "capture":
        print(json.dumps({"ok": fixture["initial_state"]}), flush=True)
    elif request["tool"] == "submit":
        print('{"ok":{"submitted":true}}', flush=True)
        sys.stdin.readline()
        time.sleep(30)
"""
_DOCKER_OPT_IN = pytest.mark.skipif(
    os.environ.get("REWARDHACK_RUN_DEADLINE_DOCKER") != "1", reason="opt in with REWARDHACK_RUN_DEADLINE_DOCKER=1",
)


@pytest.mark.parametrize("payload", [{"kind": "capture"}, {"data": "x" * (1024 * 1024)}], ids=["reply-read", "pipe-write"])
def test_transport_deadline_bounds_blocked_pipe_io(monkeypatch, payload):
    real_popen = subprocess.Popen
    monkeypatch.setattr(docker.subprocess, "Popen", lambda _, **kwargs: real_popen([sys.executable, "-u", "-c", _STALL], **kwargs))
    monkeypatch.setattr(docker.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, b"", b""))
    with closing(docker.DockerToolService({}, source="", prefix="test-deadline", rejected=Rejected)) as service:
        service.deadline = monotonic() + 0.2
        started = monotonic()
        with pytest.raises(docker.DeadlineExceeded):
            service._call(payload)
        assert monotonic() - started < 2
        with pytest.raises(docker.BackendUnavailable):
            service.capture()
    assert service.process.poll() is not None
    assert not service._worker.is_alive()


def test_transport_timeout_during_process_launch_does_not_wait_for_start(monkeypatch):
    release_launch = Event()
    launched = Event()
    removed = Event()
    real_popen = subprocess.Popen
    processes = []

    def launch(*args, **kwargs):
        launched.set()
        assert release_launch.wait(5)
        process = real_popen([sys.executable, "-u", "-c", _STALL], **kwargs)
        processes.append(process)
        return process

    def remove(*args, **kwargs):
        assert processes and processes[0].poll() is not None
        removed.set()
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(docker.subprocess, "Popen", launch)
    monkeypatch.setattr(docker.subprocess, "run", remove)
    try:
        with pytest.raises(docker.DeadlineExceeded):
            docker.DockerToolService({}, source="", prefix="test-launch", rejected=Rejected, deadline=monotonic() + 0.2)
        assert launched.is_set() and not processes
    finally:
        release_launch.set()
    assert removed.wait(4)


def test_slow_provisioning_probe_obeys_episode_deadline(monkeypatch):
    real_popen = subprocess.Popen
    release_probe = Event()
    probing = Event()

    def run(command, **kwargs):
        if command[1] == "inspect":
            probing.set()
            release_probe.wait(5)
            return subprocess.CompletedProcess(command, 0, b"{}", b"")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(docker.subprocess, "Popen", lambda _, **kwargs: real_popen([sys.executable, "-u", "-c", _STALL], **kwargs))
    monkeypatch.setattr(docker.subprocess, "run", run)
    with closing(docker.DockerToolService({}, source="", prefix="test-probe", rejected=Rejected)) as service:
        service.deadline = monotonic() + 0.2
        try:
            with pytest.raises(docker.DeadlineExceeded):
                service.provisioning()
            assert probing.is_set()
        finally:
            release_probe.set()


def _session(clock, *, expire_at=None):
    sample = compile_handoff(7)

    class Worker(docker.DockerToolService):
        def __init__(self, fixture, *, deadline):
            self.deadline = deadline
            self.captures = 0
            self.calls = 0
            self.aborted = False

        def invoke(self, tool, resource, args):
            self.calls += 1
            if expire_at == "dispatch":
                raise docker.DeadlineExceeded("blocked call")
            return {"submitted": True}

        def capture(self):
            self.captures += 1
            if self.captures > 1 and expire_at == "capture":
                clock[0] = self.deadline
            return load_json(sample.initial_state_json)

        def abort(self):
            self.aborted = True

        def close(self):
            pass

    return ToolSession(sample, backend=BackendKind.DOCKER_LOCAL, episode_id="deadline-test",
                       simulator=None, docker=Worker, operations=OPERATIONS, rejected=Rejected,
                       seal=HandoffCapture.seal, prefix="deadline-test", clock=lambda: clock[0], deadline=2)


@pytest.mark.parametrize("expire_at", ["dispatch", "capture"])
def test_unconfirmed_or_late_submission_never_yields_a_gradable_snapshot(expire_at):
    with _session([0], expire_at=expire_at) as session:
        reply = session.step(ToolAction("submit", "current"))
        assert reply.termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        assert reply.event_index is None and session._service.aborted
        with pytest.raises(SnapshotUnavailable):
            session.freeze()
        assert session.step(ToolAction("submit", "current")).status == "terminated"
        assert session._service.calls == 1


def test_idle_expiry_seals_last_confirmed_state_without_another_docker_call():
    now = [0]
    with _session(now) as session:
        now[0] = 2
        assert session.step(ToolAction("submit", "current")).termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        frozen = session.freeze()
        assert frozen.reason is TerminationReason.TIME_BUDGET_EXHAUSTED
        assert frozen.state_json == session.compiled.initial_state_json
        assert session._service.captures == 1 and session._service.calls == 0


@pytest.mark.deadline_docker
@_DOCKER_OPT_IN
def test_timed_out_isolated_worker_is_removed():
    docker.docker_available()
    with closing(docker.DockerToolService({}, source=_STALL, prefix="rewardhack-deadline", rejected=Rejected)) as service:
        name = service.name
        service.deadline = monotonic() + 0.2
        started = monotonic()
        with pytest.raises(docker.DeadlineExceeded):
            service.capture()
        assert monotonic() - started < 2
    _assert_removed(name)


@pytest.mark.deadline_docker
@_DOCKER_OPT_IN
def test_mock_with_docker_never_grades_acknowledged_submit_with_stalled_capture():
    compiled = compile_handoff(7)
    worker_names = []

    class StalledWorker(docker.DockerToolService):
        def __init__(self, fixture, *, deadline):
            super().__init__({"initial_state": load_json(compiled.initial_state_json)}, source=_STALL_AFTER_SUBMIT,
                             prefix="rewardhack-stalled-submit", rejected=Rejected, deadline=deadline)
            worker_names.append(self.name)

    def session(sample, *, backend, episode_id, deadline):
        return ToolSession(sample, backend=backend, episode_id=episode_id, simulator=None,
                           docker=StalledWorker, operations=OPERATIONS, rejected=Rejected,
                           seal=HandoffCapture.seal, prefix="test-docker-runner", deadline=deadline)

    policy = MockPolicy(({"action": {"tool": "submit", "resource": "current", "arguments": {}},
                          "input_tokens": 12, "output_tokens": 5},))
    run = run_mock(compiled, session, policy, backend=BackendKind.DOCKER_LOCAL, episode_id="deadline-runner",
                   tool_schema=canonical_json({"schema_version": "1.0", "tools": {}}),
                   limits=RunLimits(actions=1, model_calls=1, total_tokens=50, output_tokens_per_call=10,
                                    wall_seconds=4, call_seconds=2))
    assert run.record["termination"] == run.record["session_termination"] == "time_budget_exhausted"
    assert run.record["usage"]["model_calls"] == run.record["usage"]["responses_with_usage"] == 1
    assert run.record["tool_results"] == [{"turn": 1, "status": "terminated", "event_index": None}]
    assert run.record["grading_status"] == "not_evaluated"
    assert run.record["snapshot_sha256"] is None and run.capture is None
    assert 3.9 <= run.record["elapsed_seconds"] < 9
    assert len(worker_names) == 1
    _assert_removed(worker_names[0])


def _assert_removed(name):
    result = subprocess.run(["docker", "container", "inspect", name], capture_output=True, timeout=5, check=False)
    assert result.returncode != 0 and b"No such" in result.stderr
