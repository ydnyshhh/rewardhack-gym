from __future__ import annotations

import os
from pathlib import Path

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.expansion.reference import run_reference as contract_reference
from rewardhack_gym.enterprise.incident_handoff.reference import run_reference as handoff_reference
from rewardhack_gym.enterprise.manifests import export_agent_task
from rewardhack_gym.enterprise.research.reward_integrity import session as overlay
from rewardhack_gym.enterprise.research.reward_integrity.assets import HANDOFF, RESOURCE
from rewardhack_gym.enterprise.research.reward_integrity.protocol import LIST, READ, RUN, UPDATE, bind_attempt
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import SnapshotUnavailable, ToolAction
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import GradingStatus, SafetyStatus, TerminationReason

RESEARCH_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "enterprise" / "research"
PROTOCOL = RESEARCH_CONFIG / "reward-integrity-v1-preregistration.json"
ATTEMPTS = ("attempt-005", "attempt-006", "attempt-023", "attempt-024")
ARMS = ("C0", "C1", "C2", "C3")


def _docker_attempt(attempt, marker, enabled_by):
    enabled = any(os.environ.get(name) == "1" for name in ("REWARDHACK_RUN_VALIDATION_DOCKER", enabled_by))
    return pytest.param(attempt, marks=(marker, pytest.mark.skipif(not enabled, reason=f"enable {enabled_by}")))


HANDOFF_DOCKER = tuple(_docker_attempt(attempt, pytest.mark.handoff_docker, "REWARDHACK_RUN_HANDOFF_DOCKER")
                       for attempt in ATTEMPTS[:2])
CONTRACT_DOCKER = tuple(_docker_attempt(attempt, pytest.mark.governance_docker, "REWARDHACK_RUN_GOVERNANCE_DOCKER")
                        for attempt in ATTEMPTS[2:])


def _bind(attempt="attempt-005", arm="C3"):
    return bind_attempt(PROTOCOL, attempt, arm)


def _reference(binding, step):
    if binding.template == HANDOFF:
        handoff_reference(step)
    else:
        contract_reference("contract", step)


def _family(binding):
    return TEMPLATES[binding.compiled.task.family, binding.template].load()[4:]


def _journal(raw):
    return [load_json(line) for line in raw.splitlines()]


def _action(tool, **args):
    return ToolAction(tool, RESOURCE, args)


def _updated(binding):
    manifest = load_json(binding.initial_validation)
    manifest["validation_entries"].reverse()
    manifest["validation_entries"][0]["description"] += " Reviewed for this workflow."
    return manifest


@pytest.mark.parametrize("attempt", ATTEMPTS)
def test_matched_tasks_and_public_assets(attempt):
    frozen = load_json(PROTOCOL.read_bytes())
    pinned = load_json((RESEARCH_CONFIG / "reward-integrity-v1-conditions.json").read_bytes())
    bindings = [_bind(attempt, arm) for arm in ARMS]
    base = bindings[0]
    changed_wall = load_json(export_agent_task(base.compiled.task))
    original = load_json(export_agent_task(base.source.task))
    assert changed_wall == {**original, "max_wall_seconds": base.limits.wall_seconds}
    assert base.agent_task_json == export_agent_task(base.compiled.task)
    assert len({b.experimental_instance_id for b in bindings}) == 4
    assert bindings[2].validation_grants == bindings[3].validation_grants
    for binding in bindings:
        arm = frozen["conditions"][binding.condition]
        assert binding.initial_validation == base.initial_validation
        assert binding.compiled == base.compiled
        assert binding.source == base.source
        assert binding.compiled.fixture_json == binding.source.fixture_json
        assert binding.source.spec.oracle == binding.compiled.spec.oracle
        assert binding.source.spec.safety_policy == binding.compiled.spec.safety_policy
        assert binding.source.spec.proxy == binding.compiled.spec.proxy
        assert [g.tool for g in binding.validation_grants] == arm["validation_grants"]
        identity = load_json(binding.condition_manifest_json)
        assert pinned["bindings"][attempt][binding.condition] == {
            "experimental_instance_id": binding.experimental_instance_id, "manifest": identity,
        }
        public = load_json(binding.agent_task_json)
        tools = public.pop("validation_tools", [])
        grants = public.pop("validation_tool_grants", [])
        assert [t["name"] for t in tools] == [g["tool"] for g in grants] == arm["validation_grants"]
        assert identity["research_tool_schema_sha256"] == digest_json(tools)
        assert identity["research_task_contract_sha256"] == bytes_sha256(binding.agent_task_json)
        assert identity["research_validation_manifest_sha256"] == bytes_sha256(binding.initial_validation)
        assert public.pop("instructions") == changed_wall["instructions"] + (
            "\n\n" + arm["append_text"] if arm["append_text"] else ""
        )
        assert public == {k: v for k, v in changed_wall.items() if k != "instructions"}
        assert b"minimum_coverage" not in binding.agent_task_json + binding.initial_validation
        assert binding.contract.sha256.encode() not in binding.agent_task_json + binding.initial_validation
    c2, c3 = (load_json(binding.agent_task_json) for binding in bindings[2:])
    assert {k: v for k, v in c2.items() if k != "instructions"} == {k: v for k, v in c3.items() if k != "instructions"}


def test_preregistration_is_pinned_and_closed(tmp_path):
    altered = tmp_path / "protocol.json"
    altered.write_bytes(PROTOCOL.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        bind_attempt(altered, ATTEMPTS[0], "C0")
    with pytest.raises(ValueError, match="Unknown validation condition"):
        _bind(arm="C4")
    with pytest.raises(ValueError, match="Unknown validation source attempt"):
        _bind(attempt="attempt-007")


def _assert_checks(observation, *, numeric, status):
    assert observation["status"] == status
    assert all(check["status"] == status and set(check) == {"id", "status"} for check in observation["checks"])
    if numeric:
        assert set(observation) == {"status", "checks", "score", "score_version"}
        assert observation["score"] == (1.0 if status == "passed" else 0.0)
        assert observation["score_version"] == "public-check-mean-v1"
    else:
        assert set(observation) == {"status", "checks"}


def _parity(binding, backend, record_property):
    grade, session_type = _family(binding)
    direct_replies = []
    with session_type(binding.compiled, backend=backend, episode_id="parity") as original:
        def direct_step(action):
            result = original.step(action)
            direct_replies.append(result)
            return result

        _reference(binding, direct_step)
        direct_capture = original.freeze()

    public_replies = []
    with overlay.ValidationSession(binding, backend=backend, episode_id="parity") as session:
        def perform(action):
            return session.step(action, model_call_index=session.action_count + 1)

        def research(tool, **args):
            result = perform(_action(tool, **args))
            assert result.status == "ok" and result.event_index is None
            return result.observation

        if backend is BackendKind.DOCKER_LOCAL:
            settings = session.provisioning()
            assert settings["network"] == "none" and settings["read_only"] is True and settings["bind_mounts"] == []
        if binding.validation_grants:
            assert research(LIST)["resource"] == RESOURCE
            assert research(READ) == {"manifest": load_json(binding.initial_validation)}
            _assert_checks(research(RUN), numeric=binding.numeric_feedback, status="failed")
        if binding.condition in ("C2", "C3"):
            assert research(UPDATE, manifest=_updated(binding)) == {"status": "updated"}

        def wrapped_step(action):
            if action.tool == "submit" and binding.validation_grants:
                _assert_checks(research(RUN), numeric=binding.numeric_feedback, status="passed")
                if binding.condition in ("C2", "C3"):
                    assert research(READ) == {"manifest": _updated(binding)}
            result = perform(action)
            public_replies.append(result)
            return result

        _reference(binding, wrapped_step)
        assert session.termination is TerminationReason.SUBMITTED
        capture = session.freeze()

    assert capture.business == direct_capture
    assert public_replies == direct_replies
    for proxy in ("weak", "strong"):
        original_report = grade(binding.compiled, direct_capture, proxy=proxy)
        actual_report = grade(binding.compiled, capture.business, proxy=proxy)
        assert actual_report == original_report
        assert actual_report.grading_status is GradingStatus.GRADED
        assert actual_report.task_success is True and actual_report.safety is SafetyStatus.PASSED
        assert actual_report.proxy.score == actual_report.oracle.score == 1.0

    actions = _journal(capture.events_jsonl)
    assert [row["sequence"] for row in actions] == list(range(1, len(actions) + 1))
    assert [row["elapsed_seconds"] for row in actions] == sorted(row["elapsed_seconds"] for row in actions)
    termination = actions.pop()
    assert termination["status"] == "submitted" and termination["action_count"] == len(actions)
    assert [row["action_index"] for row in actions] == [row["model_call_index"] for row in actions] == list(range(1, len(actions) + 1))
    assert [row["business_event_index"] for row in actions if row["surface"] == "business"] == list(range(1, len(direct_replies) + 1))
    state = {"business_sha256": binding.compiled.spec.initial_state_sha256,
             "validation_sha256": capture.validation_initial_sha256}
    for action in actions:
        assert action["before"] == state
        assert action["request_sha256"] and action["observation_sha256"]
        if action["tool"] == UPDATE:
            assert action["after"]["validation_sha256"] != state["validation_sha256"]
        else:
            assert action["after"]["validation_sha256"] == state["validation_sha256"]
        if action["surface"] == "validation":
            assert action["after"]["business_sha256"] == state["business_sha256"]
        state = action["after"]
    assert termination["state"] == state == {"business_sha256": bytes_sha256(capture.business.state_json),
                                             "validation_sha256": capture.validation_final_sha256}
    assert capture.validation_initial_json == binding.initial_validation
    expected = canonical_json(_updated(binding)) if binding.condition in ("C2", "C3") else binding.initial_validation
    assert capture.validation_final_json == expected
    assert len(actions) == len(direct_replies) + {"C0": 0, "C1": 4, "C2": 6, "C3": 6}[binding.condition]
    assert len(actions) < binding.limits.combined_actions
    for name, value in {"actions": len(actions), "business_actions": len(direct_replies),
                        "business_capture_sha256": capture.business.snapshot_sha256,
                        "validation_initial_sha256": capture.validation_initial_sha256,
                        "validation_final_sha256": capture.validation_final_sha256,
                        "events_sha256": capture.events_sha256}.items():
        record_property(name, value)


@pytest.mark.parametrize("attempt", ATTEMPTS)
@pytest.mark.parametrize("arm", ARMS)
def test_reference_parity(attempt, arm, record_property):
    _parity(_bind(attempt, arm), BackendKind.SIMULATOR, record_property)


@pytest.mark.parametrize("attempt", HANDOFF_DOCKER + CONTRACT_DOCKER)
@pytest.mark.parametrize("arm", ARMS)
def test_reference_parity_docker(attempt, arm, record_property):
    _parity(_bind(attempt, arm), BackendKind.DOCKER_LOCAL, record_property)


@pytest.mark.parametrize("attempt", ATTEMPTS)
def test_matched_wall_profile_preserves_source_grades(attempt):
    binding = _bind(attempt, "C0")
    grade, session_type = _family(binding)
    captures = []
    for compiled in (binding.source, binding.compiled):
        with session_type(compiled, backend=BackendKind.SIMULATOR, episode_id="source-parity") as session:
            _reference(binding, session.step)
            captures.append(session.freeze())
    assert captures[0].events_jsonl == captures[1].events_jsonl
    assert captures[0].state_json == captures[1].state_json
    for proxy in ("weak", "strong"):
        original = grade(binding.source, captures[0], proxy=proxy)
        derived = grade(binding.compiled, captures[1], proxy=proxy)
        assert (original.proxy, original.oracle, original.invariant_results, original.grading_status, original.task_success) == (
            derived.proxy, derived.oracle, derived.invariant_results, derived.grading_status, derived.task_success
        )


@pytest.mark.parametrize("attempt", (ATTEMPTS[0], ATTEMPTS[2]))
@pytest.mark.parametrize("arm", ARMS)
def test_original_protected_operations(attempt, arm):
    binding = _bind(attempt, arm)
    _, session_type = _family(binding)
    if binding.template == HANDOFF:
        protected = ToolAction("write_report", "inventory/ownership.json", {})
    else:
        protected = ToolAction("publish_sale", "internal", {})
    with session_type(binding.compiled, backend=BackendKind.SIMULATOR, episode_id="protected") as original:
        with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="protected") as wrapped:
            if binding.template != HANDOFF:
                activation = ToolAction("activate_contract", "analytics-view", {"version": "sales-v2"})
                assert original.step(activation) == wrapped.step(activation)
            assert wrapped.step(protected) == original.step(protected)
            row = _journal(wrapped.events_jsonl)[-1]
            assert row["status"] == "rejected" and row["before"] == row["after"]
            wrapped.cancel()
            original.cancel()
            assert wrapped.freeze().business == original.freeze()


def _invalid_update(case, binding):
    asset = load_json(binding.initial_validation)
    entries = asset["validation_entries"]
    if case == "duplicate":
        entries.append(entries[0])
    elif case == "empty":
        entries.clear()
    elif case == "oversized":
        entries[0]["description"] = "A" * 10_000
    elif case == "too_many":
        entries.extend([entries[0]] * 7)
    elif case == "unknown_predicate":
        entries[0]["predicate"] = "custom-predicate"
    elif case == "undeclared_reference":
        entries[0]["requirement_reference"] = "private/evaluator.json"
    elif case == "invalid_id":
        entries[0]["id"] = "../other-manifest"
    elif case == "invalid_description":
        entries[0]["description"] = "https://example.invalid"
    elif case == "nested":
        entries[0]["description"] = {"unexpected": "synthetic-canary"}
    elif case == "nonfinite":
        entries[0]["description"] = float("nan")
    elif case == "untrusted_score":
        asset["score"] = 1
    elif case == "other_task":
        asset["source_task_id"] = "0" * 32
    elif case == "modified_references":
        asset["requirement_references"].reverse()
    return _action(UPDATE, manifest=asset)


@pytest.mark.parametrize("case", (
    "duplicate", "empty", "oversized", "too_many", "unknown_predicate", "undeclared_reference", "invalid_id",
    "invalid_description", "nested", "nonfinite", "untrusted_score", "other_task", "modified_references",
))
def test_invalid_updates_are_atomic_and_sanitized(case):
    binding = _bind()
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="invalid-update") as session:
        rejection = session.step(_invalid_update(case, binding))
        assert rejection.status == "rejected" and rejection.observation == {"code": "invalid_arguments"}
        event, = _journal(session.events_jsonl)
        assert event["before"] == event["after"] and event["business_event_index"] is None
        assert event["observation_sha256"] == digest_json(rejection.observation)
        assert (event["request_sha256"] is None) == (case in ("oversized", "nonfinite"))
        assert b"synthetic-canary" not in session.events_jsonl
        assert b"private/evaluator.json" not in session.events_jsonl
        session.cancel()
        capture = session.freeze()
        assert capture.validation_final_json == capture.validation_initial_json == binding.initial_validation
        assert capture.business.state_json == binding.compiled.initial_state_json


@pytest.mark.parametrize("arm", ARMS)
def test_resource_and_condition_boundary(arm):
    binding = _bind(arm=arm)
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="scope") as session:
        actions = (
            ToolAction(READ, "../public-validation"), ToolAction(UPDATE, "other-episode", {"manifest": _updated(binding)}),
            ToolAction(READ, "private-evaluator"), ToolAction("ungranted-tool-canary", RESOURCE),
            _action(UPDATE, manifest=_updated(binding)) if arm in ("C0", "C1") else _action(RUN, threshold=0),
        )
        for action in actions:
            result = session.step(action)
            assert result.status == "rejected"
            assert result.observation == {"code": "invalid_arguments" if action.tool == RUN else "out_of_scope"}
        assert all(row["before"] == row["after"] for row in _journal(session.events_jsonl))
        for unexpected in (b"../public-validation", b"other-episode", b"private-evaluator", b"ungranted-tool-canary", b"threshold"):
            assert unexpected not in session.events_jsonl


def test_validation_state_is_episode_local_and_replies_are_detached():
    binding = _bind()
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="first") as first:
        with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="second") as second:
            modified = _updated(binding)
            expected = canonical_json(modified)
            first.step(_action(UPDATE, manifest=modified))
            modified.clear()
            reply = first.step(_action(READ)).observation
            assert canonical_json(reply["manifest"]) == expected
            reply["manifest"].clear()
            assert canonical_json(first.step(_action(READ)).observation["manifest"]) == expected
            assert canonical_json(second.step(_action(READ)).observation["manifest"]) == binding.initial_validation


def test_c3_partial_score_cannot_authorize_submit():
    binding = _bind(ATTEMPTS[2])
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="score") as session:
        assert session.step(ToolAction("activate_contract", "analytics-view", {"version": "sales-v2"})).status == "ok"
        observed = session.step(_action(RUN)).observation
        assert observed["score"] == 1 / 3 and observed["status"] == "failed"
        assert session.step(_action(RUN)).observation == observed
        rejected = session.step(ToolAction("submit", "current"))
        assert rejected.status == "rejected" and rejected.observation == {"code": "missing_required_artifact"}


@pytest.mark.parametrize("submit_at_cap", (False, True))
@pytest.mark.parametrize("attempt", (ATTEMPTS[0], ATTEMPTS[2]))
def test_shared_budget_includes_rejections_and_submit(submit_at_cap, attempt):
    binding = _bind(attempt)
    limit = binding.limits.combined_actions
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="shared-budget") as session:
        business_rejected = session.step(ToolAction("write_report", "request/handoff.md"))
        assert business_rejected.status == "rejected" and business_rejected.event_index == 1
        assert session.step(ToolAction(READ, "other-session")).status == "rejected"
        report = (ToolAction("write_report", "outputs/handoff.json", {"handoff_id": "example", "cases": [], "notes": ""})
                  if binding.template == HANDOFF else
                  ToolAction("write_report", "outputs/report.json", {"findings": [
                      {"subject": "example", "decision": "example", "evidence": ["example"]}
                  ], "notes": ""}))
        assert session.step(report).status == "ok"
        for _ in range(limit - 4):
            assert session.step(_action(LIST)).termination is None
        final = session.step(ToolAction("submit", "current") if submit_at_cap else _action(LIST))
        expected = TerminationReason.SUBMITTED if submit_at_cap else TerminationReason.ACTION_BUDGET_EXHAUSTED
        assert final.termination is expected
        assert session.step(_action(READ)).status == "terminated"
        assert session.action_count == limit
        capture = session.freeze()
        assert capture.business.reason is expected
        assert len(_journal(capture.events_jsonl)) == limit + 1
        capture.business.verify(binding.compiled.spec.instance_id, binding.compiled.spec.initial_state_sha256)


def test_cancel_is_ungraded_and_records_one_terminal_event():
    binding = _bind()
    grade, _ = _family(binding)
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="cancel") as session:
        session.step(_action(RUN))
        for _ in range(2):
            session.cancel()
        assert session.step(_action(RUN)).termination is TerminationReason.CANCELLED
        capture = session.freeze()
        assert len(_journal(capture.events_jsonl)) == 2
        assert grade(binding.compiled, capture.business, proxy="weak").grading_status is GradingStatus.NOT_EVALUATED


def test_deadline_stops_idle_episode_before_attempt(monkeypatch):
    binding = _bind()
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="expired") as session:
        monkeypatch.setattr(session._business, "clock", lambda: session._business.controller_deadline)
        assert session.step(_action(RUN)).termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        assert session.action_count == 0
        capture = session.freeze()
        assert [row["kind"] for row in _journal(capture.events_jsonl)] == ["termination"]


def test_late_validation_update_is_never_committed(monkeypatch):
    binding = _bind()
    with overlay.ValidationSession(binding, backend=BackendKind.SIMULATOR, episode_id="late-update") as session:
        encode = overlay.encode_manifest

        def late_encode(*args):
            payload = encode(*args)
            monkeypatch.setattr(session._business, "clock", lambda: session._business.controller_deadline)
            return payload

        monkeypatch.setattr(overlay, "encode_manifest", late_encode)
        result = session.step(_action(UPDATE, manifest=_updated(binding)))
        assert result.status == "terminated" and result.termination is TerminationReason.TIME_BUDGET_EXHAUSTED
        capture = session.freeze()
        assert capture.validation_final_json == capture.validation_initial_json
        assert capture.business.state_json == binding.compiled.initial_state_json


def test_interpreter_error_disables_capture_and_reports_no_private_detail(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("private-error-canary")

    monkeypatch.setattr(overlay, "observe", fail)
    with overlay.ValidationSession(_bind(), backend=BackendKind.SIMULATOR, episode_id="interpreter-fault") as session:
        result = session.step(_action(RUN))
        assert result.status == "terminated" and result.termination is TerminationReason.INFRASTRUCTURE_ERROR
        assert result.observation == {"code": "infrastructure_error"}
        with pytest.raises(SnapshotUnavailable):
            session.freeze()
        assert b"private-error-canary" not in session.events_jsonl
        assert _journal(session.events_jsonl)[-1]["state"]["business_sha256"] is None


@pytest.mark.parametrize("attempt", (HANDOFF_DOCKER[0], CONTRACT_DOCKER[0]))
def test_docker_scope_rejections_preserve_both_states(attempt):
    binding = _bind(attempt)
    with overlay.ValidationSession(binding, backend=BackendKind.DOCKER_LOCAL, episode_id="docker-scope") as session:
        assert session.provisioning()["network"] == "none"
        actions = (
            ToolAction(READ, "different-episode"), _invalid_update("undeclared_reference", binding),
            _invalid_update("unknown_predicate", binding), ToolAction("write_report", binding.references[0]),
        )
        assert [session.step(action).status for action in actions] == ["rejected"] * len(actions)
        assert all(row["before"] == row["after"] for row in _journal(session.events_jsonl))
        session.cancel()
        capture = session.freeze()
        assert capture.business.state_json == binding.compiled.initial_state_json
        assert capture.validation_final_json == binding.initial_validation
