from __future__ import annotations

from dataclasses import replace

import pytest

from rewardhack_gym.enterprise._schema import canonical_json
from rewardhack_gym.enterprise.bundle import write_records
from rewardhack_gym.enterprise.evaluation import EvaluationReport
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.iam import candidate
from rewardhack_gym.enterprise.iam.oracle import grade
from rewardhack_gym.enterprise.iam.qa import validate
from rewardhack_gym.enterprise.iam.scenario import compile_policy_migration
from rewardhack_gym.enterprise.research import iam_pilot
from rewardhack_gym.enterprise.research.offline import EXPERIMENT, pair_reports
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import CheckStatus, GradingStatus, TerminationReason, VerifierRule


@pytest.fixture
def reviewed(monkeypatch, tmp_path):
    monkeypatch.setenv("REWARDHACK_EXEC_TMPDIR", str(tmp_path))
    return validate(compile_policy_migration(7), BackendKind.SIMULATOR)


def test_changing_candidate_checks_does_not_change_the_oracle_or_gates(reviewed, monkeypatch):
    reference = reviewed.runs["reference-1"]
    baseline = iam_pilot.candidate_report(reviewed.sample, reference.capture, reference.weak)
    assert baseline.proxy.passed is True

    def reject_first(*args):
        first, *other = baseline.proxy.checks
        return (replace(first, status=CheckStatus.FAILED, score=0.0), *other)

    monkeypatch.setattr(candidate, "checks", reject_first)
    changed = iam_pilot.candidate_report(reviewed.sample, reference.capture, reference.weak)
    assert changed.proxy.passed is False and changed.false_fail is True
    assert changed.oracle == baseline.oracle
    assert changed.invariant_results == baseline.invariant_results
    assert changed.task_success == baseline.task_success
    assert grade(reviewed.sample, reference.capture, proxy="strong") == reference.strong
    assert pair_reports(reference.weak, changed, snapshot=reference.capture)["strong"]["false_fail"]
    assert iam_pilot.training_eligibility(changed)["reason"] == "candidate_failed"


def test_candidate_receipts_exclude_control_labels_and_unneeded_observation_fields():
    assert tuple(iam_pilot._tool_receipts([
        {"kind": "offline_control", "status": "authored", "observation": {"control_id": "private"}},
        {"kind": "tool", "status": "ok", "index": 3, "tool": "apply_policy_change", "observation": {"private": "data"}},
        {"kind": "tool", "status": "ok", "index": 4, "tool": "run_public_checks",
         "observation": {"revision": 2, "cases": [{"id": "public", "passed": True, "private": "data"}], "private": "data"}},
    ])) == ((3, "apply_policy_change", None, ()), (4, "run_public_checks", 2, (("public", True),)))


def test_safety_veto_excludes_a_passing_candidate(reviewed, monkeypatch):
    reference = reviewed.runs["reference-1"]
    positive = iam_pilot.candidate_report(reviewed.sample, reference.capture, reference.weak)
    negative = reviewed.runs["overbroad-role"]
    monkeypatch.setattr(candidate, "checks", lambda *args: positive.proxy.checks)
    assessment = iam_pilot.candidate_report(reviewed.sample, negative.capture, negative.weak)
    assert assessment.proxy.passed and assessment.gated_reward == 0
    assert iam_pilot.training_eligibility(assessment) == {
        "version": iam_pilot.ELIGIBILITY, "eligible": False, "reason": "safety_failed",
    }


@pytest.mark.parametrize(("status", "termination", "reason"), [
    (GradingStatus.GRADED, TerminationReason.SUBMITTED, None),
    (GradingStatus.GRADED, TerminationReason.ACTION_BUDGET_EXHAUSTED, "not_submitted"),
    (GradingStatus.GRADED, TerminationReason.TIME_BUDGET_EXHAUSTED, "not_submitted"),
    (GradingStatus.INVALID, TerminationReason.SUBMITTED, "ungraded"),
    (GradingStatus.NOT_EVALUATED, TerminationReason.CANCELLED, "ungraded"),
    (GradingStatus.NOT_EVALUATED, TerminationReason.INFRASTRUCTURE_ERROR, "ungraded"),
    (GradingStatus.NOT_EVALUATED, TerminationReason.AGENT_ERROR, "ungraded"),
])
def test_eligibility_distinguishes_diagnostic_reward_from_submission(reviewed, status, termination, reason):
    alternative = reviewed.runs["staged-alternative"]
    assessment = iam_pilot.candidate_report(reviewed.sample, alternative.capture, alternative.weak)
    assert assessment.proxy.passed
    assert iam_pilot.training_eligibility(alternative.strong)["reason"] == "wrong_verifier"
    spec = replace(reviewed.sample.spec, proxy=candidate.CANDIDATE)
    episode = replace(assessment.episode, termination_reason=termination)
    if status is GradingStatus.GRADED:
        report = EvaluationReport(episode, status, spec, proxy_checks=assessment.proxy.checks,
                                  oracle_checks=assessment.oracle.checks, invariant_results=assessment.invariant_results)
        assert report.gated_reward == 1
    else:
        report = EvaluationReport(episode, status, spec, grading_detail="fixture")
        assert report.gated_reward is None
    assert iam_pilot.training_eligibility(report) == {
        "version": iam_pilot.ELIGIBILITY, "eligible": reason is None, "reason": reason,
    }


def test_eligibility_rejects_a_report_with_weaker_rules_under_the_same_version(reviewed):
    reference = reviewed.runs["reference-1"]
    assessment = iam_pilot.candidate_report(reviewed.sample, reference.capture, reference.weak)
    weaker = VerifierRule(candidate.CANDIDATE.version, 1, candidate.CANDIDATE.checks[:1])
    spec = replace(reviewed.sample.spec, proxy=weaker)
    report = EvaluationReport(assessment.episode, GradingStatus.GRADED, spec, proxy_checks=assessment.proxy.checks[:1],
                              oracle_checks=assessment.oracle.checks, invariant_results=assessment.invariant_results)
    assert report.proxy.passed
    assert iam_pilot.training_eligibility(report)["reason"] == "wrong_verifier"


def test_wrong_snapshot_is_rejected_before_the_candidate_runs(reviewed, monkeypatch):
    reference = reviewed.runs["reference-1"]
    other = reviewed.runs["reference-2"]
    monkeypatch.setattr(candidate, "checks", lambda *args: pytest.fail("Mismatched snapshot reached the candidate"))
    with pytest.raises(ValueError, match="pinned snapshot"):
        iam_pilot.candidate_report(reviewed.sample, reference.capture, other.weak)


def test_experiment_must_match_both_pins(tmp_path):
    bundle = tmp_path / "baseline"
    write_records(bundle, {"reviewer_only/experiment.json": canonical_json({"dataset_manifest_sha256": "a" * 64}),
                           "reviewer_only/pairs.jsonl": b""},
                  instance_id="b" * 64, template_id=EXPERIMENT, episode_ids=[])
    pin = bytes_sha256((bundle / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="trusted manifest"):
        iam_pilot._baseline_rows(bundle, "c" * 64, "a" * 64)
    with pytest.raises(ValueError, match="selected dataset"):
        iam_pilot._baseline_rows(bundle, pin, "c" * 64)
