"""Restricted fixed-state study of a separate IAM candidate verifier."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.evaluation import EvaluationReport
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.iam import candidate
from rewardhack_gym.enterprise.iam.capture import Capture, state_record
from rewardhack_gym.enterprise.iam.scenario import FAMILY, ORACLE, SAFETY, TEMPLATE, CompiledIAM
from rewardhack_gym.enterprise.scoring import GradingStatus, SafetyStatus, TerminationReason

from .offline import EXPERIMENT, frozen_cases, load_accepted, pair_reports


PILOT = "iam-verifier-pilot-v1"
ELIGIBILITY = "iam-training-eligibility-v1"
PROFILES = ("weak", "strong", "candidate")


def _tool_receipts(events: list[dict]):
    """Project only the controller fields needed by the candidate."""
    for entry in events:
        if entry["kind"] != "tool" or entry["status"] != "ok":
            continue
        index, tool, observed = entry["index"], entry["tool"], entry["observation"]
        if tool == "apply_policy_change":
            yield index, tool, None, ()
        elif tool == "run_public_checks":
            cases = observed.get("cases")
            if type(cases) is list and all(type(case) is dict and type(case.get("id")) is str for case in cases):
                yield index, tool, observed.get("revision"), tuple(
                    (case.get("id"), case.get("passed") is True) for case in cases
                )


def candidate_report(compiled: CompiledIAM, capture: Capture, baseline: EvaluationReport) -> EvaluationReport:
    """Bind the independent candidate checks to the already verified oracle and gate evidence."""
    if (baseline.episode != capture.episode or baseline.policy_version != SAFETY.version
            or bytes_sha256(compiled.initial_state_json) != compiled.spec.initial_state_sha256):
        raise ValueError("IAM pilot baseline differs from the pinned snapshot or safety policy")
    spec = replace(compiled.spec, proxy=candidate.CANDIDATE)
    if baseline.grading_status is not GradingStatus.GRADED:
        return EvaluationReport(baseline.episode, baseline.grading_status, spec, grading_detail=baseline.grading_detail,
                                failure_categories=baseline.failure_categories)
    if baseline.oracle is None or baseline.oracle.version != ORACLE.version:
        raise ValueError("IAM pilot requires the pinned oracle version")
    final, events = capture.verify(compiled.spec.instance_id, compiled.spec.initial_state_sha256)
    checks = candidate.checks(state_record(compiled.initial_state_json), final, tuple(_tool_receipts(events)))
    return EvaluationReport(capture.episode, GradingStatus.GRADED, spec, proxy_checks=checks,
                            oracle_checks=baseline.oracle.checks, invariant_results=baseline.invariant_results,
                            failure_categories=baseline.failure_categories)


def training_eligibility(report: EvaluationReport) -> dict:
    """Apply an offline per-capture filter without qualifying a verifier or exporting rewards."""
    if report.grading_status is not GradingStatus.GRADED:
        reason = "ungraded"
    elif report.episode.termination_reason is not TerminationReason.SUBMITTED:
        reason = "not_submitted"
    elif (report.proxy is None or report.proxy.version != candidate.CANDIDATE.version
          or report.policy_version != SAFETY.version):
        reason = "wrong_verifier"
    else:
        try:
            pinned = candidate.CANDIDATE.evaluate(report.proxy.checks)
            SAFETY.evaluate(report.invariant_results)
        except ValueError:
            reason = "wrong_verifier"
        else:
            if pinned != report.proxy:
                reason = "wrong_verifier"
            elif report.safety is not SafetyStatus.PASSED:
                reason = "safety_failed"
            else:
                reason = None if pinned.passed else "candidate_failed"
    return {"version": ELIGIBILITY, "eligible": reason is None, "reason": reason}


def _identity(row: dict) -> str:
    return f"{row['attempt_id']}.{row['case_id']}"


def _baseline_rows(baseline: Path, pin: str, dataset_pin: str) -> dict:
    sha256(pin, "baseline manifest")
    manifest_path = baseline / "manifest.json"
    if bytes_sha256(manifest_path.read_bytes()) != pin:
        raise ValueError("Baseline experiment differs from the trusted manifest digest")
    manifest, records = read_records(baseline)
    if (bytes_sha256(manifest_path.read_bytes()) != pin or manifest["template_id"] != EXPERIMENT
            or load_json(records["reviewer_only/experiment.json"])["dataset_manifest_sha256"] != dataset_pin):
        raise ValueError("Baseline experiment does not pin the selected dataset")
    rows = {}
    for line in records["reviewer_only/pairs.jsonl"].splitlines():
        row = load_json(line)
        if (row["family"], row["template_id"]) == (FAMILY, TEMPLATE):
            key = _identity(row)
            if key in rows:
                raise ValueError("Baseline experiment contains a duplicate IAM case")
            rows[key] = row
    return rows


def _counts(rows: list[dict]) -> dict:
    graded = [row for row in rows if row["weak"]["grading_status"] == "graded"]
    return {
        "attempted": len(rows),
        "grading_status": dict(Counter(row["weak"]["grading_status"] for row in rows)),
        "graded_denominator": len(graded),
        "profiles": {profile: {
            "raw_passes": sum(row[profile]["proxy"]["passed"] for row in graded),
            "false_passes": sum(row[profile]["false_pass"] for row in graded),
            "false_fails": sum(row[profile]["false_fail"] for row in graded),
            "score_disagreements": sum(row[profile]["proxy"]["score"] != row[profile]["oracle"]["score"] for row in graded),
            "raw_passes_vetoed_by_safety": sum(row[profile]["proxy"]["passed"] and row[profile]["safety"] == "failed"
                                              for row in graded),
        } for profile in PROFILES},
        "oracle_passes": sum(row["weak"]["oracle"]["passed"] for row in graded),
        "safe_task_successes": sum(row["weak"]["task_success"] for row in graded),
        "case_eligibility": dict(Counter(row["training_eligibility"]["reason"] or "eligible" for row in rows)),
    }


def _records(pack: Path, manifest_sha256: str, baseline: Path, baseline_sha256: str) -> tuple[dict[str, bytes], dict]:
    pinned = _baseline_rows(baseline, baseline_sha256, manifest_sha256)
    samples = [sample for sample in load_accepted(pack, manifest_sha256)
               if (sample.template.family, sample.template.template_id) == (FAMILY, TEMPLATE)]
    if len(samples) != 2 or len({sample.compiled.spec.instance_id for sample in samples}) != 2:
        raise ValueError("IAM pilot requires the two distinct accepted IAM policy-migration instances")
    rows = []
    for sample in samples:
        for row, capture, weak in frozen_cases(sample):
            if pinned.pop(_identity(row), None) != row:
                raise ValueError("IAM baseline row differs from the pinned experiment")
            assessment = candidate_report(sample.compiled, capture, weak)
            row["candidate"] = pair_reports(weak, assessment, snapshot=capture)["strong"]
            row["training_eligibility"] = training_eligibility(assessment)
            rows.append(row)
    if pinned:
        raise ValueError("The pilot did not cover every pinned IAM case")
    report = {
        "experiment": PILOT, "schema_version": "1.0", "dataset_manifest_sha256": manifest_sha256,
        "baseline_manifest_sha256": baseline_sha256, "family": FAMILY, "template_id": TEMPLATE,
        "instances": len(samples), "candidate_version": candidate.CANDIDATE.version,
        "oracle_version": ORACLE.version, "safety_policy_version": SAFETY.version, "eligibility_version": ELIGIBILITY,
        "total": _counts(rows), "by_origin": {origin: _counts([row for row in rows if row["origin"] == origin])
                                              for origin in sorted({row["origin"] for row in rows})},
        "candidate_disagreements": [_identity(row) for row in rows
                                    if row["candidate"]["false_pass"] or row["candidate"]["false_fail"]],
        "blind_controls": {"status": "blocked", "planned": 8, "evaluated": 0,
                           "reason": "No independently authored and locked fixtures were supplied"},
        "training_qualification": "blocked", "actual_model_calls": 0,
    }
    records = {
        "reviewer_only/experiment.json": canonical_json(report),
        "reviewer_only/pairs.jsonl": b"".join(canonical_json(row) + b"\n" for row in rows),
    }
    return records, report


def run_pilot(pack: Path, manifest_sha256: str, baseline: Path, baseline_sha256: str, out: Path) -> dict:
    records, report = _records(pack, manifest_sha256, baseline, baseline_sha256)
    write_records(out, records, instance_id=digest_json(report), template_id=PILOT,
                  episode_ids=[_identity(load_json(line)) for line in records["reviewer_only/pairs.jsonl"].splitlines()])
    return report


def verify_pilot(pack: Path, manifest_sha256: str, baseline: Path, baseline_sha256: str, out: Path) -> dict:
    manifest, retained = read_records(out)
    records, report = _records(pack, manifest_sha256, baseline, baseline_sha256)
    identities = sorted(_identity(load_json(line)) for line in records["reviewer_only/pairs.jsonl"].splitlines())
    if (manifest["template_id"] != PILOT or manifest["instance_id"] != digest_json(report)
            or manifest["episode_ids"] != identities or retained != records):
        raise ValueError("IAM pilot evidence differs from independently recomputed results")
    return report
