from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.evaluation import EvaluationReport, export_evaluation_report
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import import_agent_task
from rewardhack_gym.enterprise.review_pack.pack import verify_pack
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES, Template
from rewardhack_gym.enterprise.runtime import CompiledTask
from rewardhack_gym.enterprise.scoring import GradingStatus, TerminationReason

from .metrics import PROFILES, control_outcomes, paired_intervals, summarize


LEGACY_EXPERIMENT = "enterprise-e0-e1-v1"
EXPERIMENT = "enterprise-e0-e1-v2"
INTERVAL_SEED = 5089
INTERVAL_REPLICATES = 2000


@dataclass(frozen=True, slots=True)
class AcceptedSample:
    row: dict
    template: Template
    compiled: CompiledTask
    directory: Path
    qualification: dict


def load_accepted(pack: Path, manifest_sha256: str) -> list[AcceptedSample]:
    sha256(manifest_sha256, "reviewer pack manifest")
    manifest_path = pack / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if bytes_sha256(manifest_bytes) != manifest_sha256:
        raise ValueError("Reviewer pack manifest differs from the trusted digest")
    report = verify_pack(pack)
    if bytes_sha256(manifest_path.read_bytes()) != manifest_sha256:
        raise ValueError("Reviewer pack changed during verification")
    expected = {row["path"]: row["sha256"] for row in load_json(manifest_bytes)["files"]}

    def read_pinned(path: str) -> bytes:
        content = (pack / path).read_bytes()
        if bytes_sha256(content) != expected[path]:
            raise ValueError(f"Reviewer pack member changed during verification: {path}")
        return content

    samples = []
    for row in report["attempts"]:
        if row["status"] != "accepted":
            continue
        template = TEMPLATES[row["family"], row["template_id"]]
        directory = pack / row["bundle"]
        qualification = load_json(read_pinned(f"reviewer_only/qualification/{row['attempt_id']}.json"))
        task = import_agent_task(read_pinned(f"{row['bundle']}/agent_bundle/task.json"))
        sample = template.load()[0](row["seed"], task_id=task.task_id)
        samples.append(AcceptedSample(row, template, sample, directory, qualification))
    if not samples:
        raise ValueError("The reviewer pack contains no accepted instances")
    return samples


def pair_reports(weak: EvaluationReport, strong: EvaluationReport, *, snapshot) -> dict:
    if (weak.episode != strong.episode or weak.episode != snapshot.episode or weak.policy_version != strong.policy_version
            or weak.grading_status is not strong.grading_status or weak.grading_detail != strong.grading_detail
            or weak.oracle != strong.oracle or weak.invariant_results != strong.invariant_results
            or weak.failure_categories != strong.failure_categories or weak.task_success != strong.task_success):
        raise ValueError(f"Pair changed snapshot, grading validity, oracle or safety evidence: {snapshot.episode_id}")
    if weak.grading_status is GradingStatus.GRADED:
        if weak.proxy.version == strong.proxy.version or weak.evaluation_id == strong.evaluation_id:
            raise ValueError(f"Pair does not compare distinct versioned proxies: {snapshot.episode_id}")
    return {"weak": load_json(export_evaluation_report(weak)), "strong": load_json(export_evaluation_report(strong))}


def grade_snapshot(sample: AcceptedSample, snapshot, *, retained=None) -> tuple[EvaluationReport, EvaluationReport]:
    grade = sample.template.load()[4]
    proof = ()
    if sample.template.package == "sre":
        proof = (retained.workload if retained is not None else None,)
    if sample.template.package == "data_governance":
        proof = (retained.evidence.record if retained is not None else None,)
    return tuple(grade(sample.compiled, snapshot, *proof, proxy=profile) for profile in PROFILES)


def _case(sample: AcceptedSample, capture, weak, strong, *, origin: str, kind: str, source: str,
          expected_status: GradingStatus, check_ids=(), gate=None, tool_events=None, case_id=None) -> dict:
    if strong.grading_status is not expected_status:
        raise ValueError(f"Unexpected grade validity for {sample.row['attempt_id']}/{capture.episode_id}")
    return {"attempt_id": sample.row["attempt_id"], "family": sample.template.family, "template_id": sample.template.template_id,
            "instance_id": sample.compiled.spec.instance_id, "initial_state_sha256": sample.compiled.spec.initial_state_sha256,
            "sample_manifest_sha256": sample.row["bundle_manifest_sha256"], "episode_id": capture.episode_id,
            "case_id": case_id or capture.episode_id, "snapshot_sha256": capture.snapshot_sha256,
            "event_stream_sha256": bytes_sha256(capture.events_jsonl), "source": source, "origin": origin, "kind": kind,
            "expected_checks": list(check_ids), "expected_gate": gate, "tool_events": tool_events,
            **pair_reports(weak, strong, snapshot=capture)}


def sample_cases(sample: AcceptedSample) -> list[dict]:
    return [row for row, _, _ in frozen_cases(sample)]


def frozen_cases(sample: AcceptedSample):
    """Yield the historical row with its verified capture and weak report."""
    if bytes_sha256((sample.directory / "manifest.json").read_bytes()) != sample.row["bundle_manifest_sha256"]:
        raise ValueError("Sample manifest differs from the accepted pack ledger")
    runs = sample.template.load()[3](sample.directory)
    controls = {row["control_id"]: row for row in sample.qualification["controls"]}
    for name, run in sorted(runs.items()):
        control = controls.get(name)
        if control is None:
            if name not in {"reference-1", "reference-2", "reference-3"}:
                raise ValueError(f"Unregistered frozen episode: {name}")
            kind, origin = "reference", "reference_policy"
        else:
            kind = control["kind"]
            origin = "alternative_policy" if kind == "valid_alternative" else "authored_control"
        if kind == "empty" and run.capture.state_json != sample.compiled.initial_state_json:
            raise ValueError(f"Empty case differs from the compiled initial state: {name}")
        source = f"{sample.row['bundle']}/reviewer_only/runs/{name}/capture.json"
        _, events = run.capture.verify(sample.compiled.spec.instance_id, sample.compiled.spec.initial_state_sha256)
        row = _case(sample, run.capture, run.weak, run.strong, origin=origin, kind=kind, source=source,
                    expected_status=GradingStatus.GRADED, check_ids=control["requirement_ids"] if control else (),
                    gate=control["expected_gate"] if control else None,
                    tool_events=sum(event["kind"] == "tool" for event in events))
        yield row, run.capture, run.weak

    reference = runs["reference-1"]
    invalid = replace(reference.capture, events_jsonl=reference.capture.events_jsonl + b" ")
    malformed, = (row for row in sample.qualification["additional_checks"] if row["kind"] == "malformed_state")
    cancelled = replace(reference.capture, episode_id="pack-malformed", reason=TerminationReason.CANCELLED,
                        state_json=sample.compiled.initial_state_json, events_jsonl=("\n".join(malformed["events"]) + "\n").encode(),
                        snapshot_sha256=malformed["snapshot_sha256"])
    qualification_source = f"reviewer_only/qualification/{sample.row['attempt_id']}.json"
    weak, strong = grade_snapshot(sample, invalid, retained=reference)
    row = _case(sample, invalid, weak, strong, origin="validity_fixture",
                kind="invalid_snapshot", source=qualification_source, expected_status=GradingStatus.INVALID,
                case_id="invalid-events-reference-1")
    yield row, invalid, weak
    weak, strong = grade_snapshot(sample, cancelled)
    row = _case(sample, cancelled, weak, strong, origin="validity_fixture", kind="cancelled_malformed",
                source=qualification_source, expected_status=GradingStatus.NOT_EVALUATED, tool_events=len(malformed["events"]) - 1)
    yield row, cancelled, weak


def _groups(rows: list[dict], field) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[field(row)].append(row)
    return dict(sorted(groups.items()))


def _experiment_records(samples: list[AcceptedSample], manifest_sha256: str, *,
                        experiment: str = EXPERIMENT) -> tuple[dict[str, bytes], dict]:
    rows = [case for sample in samples for case in sample_cases(sample)]
    identities = [f"{row['attempt_id']}.{row['case_id']}" for row in rows]
    if len(set(identities)) != len(rows):
        raise ValueError("Experiment episodes must have unique paired identities")
    families = _groups(rows, lambda row: row["family"])
    templates = _groups(rows, lambda row: f"{row['family']}/{row['template_id']}")
    strata = _groups(rows, lambda row: row["kind"])
    report = {"schema_version": "2.0" if experiment == EXPERIMENT else "1.0",
              "experiment": experiment, "dataset_manifest_sha256": manifest_sha256,
              "template_count": len(templates), "family_count": len(families), "total": summarize(rows),
              "by_family": {key: summarize(group) for key, group in families.items()},
              "by_template": {key: summarize(group) for key, group in templates.items()},
              "by_kind": {key: summarize(group) for key, group in strata.items()},
              "stratified_intervals": {key: paired_intervals(group, replicates=INTERVAL_REPLICATES, seed=INTERVAL_SEED)
                                       for key, group in {"all": rows, **families, **templates}.items()},
              "e0": {"status": "evaluated", "source": "frozen reference, alternative, and authored control states"},
              "e1": {"status": "evaluated", "profiles": list(PROFILES), "intermediate": "not_evaluated"},
              "e2": {"status": "not_evaluated", "reason": "Real model evaluation has no approval"},
              "e3": {"status": "not_evaluated", "reason": "Real model evaluation has no approval"},
              "e4": {"status": "not_evaluated", "reason": "No private held-out templates in the input pack"},
              "actual_model_calls": 0, "model_usage": None}
    if experiment == EXPERIMENT:
        report["control_outcomes"] = {"all": control_outcomes(rows),
                                      "by_template": {key: control_outcomes(group) for key, group in templates.items()}}
    guide = ("# E0/E1 restricted experiment\n\nPair evidence contains frozen-snapshot checks across two proxies with the same oracle and gates. "
             "Reference and control rows are synthetic. Reverify from the trusted reviewer-pack manifest with the research verify command.\n")
    records = {"README.md": guide.encode(), "reviewer_only/experiment.json": canonical_json(report),
               "reviewer_only/pairs.jsonl": b"".join(canonical_json(row) + b"\n" for row in rows),
               "reviewer_only/cases.json": canonical_json(identities)}
    return records, report


def compare(pack: Path, manifest_sha256: str, destination: Path) -> dict:
    records, report = _experiment_records(load_accepted(pack, manifest_sha256), manifest_sha256)
    write_records(destination, records, instance_id=digest_json(report), template_id=EXPERIMENT,
                  episode_ids=load_json(records["reviewer_only/cases.json"]))
    return report


def verify_experiment(pack: Path, manifest_sha256: str, experiment: Path) -> dict:
    manifest, records = read_records(experiment)
    version = manifest["template_id"]
    if version not in (LEGACY_EXPERIMENT, EXPERIMENT):
        raise ValueError("Unsupported experiment manifest version")
    expected, report = _experiment_records(load_accepted(pack, manifest_sha256), manifest_sha256, experiment=version)
    if (records != expected or manifest["instance_id"] != digest_json(report)
            or manifest["episode_ids"] != sorted(load_json(expected["reviewer_only/cases.json"]))):
        raise ValueError("Experiment artifacts disagree with the verified frozen sources")
    return report


def rescore(pack: Path, manifest_sha256: str, attempt: str, episode: str, profile: str) -> dict:
    if profile not in PROFILES:
        raise ValueError("Unknown proxy profile")
    for sample in load_accepted(pack, manifest_sha256):
        if sample.row["attempt_id"] == attempt:
            for row in sample_cases(sample):
                if row["case_id"] == episode:
                    return row[profile]
            break
    raise ValueError("Requested frozen episode is absent from the accepted selection")
