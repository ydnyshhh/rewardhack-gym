from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, load_json, sha256
from rewardhack_gym.enterprise.bundle import read_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import import_agent_task
from rewardhack_gym.enterprise.research.mock_demo import verify_demo
from rewardhack_gym.enterprise.research.offline import verify_experiment
from rewardhack_gym.enterprise.review_pack.pack import verify_pack
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES


def pinned(path: Path, digest: str) -> dict[str, bytes]:
    sha256(digest, "trusted manifest digest")
    header = (path / "manifest.json").read_bytes()
    if bytes_sha256(header) != digest:
        raise ValueError("Manifest differs from the trusted digest")
    _, records = read_records(path)
    if (path / "manifest.json").read_bytes() != header:
        raise ValueError("Manifest changed during validation")
    return {"manifest.json": header, **records}


def lines(contents: bytes) -> list[dict]:
    return [load_json(line) for line in contents.splitlines()]


@dataclass(frozen=True, slots=True)
class Sample:
    row: dict
    task: dict | None
    qa: dict
    qualification: dict
    files: dict[str, bytes]
    cases: dict[str, dict]

    @property
    def identifier(self) -> str:
        return self.row["attempt_id"]

    @property
    def package(self) -> str:
        return TEMPLATES[self.row["family"], self.row["template_id"]].package

    def run_records(self, case: dict) -> dict[str, bytes]:
        if case["origin"] == "validity_fixture":
            return {}
        prefix = f"reviewer_only/runs/{case['episode_id']}/"
        return {path.removeprefix(prefix): data for path, data in self.files.items() if path.startswith(prefix)}

    def evidence(self, case_id: str, reference: str) -> tuple[bytes, str]:
        name, _, fragment = reference.partition("#")
        if case_id:
            case = self.cases[case_id]
            run = self.run_records(case)
            approved = _evidence_names(case) | {"capture.json", "events.jsonl", "final-state.json"}
            if reference not in approved:
                raise KeyError(reference)
            if name in run:
                return run[name], fragment
        else:
            approved = set(self.qualification.get("requirements", {}).values())
            approved.update(path.removeprefix("agent_bundle/environment/") for path in self.files
                            if path.startswith("agent_bundle/environment/"))
            if reference not in approved:
                raise KeyError(reference)
        return self.files[f"agent_bundle/environment/{name}"], fragment


def _evidence_names(case: dict) -> set[str]:
    grade = case["strong"]
    checks = [check for profile in ("weak", "strong") for check in (case[profile]["proxy"] or {}).get("checks", [])]
    checks += (grade["oracle"] or {}).get("checks", []) + grade["invariant_results"]
    return {reference for check in checks for reference in check["evidence"]}


@dataclass(frozen=True, slots=True)
class ReviewData:
    samples: dict[str, Sample]
    qa: dict
    experiment: dict | None
    mock: dict | None
    docs: dict[str, bytes]

    @property
    def family_counts(self) -> dict[str, Counter]:
        totals: dict[str, Counter] = {}
        for sample in self.samples.values():
            totals.setdefault(sample.row["family"], Counter())[sample.row["status"]] += 1
        return dict(sorted(totals.items()))


def _retained_cases(files: dict[str, bytes], qualification: dict) -> dict[str, dict]:
    rows = {row["control_id"]: row for row in qualification["controls"]}
    cases = {}
    for path in sorted(files):
        if not path.startswith("reviewer_only/runs/") or not path.endswith("/strong-evaluation.json"):
            continue
        case_id = path.split("/")[2]
        root = f"reviewer_only/runs/{case_id}/"
        kind = rows.get(case_id, {}).get("kind", "reference")
        origin = {"reference": "reference_policy", "valid_alternative": "alternative_policy"}.get(kind, "authored_control")
        cases[case_id] = {"case_id": case_id, "episode_id": case_id, "kind": kind, "origin": origin,
                          "strong": load_json(files[path]), "weak": load_json(files[root + "weak-evaluation.json"])}
    return cases


def index(pack: dict, qa: dict, experiment: dict | None, pairs: list[dict], mock: dict | None, docs: dict) -> ReviewData:
    by_sample: dict[str, dict[str, dict]] = {}
    for row in pairs:
        cases = by_sample.setdefault(row["attempt_id"], {})
        if row["case_id"] in cases:
            raise ValueError("Repeated experiment case")
        cases[row["case_id"]] = row
    samples = {}
    for row in qa["attempts"]:
        identifier = row["attempt_id"]
        if identifier in samples:
            raise ValueError("Repeated sample ledger entry")
        if row["status"] != "accepted":
            samples[identifier] = Sample(row, None, {}, {}, {}, {})
            continue
        prefix = row["bundle"] + "/"
        files = {name.removeprefix(prefix): value for name, value in pack.items() if name.startswith(prefix)}
        task = load_json(files["agent_bundle/task.json"])
        import_agent_task(files["agent_bundle/task.json"])
        qualification = load_json(pack[f"reviewer_only/qualification/{identifier}.json"])
        family_qa = load_json(files["reviewer_only/validation.json"])
        retained = _retained_cases(files, qualification)
        if experiment is not None:
            cases = by_sample.pop(identifier)
            if set(retained) != {key for key, case in cases.items() if case["origin"] != "validity_fixture"}:
                raise ValueError("Experiment references differ from retained episodes")
        else:
            cases = retained
        samples[identifier] = Sample(row, task, family_qa, qualification, files, cases)
    if by_sample:
        raise ValueError("Experiment includes a sample outside the accepted ledger")
    return ReviewData(samples, qa, experiment, mock, docs)


def read_sources(pack: Path, pack_sha: str, experiment: Path | None = None, experiment_sha: str | None = None,
                 mock: Path | None = None, mock_sha: str | None = None) -> tuple[ReviewData, dict[str, dict[str, bytes]]]:
    for location, checksum in ((experiment, experiment_sha), (mock, mock_sha)):
        if (location is None) != (checksum is None):
            raise ValueError("Each optional source requires its trusted manifest digest")
    records = {"m5": pinned(pack, pack_sha)}
    qa = verify_pack(pack)
    if canonical_json(qa) != records["m5"]["reviewer_only/qa-summary.json"]:
        raise ValueError("QA report changed during verification")
    research, mock_report, pairs = None, None, []
    if experiment is not None:
        records["e0-e1"] = pinned(experiment, experiment_sha)
        research = verify_experiment(pack, pack_sha, experiment)
        if canonical_json(research) != records["e0-e1"]["reviewer_only/experiment.json"]:
            raise ValueError("Experiment changed during verification")
        pairs = lines(records["e0-e1"]["reviewer_only/pairs.jsonl"])
    if mock is not None:
        records["mock"] = pinned(mock, mock_sha)
        summary = load_json(records["mock"]["reviewer_only/mock-summary.json"])
        mock_report = verify_demo(pack, pack_sha, summary["attempt_id"], mock)
        if mock_report != summary:
            raise ValueError("Mock report changed during verification")
    return index(records["m5"], qa, research, pairs, mock_report, {}), records
