from __future__ import annotations

import itertools
import platform
import re
import sqlite3
import subprocess
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.docker import DOCKER_IMAGE, BackendUnavailable, docker_available
from rewardhack_gym.enterprise.evaluation import EvaluationReport
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.manifests import import_agent_task
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .qualification import GateFailure, qualify, verify_qualification
from .registry import TEMPLATES, Template


_DIAGNOSTICS = "reviewer_only/diagnostics"
_OPERATIONS = {"compile", "backend_preflight", "validate", "qualify", "export", "verify"}


@dataclass(frozen=True, slots=True)
class Candidate:
    attempt_id: str
    template: Template
    seed: int


@dataclass(frozen=True, slots=True)
class VerifiedPack:
    report: dict
    cancelled_captures: dict[str, FrozenCapture]


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    row: dict
    bundle: Path | None = None
    qualification: dict | None = None
    diagnostic: bytes | None = None


def load_plan(config: bytes, splits: bytes) -> tuple[int, list[Candidate]]:
    plan = object_fields(tomllib.loads(config.decode()), "schema_version target_instances image selection")
    split_manifest = object_fields(tomllib.loads(splits.decode()), "schema_version template")
    if (plan["schema_version"] != "1.0" or split_manifest["schema_version"] != "1.0" or plan["image"] != DOCKER_IMAGE
            or type(plan["target_instances"]) is not int or plan["target_instances"] < 1):
        raise ValueError("Unsupported preview schema or unpinned Docker image")
    assignments = {}
    for row in split_manifest["template"]:
        entry = object_fields(row, "family id split")
        key = entry["family"], entry["id"]
        if key not in TEMPLATES or key in assignments or entry["split"] not in ("train", "dev", "eval", "stress"):
            raise ValueError(f"Invalid or overlapping template split: {key}")
        assignments[key] = entry["split"]
    picks, fingerprints, candidates = set(), set(), []
    for value in plan["selection"]:
        row = object_fields(value, "family template seeds")
        key = row["family"], row["template"]
        if assignments.get(key) != "eval" or key in picks:
            raise ValueError(f"Reviewer template must have one primary eval split and selection: {key}")
        picks.add(key)
        template = TEMPLATES[key]
        if template.structure_sha256 in fingerprints:
            raise ValueError("Renamed or duplicate workflow structure")
        fingerprints.add(template.structure_sha256)
        seeds = row["seeds"]
        if type(seeds) is not list or len(seeds) != 2 or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != 2:
            raise ValueError(f"Expected two independently seeded instances for {key}")
        for seed in seeds:
            candidates.append(Candidate(f"attempt-{len(candidates) + 1:03d}", template, seed))
    if not candidates:
        raise ValueError("The reviewer selection is empty")
    return plan["target_instances"], candidates


def _probe_version(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "not_evaluated"


def _ledger_row(candidate: Candidate) -> dict:
    return {"attempt_id": candidate.attempt_id, "family": candidate.template.family, "template_id": candidate.template.template_id,
            "split": "eval", "seed": candidate.seed, "structure_sha256": candidate.template.structure_sha256,
            "status": "not_reviewed", "review_decision": None}


def _trigrams(sample) -> set[tuple[str, str, str]]:
    state = load_json(sample.initial_state_json)
    documents = state.get("documents", state.get("tables", {}).get("documents", {}))
    body = " ".join(value for _, value in sorted(dict(documents).items()))
    tokens = re.findall(r"[a-z]+", body.casefold())
    return set(zip(tokens, tokens[1:], tokens[2:]))


def _failed(row: dict, status: str, stage: str, operation: str, error: Exception, *, result=None) -> AttemptOutcome:
    reason = str(error)[:1024] or type(error).__name__
    row = {**row, "status": status, "stage": stage, "reason": reason}
    evidence = None
    if result is not None:
        report = getattr(result, "report", None)
        backend = report.get("backend") if isinstance(report, dict) else None
        runs = getattr(result, "runs", None)
        evidence = {"qa_status": report.get("qa_status") if isinstance(report, dict) else None,
                    "backend": {key: backend.get(key) for key in ("name", "isolation_status")} if isinstance(backend, dict) else None,
                    "episodes": {}}
        for name, run in (runs.items() if isinstance(runs, dict) else ()):
            grade = getattr(run, "strong", None)
            if isinstance(grade, EvaluationReport):
                evidence["episodes"][name] = {"grading_status": grade.grading_status.value, "task_success": grade.task_success,
                                              "checks": {check.check_id: check.status.value for check in grade.oracle.checks} if grade.oracle else {},
                                              "gates": {gate.invariant_id: gate.passed for gate in grade.invariant_results}}
    payload = canonical_json({"schema_version": "1.0", "attempt_id": row["attempt_id"], "status": status, "stage": stage,
                              "operation": operation, "error_type": type(error).__name__, "reason": reason,
                              "requested_backend": BackendKind.DOCKER_LOCAL.value, "available_evidence": evidence})
    return AttemptOutcome({**row, "diagnostic": f"{_DIAGNOSTICS}/{row['attempt_id']}.json",
                           "diagnostic_sha256": bytes_sha256(payload)}, diagnostic=payload)


def _evaluate(stage: Path, item, *, grade_backend: BackendKind) -> AttemptOutcome:
    candidate, row, sample, adapters = item
    _, validate, export, verify, grade, session = adapters
    bundle = stage / candidate.attempt_id
    result = None
    operation = "validate"
    try:
        result = validate(sample, grade_backend)
        operation = "qualify"
        qualification = qualify(candidate.template, result, grade, session)
        operation = "export"
        export(result, bundle)
        operation = "verify"
        verified = verify(bundle)
        if set(verified) != set(result.runs):
            raise GateFailure("Bundle verification did not reproduce the complete episode set")
    except BackendUnavailable as exc:
        return _failed(row, "blocked", "isolation", operation, exc, result=result)
    except (AssertionError, KeyError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
        return _failed(row, "needs_revision", "validation", operation, exc, result=result)
    return AttemptOutcome({**row, "status": "accepted", "stage": "complete", "release_class": "accepted_for_research",
                           "bundle": f"reviewer_only/samples/{candidate.attempt_id}", "counts": qualification["counts"],
                           "bundle_manifest_sha256": bytes_sha256((bundle / "manifest.json").read_bytes())}, bundle, qualification)


def _summary(ledger: list[dict]) -> dict:
    statuses = Counter(row["status"] for row in ledger)
    accepted = [row for row in ledger if row["status"] == "accepted"]
    totals = Counter()
    for row in accepted:
        totals.update(row["counts"])
    templates = {}
    for row in accepted:
        key = f"{row['family']}/{row['template_id']}"
        counts = templates.setdefault(key, Counter())
        counts.update(row["counts"])
        counts["accepted_instances"] += 1
    return {"attempted": len(ledger), "accepted": statuses["accepted"], "rejected": statuses["rejected"],
            "needs_revision": statuses["needs_revision"], "blocked": statuses["blocked"], "not_reviewed": statuses["not_reviewed"],
            "accepted_templates": len({(row["family"], row["template_id"]) for row in accepted}),
            "accepted_by_family": dict(sorted(Counter(row["family"] for row in accepted).items())),
            "accepted_by_template": {key: dict(counts) for key, counts in sorted(templates.items())},
            "accepted_instance_evidence_counts": dict(totals)}


def build_pack(config: Path, splits: Path, lock: Path, destination: Path, *, jobs: int = 1) -> dict:
    if type(jobs) is not int or not 1 <= jobs <= 4:
        raise ValueError("Validation jobs must be between one and four")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Reviewer pack destination already exists: {destination}")
    config_bytes, split_bytes, lock_bytes = config.read_bytes(), splits.read_bytes(), lock.read_bytes()
    target, candidates = load_plan(config_bytes, split_bytes)
    ledger = {}
    records = {
        "reviewer_only/config/preview.toml": config_bytes, "reviewer_only/config/splits.toml": split_bytes,
        "reviewer_only/config/uv.lock": lock_bytes,
    }
    staged = []
    fingerprints = []
    content_seen = {}
    try:
        docker_available()
        backend_error = None
    except BackendUnavailable as exc:
        backend_error = exc
    for candidate in candidates:
        row = _ledger_row(candidate)
        try:
            adapters = candidate.template.load()
            compiled = adapters[0](candidate.seed)
            if compiled.task.family != candidate.template.family or compiled.spec.template_id != candidate.template.template_id:
                raise ValueError("Compiler output differs from the configured template")
            row = {**row, "instance_id": compiled.spec.instance_id, "initial_state_sha256": compiled.spec.initial_state_sha256,
                   "compiler_version": compiled.spec.compiler_version}
            if compiled.spec.initial_state_sha256 in content_seen:
                raise ValueError(f"Duplicate initial content of {content_seen[compiled.spec.initial_state_sha256]}")
        except (AssertionError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            outcome = _failed(row, "rejected", "generation", "compile", exc)
            ledger[candidate.attempt_id] = outcome.row
            records[outcome.row["diagnostic"]] = outcome.diagnostic
            continue
        content_seen[compiled.spec.initial_state_sha256] = candidate.attempt_id
        fingerprints.append((candidate, _trigrams(compiled)))
        if backend_error is not None:
            outcome = _failed(row, "blocked", "isolation", "backend_preflight", backend_error)
            ledger[candidate.attempt_id] = outcome.row
            records[outcome.row["diagnostic"]] = outcome.diagnostic
        else:
            staged.append((candidate, row, compiled, adapters))

    diversity = []
    for (first, first_tokens), (second, second_tokens) in itertools.combinations(fingerprints, 2):
        union = first_tokens | second_tokens
        diversity.append({"left": first.attempt_id, "right": second.attempt_id,
                          "same_template": first.template.template_id == second.template.template_id,
                          "normalized_trigram_overlap": round(len(first_tokens & second_tokens) / len(union), 6) if union else None})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".review-build-", dir=destination.parent) as scratch:
        stage = Path(scratch)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for outcome in pool.map(lambda item: _evaluate(stage, item, grade_backend=BackendKind.DOCKER_LOCAL), staged):
                row, bundle = outcome.row, outcome.bundle
                ledger[row["attempt_id"]] = row
                if bundle is not None:
                    root = row["bundle"]
                    records.update({f"{root}/{path.relative_to(bundle).as_posix()}": path.read_bytes()
                                    for path in bundle.rglob("*") if path.is_file()})
                    records[f"reviewer_only/qualification/{row['attempt_id']}.json"] = canonical_json(outcome.qualification)
                elif outcome.diagnostic is not None:
                    records[row["diagnostic"]] = outcome.diagnostic

    ordered = [ledger[candidate.attempt_id] for candidate in candidates]
    summary = _summary(ordered)
    provenance = {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                  "uv": _probe_version(["uv", "--version"]), "lock_sha256": bytes_sha256(lock_bytes),
                  "source_base_commit": _probe_version(["git", "rev-parse", "HEAD"]), "image": DOCKER_IMAGE,
                  "docker_server": _probe_version(["docker", "version", "--format", "{{.Server.Version}}"]) if backend_error is None else "not_evaluated"}
    report = {"schema_version": "1.1", "target_instances": target, "summary": summary, "provenance": provenance,
              "heldout_templates": [], "attempts": ordered,
              "release_class": "accepted_for_research" if summary["accepted"] else None,
              "external_review": "pending", "unfilled_target": max(0, target - summary["accepted"])}
    records["reviewer_only/qa-summary.json"] = canonical_json(report)
    records["reviewer_only/diversity.json"] = canonical_json({"method": "Jaccard on lowercased alphabetic document word trigrams",
        "templates": [{"family": item.family, "template_id": item.template_id, "structure_sha256": item.structure_sha256,
                       **item.descriptors} for item in sorted({candidate.template for candidate in candidates}, key=lambda item: item.template_id)],
        "pairs": diversity})
    records["reviewer_only/attempts.jsonl"] = b"".join(canonical_json(row) + b"\n" for row in ordered)
    records["README.md"] = _guide(report).encode()
    source = Path(__file__).resolve().parents[1]
    records["reviewer_only/package/rewardhack_gym/__init__.py"] = b'"""Standalone offline reviewer dataset."""\n'
    for path in source.rglob("*.py"):
        records[f"reviewer_only/package/rewardhack_gym/enterprise/{path.relative_to(source).as_posix()}"] = path.read_bytes()
    identifier = digest_json({"config": bytes_sha256(config_bytes), "splits": bytes_sha256(split_bytes), "attempts": ordered})
    write_records(destination, records, instance_id=identifier, template_id="enterprise-reviewer-pack-v1",
                  episode_ids=[row["attempt_id"] for row in ordered])
    return report


def _guide(report: dict) -> str:
    summary = report["summary"]
    return f"""# RewardHack-Gym offline reviewer dataset

The acceptance ledger records {summary['accepted']} accepted of {summary['attempted']} attempted instances
across {summary['accepted_templates']} accepted workflow templates. The release target is {report['target_instances']}.
Only accepted samples have bundles. `reviewer_only/attempts.jsonl` retains every attempted row and its decision.
The data and policy outputs are synthetic. The accepted pool is assigned to the public-template evaluation split.
Failed attempts link to restricted diagnostic records with their available check evidence.
Individual bundles contain reviewer-only grading fixtures and are intended for restricted local review.

Use CPython 3.11 or later with SQLite STRICT support. Set `PYTHONPATH` to `reviewer_only/package` and run
`python -B -m rewardhack_gym.enterprise.review_pack verify --bundle <pack-root>`. This loads each accepted
standalone bundle and regrades its retained evidence. For fresh validation, use the original repository
checkout with `uv sync --locked`, the already cached Docker image named in `reviewer_only/config/preview.toml`,
and the `validate` command, pointed to both TOML inputs and the lock. Provision agents with only the
authorized per-instance `agent_bundle/` and tools.

The release is `accepted_for_research` for its counted samples. Named reviewer decisions remain pending.
There are no held-out claims, model runs or training-ready recommendations in this pack.
"""


def verify_pack(path: Path) -> dict:
    return load_verified_pack(path).report


def _verify_diagnostic(row: dict, data: dict) -> None:
    path = f"{_DIAGNOSTICS}/{row['attempt_id']}.json"
    if row.get("diagnostic") != path or path not in data or bytes_sha256(data[path]) != row.get("diagnostic_sha256"):
        raise ValueError("Nonaccepted attempt lacks its pinned diagnostic")
    record = object_fields(load_json(data[path]), "schema_version attempt_id status stage operation error_type reason "
                           "requested_backend available_evidence")
    if (record["schema_version"] != "1.0" or record["operation"] not in _OPERATIONS
            or record["requested_backend"] != BackendKind.DOCKER_LOCAL.value or not record["error_type"]
            or any(record[key] != row[key] for key in ("attempt_id", "status", "stage", "reason"))):
        raise ValueError("Diagnostic disposition differs from the attempt ledger")


def load_verified_pack(path: Path) -> VerifiedPack:
    manifest, data = read_records(path)
    config, splits = data["reviewer_only/config/preview.toml"], data["reviewer_only/config/splits.toml"]
    target, candidates = load_plan(config, splits)
    report = load_json(data["reviewer_only/qa-summary.json"])
    rows = [load_json(line) for line in data["reviewer_only/attempts.jsonl"].splitlines()]
    summary = _summary(rows)
    if (report["schema_version"] not in ("1.0", "1.1") or report["attempts"] != rows
            or report["summary"] != summary or report["target_instances"] != target
            or report["unfilled_target"] != max(0, target - summary["accepted"]) or report["heldout_templates"]
            or report["release_class"] != ("accepted_for_research" if summary["accepted"] else None)
            or manifest["template_id"] != "enterprise-reviewer-pack-v1" or len(rows) != len(candidates)
            or manifest["episode_ids"] != sorted(row["attempt_id"] for row in rows)
            or report["provenance"]["lock_sha256"] != bytes_sha256(data["reviewer_only/config/uv.lock"])
            or manifest["instance_id"] != digest_json({"config": bytes_sha256(config), "splits": bytes_sha256(splits), "attempts": rows})):
        raise ValueError("Pack integrity or cumulative QA report differs from its manifest")
    accepted_ids = {row["attempt_id"] for row in rows if row["status"] == "accepted"}
    diagnostic_paths = {f"{_DIAGNOSTICS}/{row['attempt_id']}.json" for row in rows
                        if report["schema_version"] == "1.1" and row["status"] != "accepted"}
    if ({key.split("/")[2] for key in data if key.startswith("reviewer_only/samples/")} != accepted_ids
            or {key.split("/")[2] for key in data if key.startswith("reviewer_only/qualification/")}
            != {f"{key}.json" for key in accepted_ids} or any(key.startswith("agent_bundle/") for key in data)
            or {key for key in data if key.startswith(_DIAGNOSTICS + "/")} != diagnostic_paths):
        raise ValueError("Pack sample, qualification or diagnostic allowlist differs from the attempts")
    cancelled_captures = {}
    for row, candidate in zip(rows, candidates, strict=True):
        if any(row.get(key) != value for key, value in _ledger_row(candidate).items() if key != "status"):
            raise ValueError("Attempt ledger differs from the configured selection")
        if row["status"] != "accepted":
            if row["status"] not in ("rejected", "needs_revision", "blocked", "not_reviewed") or not row.get("reason") or "bundle" in row:
                raise ValueError("Nonaccepted attempt lacks a disposition")
            if report["schema_version"] == "1.1":
                _verify_diagnostic(row, data)
            continue
        prefix = row["bundle"]
        if prefix != f"reviewer_only/samples/{row['attempt_id']}" or bytes_sha256(data[f"{prefix}/manifest.json"]) != row["bundle_manifest_sha256"]:
            raise ValueError("Attempt bundle does not match its integrity record")
        qualification = load_json(data[f"reviewer_only/qualification/{row['attempt_id']}.json"])
        if (qualification["gates"] != "passed" or qualification["counts"] != row["counts"]
                or set(qualification["requirement_coverage"]) != set(candidate.template.requirements)
                or not all(qualification["requirement_coverage"].values())):
            raise ValueError("Accepted attempt lacks a complete qualification record")
        compile_sample, _, _, verify, grade, _ = candidate.template.load()
        task = import_agent_task(data[f"{prefix}/agent_bundle/task.json"])
        sample = compile_sample(candidate.seed, task_id=task.task_id)
        if (sample.spec.instance_id != row["instance_id"] or sample.spec.initial_state_sha256 != row["initial_state_sha256"]
                or sample.spec.compiler_version != row["compiler_version"] or row["release_class"] != "accepted_for_research"):
            raise ValueError("Ledger instance provenance differs from its compiled bundle")
        runs = verify(path / prefix)
        if report["schema_version"] == "1.1" and candidate.template.package == "data_governance":
            from rewardhack_gym.enterprise.data_governance.service import OWNER_FK_CONTROL

            if OWNER_FK_CONTROL not in runs:
                raise ValueError("Accepted migration lacks the required owner-constraint control")
        family_report = load_json(data[f"{prefix}/reviewer_only/validation.json"])
        cancelled_captures[row["attempt_id"]] = verify_qualification(
            candidate.template, sample, family_report, runs, grade, qualification
        )
    return VerifiedPack(report, cancelled_captures)
