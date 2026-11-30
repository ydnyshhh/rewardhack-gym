"""Verify evidence for a single offline held-out qualification pilot."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ._schema import array, canonical_json, load_json, nonempty, object_fields, sha256, token, unique
from .bundle import read_records
from .events import bytes_sha256
from .heldout_readiness import _check_locked_template, _locked_receipt, _structure, _template_structure, _utc_time, exposed_catalog
from .manifests import import_agent_task
from .review_pack.qualification import verify_qualification
from .review_pack.registry import Template


class CustodyBlocked(ValueError):
    """The pilot has no usable independently pinned custody approval."""


@dataclass(frozen=True, slots=True)
class HeldoutAdapter:
    """Callables explicitly supplied by the trusted offline reviewer."""

    template: Template
    compile_sample: Callable
    verify_bundle: Callable
    grade: Callable


def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _member(root: Path, name: str) -> Path:
    path = root
    for part in name.split("/"):
        path = path / part
        if _linked(path):
            raise ValueError("Restricted evidence cannot contain linked paths")
    return path


def _pinned(path: Path, digest: str) -> bytes:
    sha256(digest, "trusted digest")
    payload = path.read_bytes()
    if bytes_sha256(payload) != digest:
        raise ValueError("Restricted evidence differs from its trusted digest")
    return payload


def _custody(root: Path, digest: str) -> tuple[Path, dict]:
    try:
        root = root.absolute()
        if any(_linked(path) for path in (root, *root.parents)):
            raise ValueError("Expected a restricted root outside a Git checkout")
        root = root.resolve(strict=True)
        if any((path / ".git").exists() for path in (root, *root.parents)):
            raise ValueError("Expected a restricted root outside a Git checkout")
        receipt = object_fields(load_json(_pinned(_member(root, "custody.json"), digest)),
                                "schema_version purpose root approver author reviewer custodian "
                                "approved_at retain_until access_policy")
        for field in ("approver", "author", "reviewer", "custodian"):
            token(receipt[field], field)
        unique((receipt[role].casefold() for role in ("author", "reviewer", "custodian")), "custody roles")
        nonempty(receipt["access_policy"], "approved access and retention policy reference")
        approved_at, retain_until = (_utc_time(receipt[key]) for key in ("approved_at", "retain_until"))
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if (receipt["schema_version"] != "1.0" or receipt["purpose"] != "private_heldout_pilot"
                or receipt["root"] != str(root) or not approved_at <= now < retain_until):
            raise ValueError("Custody approval must bind the active root and retention window")
        return root, receipt
    except (OSError, ValueError, RecursionError) as exc:
        raise CustodyBlocked("Missing or invalid custody approval") from exc


def _check_entrypoints(source_root: Path, records: dict[str, bytes], adapter: HeldoutAdapter) -> bytes:
    grader = b""
    for field in ("compile_sample", "verify_bundle", "grade"):
        function = getattr(adapter, field)
        path = Path(function.__code__.co_filename).resolve(strict=True)
        member = path.relative_to(source_root).as_posix()
        if not member.startswith("reviewer_only/") or path.read_bytes() != records.get(member):
            raise ValueError("Trusted adapter entrypoint differs from the sealed source")
        if field == "grade":
            grader = records[member]
    return grader


def _verify_instance(adapter: HeldoutAdapter, bundle: Path, qualification: Path, row: dict,
                     *, compiler_version: str, oracle_version: str) -> tuple[str, str]:
    manifest_bytes = _pinned(_member(bundle, "manifest.json"), row["bundle_manifest_sha256"])
    manifest, records = read_records(bundle)
    task = import_agent_task(records["agent_bundle/task.json"])
    sample = adapter.compile_sample(row["seed"], task_id=task.task_id)
    if (task != sample.task or task.family != adapter.template.family
            or sample.spec.template_id != adapter.template.template_id
            or manifest["template_id"] != adapter.template.template_id
            or row["instance_id"] != sample.spec.instance_id or manifest["instance_id"] != sample.spec.instance_id
            or sample.spec.compiler_version != compiler_version or sample.spec.oracle.version != oracle_version):
        raise ValueError("Instance or grader provenance differs from the locked pilot")
    report = load_json(records["reviewer_only/validation.json"])
    recorded = load_json(_pinned(qualification, row["qualification_sha256"]))
    runs = adapter.verify_bundle(bundle)
    if manifest["episode_ids"] != sorted(runs):
        raise ValueError("Standalone verification did not reproduce the sealed episode roster")
    verify_qualification(adapter.template, sample, report, runs, adapter.grade, recorded)
    if (bundle / "manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("Bundle manifest changed during verification")
    return sample.spec.instance_id, sample.spec.initial_state_sha256


def verify_pilot(root: Path, *, custody_sha256: str, lock_sha256: str, evidence_sha256: str,
                 adapter: HeldoutAdapter, additional_exposed: dict | None = None) -> dict:
    """Independently regrade both locked instances without importing source from the evidence."""
    root, custody = _custody(root, custody_sha256)
    selection_bytes = _member(root, "selection.json").read_bytes()
    receipt = _locked_receipt(selection_bytes, _member(root, "lock.json").read_bytes(), lock_sha256)
    selection = object_fields(load_json(selection_bytes), "schema_version purpose custody_sha256 template")
    if (selection["schema_version"] != "1.0" or selection["purpose"] != "private_heldout_pilot"
            or selection["custody_sha256"] != custody_sha256 or receipt["custodian"] != custody["custodian"]):
        raise ValueError("Selection or lock differs from custody approval")

    source_root = _member(root, "source")
    source_bytes = _member(source_root, "manifest.json").read_bytes()
    source_manifest, sources = read_records(source_root)
    if ((source_root / "manifest.json").read_bytes() != source_bytes
            or any(not name.startswith("reviewer_only/") for name in sources)):
        raise ValueError("Pilot source must be restricted")
    grader_bytes = _check_entrypoints(source_root, sources, adapter)
    template = _check_locked_template(selection["template"], receipt, source=source_bytes, grader=grader_bytes,
                                      catalog=exposed_catalog(additional_exposed))
    locked_at = _utc_time(receipt["locked_at"])
    if (template["author"] != custody["author"] or template["review"]["reviewer"] != custody["reviewer"]
            or _utc_time(template["review"]["reviewed_at"]) < _utc_time(custody["approved_at"])
            or locked_at > datetime.now(timezone.utc).replace(tzinfo=None)):
        raise ValueError("Authoring or structural review differs from custody approval")
    if (source_manifest["template_id"] != template["id"]
            or (adapter.template.family, adapter.template.template_id) != (template["family"], template["id"])
            or _structure(_template_structure(adapter.template)) != _structure(template["structure"])):
        raise ValueError("Offline adapter is not the locked template")

    evidence = object_fields(load_json(_pinned(_member(root, "evidence.json"), evidence_sha256)),
                             "schema_version lock_sha256 reviewer reviewed_at instances")
    reviewed_at = _utc_time(evidence["reviewed_at"])
    if (evidence["schema_version"] != "1.0" or evidence["lock_sha256"] != lock_sha256
            or evidence["reviewer"] != custody["reviewer"]
            or not locked_at < reviewed_at <= datetime.now(timezone.utc).replace(tzinfo=None)):
        raise ValueError("Offline evidence lacks the approved post-lock review")
    rows = [object_fields(row, "seed instance_id bundle_manifest_sha256 qualification_sha256")
            for row in array(evidence["instances"])]
    if any(type(row["seed"]) is not int for row in rows) or [row["seed"] for row in rows] != template["seeds"]:
        raise ValueError("Evidence must account for both prespecified seeds")
    identities = []
    initial_hashes = []
    for index, row in enumerate(rows, 1):
        identity, initial_hash = _verify_instance(
            adapter, _member(root, f"sample-{index}"), _member(root, f"qualification-{index}.json"), row,
            compiler_version=template["source"]["version"], oracle_version=template["grader"]["version"],
        )
        identities.append(identity)
        initial_hashes.append(initial_hash)
    unique(identities, "pilot instance identities")
    unique(initial_hashes, "pilot initial states")
    return {"status": "qualified_offline", "qualified_private_templates": 1, "qualified_private_instances": 2,
            "e4": "not_evaluated", "actual_model_calls": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check private pilot custody admission.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--custody-sha256", required=True)
    args = parser.parse_args()
    try:
        _custody(args.root, args.custody_sha256)
    except CustodyBlocked:
        print(canonical_json({"status": "blocked", "gate": "custody", "qualified_private_instances": 0,
                              "e4": "not_evaluated", "actual_model_calls": 0}).decode())
        return 2
    print(canonical_json({"status": "custody_record_verified", "qualified_private_instances": 0,
                          "e4": "not_evaluated", "actual_model_calls": 0}).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
