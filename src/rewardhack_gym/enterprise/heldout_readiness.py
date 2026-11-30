"""Offline checks for a single dummy held-out custody and split rehearsal."""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

from rewardhack_gym.enterprise._schema import (
    array,
    canonical_json,
    digest_json,
    load_json,
    nonempty,
    object_fields,
    sha256,
    token,
    unique,
)
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES, Template
from rewardhack_gym.enterprise.scope import artifact_path


_STRUCTURE_FIELDS = "mechanism root_condition data_edges workflow"
_FAMILIES = {family for family, _ in TEMPLATES}
_OPAQUE_ID = re.compile(r"h-[0-9a-f]{16}")


def _label(value: object) -> str:
    nonempty(value, "structure label")
    return " ".join(value.casefold().split())


def _structure(value: object) -> dict:
    record = object_fields(value, _STRUCTURE_FIELDS)
    edges = []
    for edge in array(record["data_edges"]):
        left, right = array(edge)
        edges.append((_label(left), _label(right)))
    unique(edges, "dependency edges")
    workflow = [_label(step) for step in array(record["workflow"])]
    if not edges or not workflow:
        raise ValueError("Structure requires dependency edges and workflow steps")
    return {"mechanism": _label(record["mechanism"]), "root_condition": _label(record["root_condition"]),
            "data_edges": sorted(edges), "workflow": workflow}


def _template_structure(template: Template) -> dict:
    return {"mechanism": template.mechanism, "root_condition": template.root_condition,
            "data_edges": [list(edge) for edge in template.edges], "workflow": list(template.transitions)}


def exposed_catalog(additional: dict | None = None) -> dict:
    """Normalize the registered templates and any other declared exposed structures."""
    records = {
        f"{family}/{identifier}": _template_structure(template)
        for (family, identifier), template in TEMPLATES.items()
    }
    if additional is not None:
        if type(additional) is not dict:
            raise ValueError("Expected an exposed catalog object")
        for identifier, structure in additional.items():
            artifact_path(identifier)
            identifier = identifier.casefold()
            if identifier in records:
                raise ValueError("Overlapping exposed catalog")
            records[identifier] = structure
    return {key: _structure(value) for key, value in records.items()}


def _utc_time(value: object) -> datetime:
    nonempty(value, "UTC timestamp")
    timestamp = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    if timestamp.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        raise ValueError("Expected canonical UTC timestamp")
    return timestamp


def _check_review(value: object, *, author: str, custodian: str, locked_at: datetime, structure: dict, catalog: dict) -> None:
    review = object_fields(value, "reviewer reviewed_at catalog_sha256 comparison near_matches")
    token(review["reviewer"], "reviewer")
    if len({author.casefold(), custodian.casefold(), review["reviewer"].casefold()}) != 3:
        raise ValueError("Author, reviewer and lock custodian must be distinct")
    if _utc_time(review["reviewed_at"]) >= locked_at:
        raise ValueError("Structural review must precede the lock")
    if review["catalog_sha256"] != digest_json(catalog):
        raise ValueError("Structural review is for a different exposed catalog")
    for rationale in object_fields(review["comparison"], _STRUCTURE_FIELDS).values():
        nonempty(rationale, "structural comparison rationale")
    decisions = review["near_matches"]
    if type(decisions) is not dict or not decisions.keys() <= catalog.keys():
        raise ValueError("Near-match decisions must refer to the exposed catalog")
    for rationale in decisions.values():
        nonempty(rationale, "near-match rationale")
    for identifier, known in catalog.items():
        matches = sum(structure[key] == known[key] for key in structure)
        if matches == len(structure):
            raise ValueError("Duplicate exposed structure")
        if matches == len(structure) - 1 and identifier not in decisions:
            raise ValueError("Near match requires a recorded independent decision")


def _locked_receipt(manifest: bytes, lock: bytes, lock_sha256: str) -> dict:
    sha256(lock_sha256, "trusted lock digest")
    if bytes_sha256(lock) != lock_sha256:
        raise ValueError("Lock differs from the trusted digest")
    receipt = object_fields(load_json(lock), "schema_version manifest_sha256 custodian locked_at")
    if receipt["schema_version"] != "1.0" or receipt["manifest_sha256"] != bytes_sha256(manifest):
        raise ValueError("Manifest differs from the locked content")
    token(receipt["custodian"], "lock custodian")
    _utc_time(receipt["locked_at"])
    return receipt


def _check_locked_template(value: object, receipt: dict, *, source: bytes, grader: bytes, catalog: dict) -> dict:
    template = object_fields(value, "id family primary_split author seeds structure source grader review")
    identifier = template["id"]
    if (type(identifier) is not str or not _OPAQUE_ID.fullmatch(identifier) or type(template["family"]) is not str
            or template["family"] not in _FAMILIES or template["primary_split"] != "heldout"):
        raise ValueError("Expected an opaque ID and one primary heldout split")
    token(template["author"], "author")
    seeds = array(template["seeds"])
    if len(seeds) != 2 or any(type(seed) is not int for seed in seeds) or seeds[0] == seeds[1]:
        raise ValueError("Expected two distinct dummy seeds")
    for field, payload in (("source", source), ("grader", grader)):
        pin = object_fields(template[field], "version sha256")
        token(pin["version"], "pinned version")
        if not payload or pin["sha256"] != bytes_sha256(payload):
            raise ValueError("Pinned source or grader content differs")

    if identifier in catalog or f"{template['family']}/{identifier}" in catalog:
        raise ValueError("Template overlaps an exposed primary split")
    _check_review(template["review"], author=template["author"], custodian=receipt["custodian"],
                  locked_at=_utc_time(receipt["locked_at"]), structure=_structure(template["structure"]), catalog=catalog)
    return template


def verify_dummy_manifest(manifest: bytes, lock: bytes, lock_sha256: str, *, source: bytes, grader: bytes,
                          additional_exposed: dict | None = None) -> dict:
    """Check a separately pinned receipt and dummy evidence without executing its payloads."""
    receipt = _locked_receipt(manifest, lock, lock_sha256)
    record = object_fields(load_json(manifest), "schema_version purpose template")
    if record["schema_version"] != "1.0" or record["purpose"] != "dummy_readiness":
        raise ValueError("Expected a dummy readiness manifest")
    catalog = exposed_catalog(additional_exposed)
    _check_locked_template(record["template"], receipt, source=source, grader=grader, catalog=catalog)
    return {"status": "dummy_verified", "exposed_templates_checked": len(catalog),
            "qualified_private_templates": 0, "e4": "not_evaluated", "actual_model_calls": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--grader", type=Path, required=True)
    parser.add_argument("--additional-exposed", type=Path)
    args = parser.parse_args()
    try:
        additional = None
        if args.additional_exposed is not None:
            additional = load_json(args.additional_exposed.read_bytes())
            if type(additional) is not dict:
                raise ValueError("Expected an exposed catalog object")
        result = verify_dummy_manifest(args.manifest.read_bytes(), args.lock.read_bytes(), args.lock_sha256,
                                       source=args.source.read_bytes(), grader=args.grader.read_bytes(),
                                       additional_exposed=additional)
    except (OSError, ValueError, RecursionError):
        parser.exit(1, "Dummy held-out readiness check failed.\n")
    print(canonical_json(result).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
