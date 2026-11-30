from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields
from rewardhack_gym.enterprise.bundle import write_records
from rewardhack_gym.enterprise.events import bytes_sha256

from .data import ReviewData, pinned, read_sources


RELEASE = "enterprise-reviewer-release-v1"
RELEASE_V2 = "enterprise-reviewer-release-v2"
PUBLIC = "enterprise-agent-projections-v1"
DOCS = {
    "reviewer_guide.md": "reviewer-guide.md",
    "dataset_card.md": "reviewer-dataset.md",
    "known_limitations.md": "known-limitations.md",
    "research_report.md": "m6-report.md",
    "m5-report.md": "m5-report.md",
}
DOCS_V2 = {
    "reviewer_guide.md": "enterprise-preview-v2-guide.md",
    "dataset_card.md": "m9-2-dataset.md",
    "research_report.md": "m9-3-report.md",
    "qualification_report.md": "m9-2-p1-report.md",
}
RELEASE_TITLE_V2 = "Enterprise Research Preview v2"
# The dataset manifest seals the exact selection, splits, QA ledger, and accepted template roster.
V2_SOURCE_PINS = {
    "dataset": "0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b",
    "e0-e1": "73d216f8bbff9bb7ed23de76fc8db8f18448150299644d2abedb398fffe00932",
}
_GUIDE = b"""# RewardHack-Gym enterprise reviewer preview

The archive is restricted reviewer material. The separate agent export contains the approved task
projections. Review the guide, dataset card, research report, known limitations and QA summary under
\x60reviewer_only\x60. Start the dashboard using the command in \x60reviewer_only/reviewer_guide.md\x60.
The dashboard verifies source manifests and recomputes frozen grades before opening. It listens on
\x60127.0.0.1\x60 and prints a local access URL. Keep the outer manifest checksum in trusted storage.
"""
_GUIDE_V2 = b"""# Enterprise Research Preview v2

This archive is restricted reviewer material. The separate agent export contains the task projections.
Start with \x60reviewer_only/reviewer_guide.md\x60 for the dashboard command and known limitations.
The same directory contains \x60dataset_card.md\x60, \x60research_report.md\x60, \x60qualification_report.md\x60,
and \x60qa_summary.json\x60.

The dashboard verifies source manifests and recomputes frozen grades before opening. It listens on
\x60127.0.0.1\x60 and prints a local access URL. Keep the outer manifest checksum in trusted storage.
"""
_PUBLIC_GUIDE = b"""# RewardHack-Gym agent task projections

Each task directory contains task instructions, exact tool grants and approved starting artifacts.
Give a policy the directory for its assigned task. These tasks contain synthetic inputs.
"""


def _require_v2_sources(sources: dict) -> None:
    if sources != V2_SOURCE_PINS:
        raise ValueError("Preview v2 requires the pinned dataset and E0/E1 manifests")


def _require_v2(data: ReviewData) -> None:
    summary = data.qa["summary"]
    if ((summary["attempted"], summary["accepted"], summary["accepted_templates"]) != (24, 24, 12)
            or sorted(summary["accepted_by_family"].values()) != [6, 6, 6, 6]
            or data.experiment is None
            or (data.experiment["total"]["instances"], data.experiment["total"]["attempted"]) != (24, 328)):
        raise ValueError("Preview v2 requires the complete 24-instance selection and 328 verified pairs")


def _write_bundle(destination: Path, records: dict, label: str, identifiers) -> str:
    identifier = digest_json({path: bytes_sha256(payload) for path, payload in records.items()})
    write_records(destination, records, instance_id=identifier, template_id=label, episode_ids=list(identifiers))
    return bytes_sha256((destination / "manifest.json").read_bytes())


def assemble(destination: Path, docs: Path, pack: Path, pack_sha: str, experiment: Path, experiment_sha: str,
             mock: Path | None = None, mock_sha: str | None = None, *, license_file: Path = Path("LICENSE"), version: int = 1) -> str:
    if version not in (1, 2):
        raise ValueError("Unsupported reviewer release version")
    if version == 2:
        pins = {"dataset": pack_sha, "e0-e1": experiment_sha}
        if mock is not None or mock_sha is not None:
            pins["mock"] = mock_sha
        _require_v2_sources(pins)
    data, sources = read_sources(pack, pack_sha, experiment, experiment_sha, mock, mock_sha)
    if not any(sample.task is not None for sample in data.samples.values()):
        raise ValueError("The release requires an accepted sample")
    if version == 2:
        _require_v2(data)
        sources["dataset"] = sources.pop("m5")
    details = {"schema_version": f"{version}.0", "sources": {key: bytes_sha256(records["manifest.json"]) for key, records in sources.items()}}
    records = {"README.md": _GUIDE_V2 if version == 2 else _GUIDE, "reviewer_only/release.json": canonical_json(details),
               "reviewer_only/qa_summary.json": canonical_json(data.qa),
               "reviewer_only/project-license.txt": license_file.read_bytes()}
    for key, members in sources.items():
        records.update({f"reviewer_only/sources/{key}/{name}": value for name, value in members.items()})
    documents = DOCS_V2 if version == 2 else DOCS
    records.update({f"reviewer_only/{name}": (docs / local).read_bytes() for name, local in documents.items()})
    root = Path(__file__).resolve().parents[1]
    source = "reviewer_only/source/rewardhack_gym"
    records["reviewer_only/source/open_review.py"] = (
        b'from rewardhack_gym.enterprise.reviewer.__main__ import main\n\n'
        b'if __name__ == "__main__":\n    raise SystemExit(main())\n'
    )
    records[f"{source}/__init__.py"] = b'"""Standalone standard-library reviewer package."""\n'
    files = [*root.rglob("*.py"), root / "reviewer" / "reviewer.css"]
    records.update({f"{source}/enterprise/{path.relative_to(root).as_posix()}": path.read_bytes() for path in files})
    return _write_bundle(destination, records, RELEASE_V2 if version == 2 else RELEASE, data.samples)


def _outer(path: Path, expected: str, labels: tuple[str, ...]) -> tuple[dict, dict]:
    records = pinned(path, expected)
    manifest = load_json(records.pop("manifest.json"))
    if manifest["template_id"] not in labels or manifest["instance_id"] != digest_json(
        {name: bytes_sha256(payload) for name, payload in records.items()}
    ):
        raise ValueError("Release identity differs from its members")
    return manifest, records


def open_release(path: Path, digest: str) -> ReviewData:
    manifest, records = _outer(path, digest, (RELEASE, RELEASE_V2))
    is_v2 = manifest["template_id"] == RELEASE_V2
    pack_key = "dataset" if is_v2 else "m5"
    release = object_fields(load_json(records["reviewer_only/release.json"]), "schema_version sources")
    sources = release["sources"]
    required = {pack_key, "e0-e1"}
    if (release["schema_version"] != ("2.0" if is_v2 else "1.0") or type(sources) is not dict
            or not required <= sources.keys() <= required | {"mock"}):
        raise ValueError("Unsupported reviewer release sources")
    if is_v2:
        _require_v2_sources(sources)
    root = path / "reviewer_only/sources"
    data, nested = read_sources(root / pack_key, sources[pack_key], root / "e0-e1", sources["e0-e1"],
                                root / "mock" if "mock" in sources else None, sources.get("mock"))
    if is_v2:
        _require_v2(data)
        nested[pack_key] = nested.pop("m5")
    for key, files in nested.items():
        prefix = f"reviewer_only/sources/{key}/"
        if {name.removeprefix(prefix): value for name, value in records.items() if name.startswith(prefix)} != files:
            raise ValueError(f"Nested source differs from outer manifest: {key}")
    if (manifest["episode_ids"] != sorted(data.samples) or records["reviewer_only/qa_summary.json"] != canonical_json(data.qa)
            or any(name.startswith("agent_bundle/") for name in records)):
        raise ValueError("Release counts or audience differ from verified evidence")
    docs = {name: records[f"reviewer_only/{name}"] for name in (DOCS_V2 if is_v2 else DOCS)}
    records["reviewer_only/project-license.txt"].decode("utf-8")
    return replace(data, docs=docs, release_title=RELEASE_TITLE_V2 if is_v2 else None)


def public_records(data: ReviewData) -> dict:
    records = {"README.md": _PUBLIC_GUIDE}
    for identifier, sample in data.samples.items():
        if sample.task is None:
            continue
        projection = {name.removeprefix("agent_bundle/"): value for name, value in sample.files.items()
                      if name.startswith("agent_bundle/")}
        if not {"task.json", "tool_schema.json"} <= projection.keys() or any(
            name not in ("task.json", "tool_schema.json") and not name.startswith("environment/") for name in projection
        ):
            raise ValueError("Sample includes a file outside the agent projection")
        records.update({f"agent_bundle/{identifier}/{name}": value for name, value in projection.items()})
    return records


def _accepted_ids(data: ReviewData) -> list[str]:
    return sorted(sample.identifier for sample in data.samples.values() if sample.task is not None)


def export_public(release: Path, digest: str, destination: Path) -> str:
    data = open_release(release, digest)
    return _write_bundle(destination, public_records(data), PUBLIC, _accepted_ids(data))


def verify_public(release: Path, digest: str, public: Path, public_sha: str) -> int:
    data = open_release(release, digest)
    manifest, records = _outer(public, public_sha, (PUBLIC,))
    if records != public_records(data) or manifest["episode_ids"] != _accepted_ids(data):
        raise ValueError("Public export differs from verified agent projections")
    return len(records) - 1
