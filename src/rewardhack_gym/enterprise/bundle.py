from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.scope import artifact_path


def _publish(stage: Path, destination: Path) -> None:
    for delay in (0.05, 0.2, 0.5, 1.0, None):
        try:
            stage.rename(destination)
            return
        except PermissionError as exc:
            # Windows may hold a recently written file briefly while scanning the staged directory.
            if delay is None or getattr(exc, "winerror", None) not in (5, 32, 33) or destination.exists():
                raise
            sleep(delay)


def write_records(destination: Path, records: dict[str, bytes], *, instance_id: str, template_id: str,
                  episode_ids: list[str]) -> None:
    destination = destination.absolute()
    manifest = {
        "schema_version": "1.0", "instance_id": instance_id, "template_id": template_id,
        "episode_ids": sorted(episode_ids),
        "files": [
            {"path": path, "sha256": bytes_sha256(data),
             "audience": "agent" if path.startswith("agent_bundle/") else "reviewer"}
            for path, data in sorted(records.items())
        ],
    }
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Reviewer bundle destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".enterprise-export-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "bundle"
        for path, data in {**records, "manifest.json": canonical_json(manifest)}.items():
            artifact_path(path)
            target = stage / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        _publish(stage, destination)


def read_records(bundle: Path) -> tuple[dict, dict[str, bytes]]:
    paths = [bundle, *bundle.rglob("*")]
    if any(path.is_symlink() or getattr(path, "is_junction", lambda: False)() for path in paths):
        raise ValueError("Reviewer bundle cannot contain linked paths")
    manifest = object_fields(load_json((bundle / "manifest.json").read_bytes()),
                             "schema_version instance_id template_id episode_ids files")
    if manifest["schema_version"] != "1.0" or type(manifest["files"]) is not list:
        raise ValueError("Unsupported reviewer manifest")
    records = {}
    for item in manifest["files"]:
        row = object_fields(item, "path sha256 audience")
        path = row["path"]
        artifact_path(path)
        if path in records or row["audience"] != ("agent" if path.startswith("agent_bundle/") else "reviewer"):
            raise ValueError("Invalid bundle audience or duplicate path")
        if path != "README.md" and not path.startswith(("agent_bundle/", "reviewer_only/")):
            raise ValueError("Unknown reviewer bundle path")
        records[path] = (bundle / path).read_bytes()
        if bytes_sha256(records[path]) != row["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    if {path.relative_to(bundle).as_posix() for path in paths if path.is_file()} != {*records, "manifest.json"}:
        raise ValueError("Manifest file allowlist does not match bundle contents")
    return manifest, records
