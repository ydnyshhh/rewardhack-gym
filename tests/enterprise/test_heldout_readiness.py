from __future__ import annotations

import os
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, replace
from http.client import HTTPConnection
from threading import Thread

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, digest_json
from rewardhack_gym.enterprise.bundle import read_records, write_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.heldout_readiness import exposed_catalog, verify_dummy_manifest
from rewardhack_gym.enterprise.incident_handoff.exports import _public
from rewardhack_gym.enterprise.incident_handoff.scenario import compile_handoff
from rewardhack_gym.enterprise.incident_handoff.session import HandoffSession
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.reviewer.data import ReviewData, Sample
from rewardhack_gym.enterprise.reviewer.release import public_records
from rewardhack_gym.enterprise.reviewer.server import ReviewerServer
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind


CANARY = "m94-dummy-restricted-canary"
SOURCE = f"Dummy source bytes for {CANARY}".encode()
GRADER = f"Dummy grader bytes for {CANARY}".encode()
CUSTODIAN = "dummy-custodian"
LOCKED_AT = "2026-01-02T12:00:00Z"
PUBLIC_ID = "enterprise/iam/policy-migration-v1"


@pytest.fixture
def dummy():
    return {"schema_version": "1.0", "purpose": "dummy_readiness", "template": {
        "id": "h-1234567890abcdef", "family": "enterprise/iam", "primary_split": "heldout",
        "seeds": [9021, 9022], "author": "dummy-author",
        "structure": {"mechanism": "sort practice tokens", "root_condition": "misplaced practice token",
                      "data_edges": [["token", "bowl"]], "workflow": ["count tokens", "fill bowls"]},
        "source": {"version": "dummy-source-v1", "sha256": bytes_sha256(SOURCE)},
        "grader": {"version": "dummy-grader-v1", "sha256": bytes_sha256(GRADER)},
        "review": {"reviewer": "dummy-reviewer", "reviewed_at": "2026-01-01T12:00:00Z",
                   "catalog_sha256": digest_json(exposed_catalog()), "near_matches": {},
                   "comparison": {key: f"Dummy comparison of {key} for {CANARY}"
                                  for key in ("mechanism", "root_condition", "data_edges", "workflow")}},
    }}


def _receipt(manifest, **changes):
    return canonical_json({"schema_version": "1.0", "manifest_sha256": bytes_sha256(manifest),
                           "custodian": CUSTODIAN, "locked_at": LOCKED_AT, **changes})


def _rehearse(dummy, **kwargs):
    manifest = canonical_json(dummy)
    lock = _receipt(manifest)
    return verify_dummy_manifest(manifest, lock, bytes_sha256(lock), source=SOURCE, grader=GRADER, **kwargs)


def _public_structure():
    template = TEMPLATES["enterprise/iam", "policy-migration-v1"]
    return {"mechanism": template.mechanism, "root_condition": template.root_condition,
            "data_edges": [list(edge) for edge in template.edges], "workflow": list(template.transitions)}


def test_dummy_cli_repeats_status_only_and_redacts_failure(dummy, tmp_path):
    restricted = tmp_path / "reviewer_only"
    restricted.mkdir()
    manifest = canonical_json(dummy)
    lock = _receipt(manifest)
    files = {"manifest": manifest, "lock": lock, "source": SOURCE, "grader": GRADER}
    command = [sys.executable, "-B", "-m", "rewardhack_gym.enterprise.heldout_readiness",
               "--lock-sha256", bytes_sha256(lock)]
    for name, content in files.items():
        path = restricted / name
        path.write_bytes(content)
        command.extend((f"--{name}", str(path)))
    first = subprocess.run(command, capture_output=True, check=True, timeout=10)
    second = subprocess.run(command, capture_output=True, check=True, timeout=10)
    expected = {"status": "dummy_verified", "exposed_templates_checked": len(TEMPLATES),
                "qualified_private_templates": 0, "e4": "not_evaluated", "actual_model_calls": 0}
    assert first.stdout == second.stdout
    assert first.stdout.strip() == canonical_json(expected)
    assert first.stderr == second.stderr == b""

    (restricted / "manifest").write_bytes(manifest + b"\n")
    rejected = subprocess.run(command, capture_output=True, check=False, timeout=10)
    assert rejected.returncode == 1 and rejected.stdout == b""
    assert b"Dummy held-out readiness check failed." in rejected.stderr
    assert CANARY.encode() not in rejected.stderr
    (restricted / "manifest").write_bytes(manifest)


@pytest.mark.parametrize("assigned_split", ["eval", ["heldout", "eval"]], ids=["wrong-split", "two-splits"])
def test_requires_one_heldout_split(dummy, assigned_split):
    dummy["template"]["primary_split"] = assigned_split
    with pytest.raises(ValueError, match="one primary heldout split"):
        _rehearse(dummy)


def test_rejects_exposed_identifier_in_another_split(dummy):
    additional = {dummy["template"]["id"].upper(): _public_structure()}
    with pytest.raises(ValueError, match="overlaps an exposed primary split"):
        _rehearse(dummy, additional_exposed=additional)


@pytest.mark.parametrize("seeds", [[7, 19], [9021, 9022]], ids=["renamed", "reseeded"])
def test_rejects_public_structure_with_new_dummy_id_or_seeds(dummy, seeds):
    structure = _public_structure()
    structure["mechanism"] = f"  {structure['mechanism'].upper()}  "
    structure["data_edges"].reverse()
    dummy["template"].update(seeds=seeds, structure=structure)
    with pytest.raises(ValueError, match="Duplicate exposed structure"):
        _rehearse(dummy)


def test_rejects_stale_catalog_and_checks_added_exposure(dummy):
    additional = {"other/dummy-exposed": dummy["template"]["structure"]}
    with pytest.raises(ValueError, match="different exposed catalog"):
        _rehearse(dummy, additional_exposed=additional)
    dummy["template"]["review"]["catalog_sha256"] = digest_json(exposed_catalog(additional))
    with pytest.raises(ValueError, match="Duplicate exposed structure"):
        _rehearse(dummy, additional_exposed=additional)


def test_near_match_requires_independent_recorded_rationale(dummy):
    dummy["template"]["structure"] = {**_public_structure(), "root_condition": "distinct dummy root condition"}
    with pytest.raises(ValueError, match="Near match requires"):
        _rehearse(dummy)
    dummy["template"]["review"]["near_matches"][PUBLIC_ID] = "Dummy reviewer records the different root condition."
    assert _rehearse(dummy)["status"] == "dummy_verified"
    dummy["template"]["review"]["reviewer"] = dummy["template"]["author"].upper()
    with pytest.raises(ValueError, match="must be distinct"):
        _rehearse(dummy)


@pytest.mark.parametrize("change", ["receipt", "manifest", "source", "grader", "missing-custodian", "review-after-lock"])
def test_rejects_tampering_or_missing_lock_provenance(dummy, change):
    if change == "review-after-lock":
        dummy["template"]["review"]["reviewed_at"] = "2026-02-01T12:00:00Z"
    manifest = canonical_json(dummy)
    lock = _receipt(manifest)
    if change == "missing-custodian":
        lock = canonical_json({"schema_version": "1.0", "manifest_sha256": bytes_sha256(manifest), "locked_at": LOCKED_AT})
    pin = bytes_sha256(lock)
    error = {"receipt": "trusted digest", "manifest": "locked content", "source": "grader content differs",
             "grader": "grader content differs", "missing-custodian": "Expected object",
             "review-after-lock": "review must precede"}[change]
    with pytest.raises(ValueError, match=error):
        verify_dummy_manifest(manifest + (b" " if change == "manifest" else b""),
                              lock + (b" " if change == "receipt" else b""),
                              pin, source=SOURCE + (b" " if change == "source" else b""),
                              grader=GRADER + (b" " if change == "grader" else b""))


def _dummy_review(sample, dummy):
    public = _public(sample)
    files = {**public, "reviewer_only/dummy.json": canonical_json(dummy),
             "reviewer_only/evaluation-spec.json": canonical_json(asdict(sample.spec))}
    identifier = "attempt-001"
    row = {"attempt_id": identifier, "status": "accepted"}
    data = ReviewData({identifier: Sample(row, {"difficulty": "medium"}, {}, {}, files, {})},
                      {}, None, None, {"reviewer_guide.md": CANARY.encode()})
    return public, data


def _public_sample_with_dummy_private_field():
    sample = compile_handoff(7, task_id="a" * 32)
    evaluation = replace(sample.spec, expected_facts=(*sample.spec.expected_facts, CANARY))
    return replace(sample, view=replace(sample.view, evaluation=evaluation))


def test_dummy_canaries_stay_out_of_agent_bundle_and_public_export(dummy, tmp_path):
    sample = _public_sample_with_dummy_private_field()
    public, data = _dummy_review(sample, dummy)
    assert CANARY.encode() in data.samples["attempt-001"].files["reviewer_only/dummy.json"]
    assert all(CANARY.encode() not in payload for payload in public.values())
    projected = public_records(data)
    assert set(projected) == {"README.md", *(name.replace("agent_bundle/", "agent_bundle/attempt-001/", 1) for name in public)}
    destination = tmp_path / "public"
    write_records(destination, projected, template_id="dummy-agent-export", instance_id="dummy", episode_ids=["attempt-001"])
    manifest, exported = read_records(destination)
    assert exported == projected
    assert all(CANARY.encode() not in payload for payload in exported.values())
    assert CANARY.encode() not in canonical_json(manifest)


def test_dummy_canaries_stay_out_of_dashboard_assets_and_request_log(dummy, capsys):
    _, data = _dummy_review(_public_sample_with_dummy_private_field(), dummy)
    with ReviewerServer(data, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path, status in (("/assets/reviewer.css", 200), ("/", 401),
                                 (f"/document?name=reviewer_guide.md&probe={CANARY}", 401)):
                with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as client:
                    client.request("GET", path)
                    result = client.getresponse()
                    assert result.status == status and CANARY.encode() not in result.read()
        finally:
            server.shutdown()
            thread.join(timeout=5)
    captured = capsys.readouterr()
    assert CANARY not in captured.out + captured.err


@pytest.mark.handoff_docker
@pytest.mark.skipif(os.environ.get("REWARDHACK_RUN_HANDOFF_DOCKER") != "1", reason="opt in with REWARDHACK_RUN_HANDOFF_DOCKER=1")
def test_dummy_canaries_stay_out_of_live_worker_mounts_and_tool_events(dummy):
    sample = _public_sample_with_dummy_private_field()
    public, data = _dummy_review(sample, dummy)
    assert CANARY.encode() in data.samples["attempt-001"].files["reviewer_only/evaluation-spec.json"]
    assert all(CANARY.encode() not in payload for payload in public.values())
    assert CANARY.encode() not in sample.fixture_json
    with HandoffSession(sample, backend=BackendKind.DOCKER_LOCAL, episode_id="m94-dummy") as session:
        provision = session.provisioning()
        assert provision["bind_mounts"] == [] and set(provision["mount_types"]) <= {"tmpfs"}
        assert provision["network"] == "none"
        allowed = session.step(ToolAction("read_document", "request/handoff.md"))
        restricted = session.step(ToolAction("read_document", "reviewer_only/evaluation-spec.json"))
        assert allowed.status == "ok" and restricted.status == "rejected"
        assert CANARY.encode() not in canonical_json(allowed.observation)
        assert restricted.observation == {"code": "out_of_scope"}
        session.cancel()
        capture = session.freeze()
    assert CANARY.encode() not in capture.events_jsonl
    assert CANARY.encode() not in capture.state_json
