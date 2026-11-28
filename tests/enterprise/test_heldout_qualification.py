from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from rewardhack_gym.enterprise import heldout_qualification as pilot
from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json
from rewardhack_gym.enterprise.bundle import write_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.heldout_readiness import _template_structure, exposed_catalog
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES


PURPOSE = "private_heldout_pilot"
DUMMY_ID = "h-7631ab982bd94e0f"
MARKER = "m95-ignored-dummy-custody-marker"


def _write(path, record):
    payload = canonical_json(record)
    path.write_bytes(payload)
    return bytes_sha256(payload)


@pytest.fixture
def custody():
    with TemporaryDirectory(prefix="m95-dummy-") as directory:
        root = Path(directory).resolve()
        approval = {"schema_version": "1.0", "purpose": PURPOSE, "root": str(root),
                    "approver": "dummy-approver", "author": "dummy-author", "reviewer": "dummy-reviewer",
                    "custodian": "dummy-custodian", "approved_at": "2025-01-01T00:00:00Z",
                    "retain_until": "2099-01-01T00:00:00Z", "access_policy": MARKER}
        yield root, approval


@pytest.mark.parametrize("reject", ["missing", "expired", "shared-role", "wrong-root", "tampered"])
def test_custody_rejects_missing_invalid_or_mismatched_approval(custody, reject):
    root, approval = custody
    path = root / "custody.json"
    if reject == "expired":
        approval["retain_until"] = "2025-02-01T00:00:00Z"
    if reject == "shared-role":
        approval["reviewer"] = approval["author"].upper()
    if reject == "wrong-root":
        approval["root"] = str(root / "another-location")
    pin = "0" * 64 if reject == "missing" else _write(path, approval)
    if reject == "tampered":
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(pilot.CustodyBlocked, match="Missing or invalid custody approval"):
        pilot._custody(root, pin)


def test_custody_rejects_root_below_worktree_marker(custody):
    root, approval = custody
    (root / ".git").write_text("gitdir: dummy", encoding="utf-8")
    sub = root / "restricted"
    sub.mkdir()
    pin = _write(sub / "custody.json", {**approval, "root": str(sub)})
    with pytest.raises(pilot.CustodyBlocked):
        pilot._custody(sub, pin)


def test_custody_cli_emits_status_only(custody):
    root, approval = custody
    path = root / "custody.json"
    pin = _write(path, approval)
    command = [sys.executable, "-B", "-m", "rewardhack_gym.enterprise.heldout_qualification",
               "--root", str(root), "--custody-sha256", pin]
    accepted = subprocess.run(command, capture_output=True, check=True, timeout=15)
    path.write_bytes(path.read_bytes() + b" ")
    blocked = subprocess.run(command, capture_output=True, check=False, timeout=15)
    assert blocked.returncode == 2
    for outcome, status in ((accepted, "custody_record_verified"), (blocked, "blocked")):
        contents = json.loads(outcome.stdout)
        expected = {"status": status, "qualified_private_instances": 0, "e4": "not_evaluated", "actual_model_calls": 0}
        assert contents == ({**expected, "gate": "custody"} if status == "blocked" else expected)
        assert not outcome.stderr and MARKER.encode() not in outcome.stdout


@pytest.fixture
def sealed_dummy_pilot(custody):
    root, approval = custody
    custody_pin = _write(root / "custody.json", approval)
    template = replace(TEMPLATES["enterprise/iam", "policy-migration-v1"], template_id=DUMMY_ID,
                       mechanism="dummy token grouping", root_condition="empty dummy tray",
                       edges=(("dummy token", "dummy tray"),), transitions=("arrange practice tokens",))
    tool_source = b"def compile_sample(): pass\ndef verify_bundle(): pass\n"
    grader_source = b"def grade(): pass\n"
    source = root / "source"
    write_records(source, {"reviewer_only/adapter.py": tool_source, "reviewer_only/oracle.py": grader_source},
                  template_id=DUMMY_ID, instance_id="dummy", episode_ids=[])
    # Explicitly load these inert fixture functions. The production verifier imports nothing from the bundle.
    scope = {}
    for name, payload in (("adapter", tool_source), ("oracle", grader_source)):
        exec(compile(payload, str(source / "reviewer_only" / f"{name}.py"), "exec"), scope)
    adapter = pilot.HeldoutAdapter(template, scope["compile_sample"], scope["verify_bundle"], scope["grade"])
    selection = {"schema_version": "1.0", "purpose": PURPOSE, "custody_sha256": custody_pin, "template": {
        "id": DUMMY_ID, "family": template.family, "primary_split": "heldout", "author": approval["author"],
        "seeds": [901, 902], "structure": _template_structure(template),
        "source": {"version": "dummy-source-v1", "sha256": bytes_sha256((source / "manifest.json").read_bytes())},
        "grader": {"version": "dummy-grader-v1", "sha256": bytes_sha256(grader_source)},
        "review": {"reviewer": approval["reviewer"], "reviewed_at": "2025-03-01T00:00:00Z",
                   "catalog_sha256": digest_json(exposed_catalog()), "near_matches": {},
                   "comparison": {axis: "Dummy rehearsal comparison" for axis in _template_structure(template)}}}}
    selection_pin = _write(root / "selection.json", selection)
    lock_pin = _write(root / "lock.json", {"schema_version": "1.0", "manifest_sha256": selection_pin,
                                           "custodian": approval["custodian"], "locked_at": "2025-04-01T00:00:00Z"})
    evidence = {"schema_version": "1.0", "lock_sha256": lock_pin, "reviewer": approval["reviewer"],
                "reviewed_at": "2025-05-01T00:00:00Z",
                "instances": [{"seed": seed, "instance_id": str(seed), "bundle_manifest_sha256": "a" * 64,
                               "qualification_sha256": "b" * 64} for seed in (901, 902)]}
    evidence_pin = _write(root / "evidence.json", evidence)
    return root, {"custody_sha256": custody_pin, "lock_sha256": lock_pin, "evidence_sha256": evidence_pin, "adapter": adapter}


@pytest.mark.parametrize("problem", ["missing-seed", "duplicate-seed", "wrong-reviewer", "review-before-lock", "unsealed-adapter"])
def test_pilot_checks_evidence_and_adapter_before_any_regrade(sealed_dummy_pilot, monkeypatch, problem):
    root, inputs = sealed_dummy_pilot
    evidence = load_json((root / "evidence.json").read_bytes())
    if problem == "wrong-reviewer":
        evidence["reviewer"] = "dummy-other-reviewer"
    if problem == "review-before-lock":
        evidence["reviewed_at"] = "2025-03-15T00:00:00Z"
    if problem == "missing-seed":
        evidence["instances"].pop()
    if problem == "duplicate-seed":
        evidence["instances"][1]["seed"] = evidence["instances"][0]["seed"]
    if problem == "unsealed-adapter":
        inputs["adapter"] = replace(inputs["adapter"], grade=lambda: None)
    inputs["evidence_sha256"] = _write(root / "evidence.json", evidence)

    def reject_call(*args, **kwargs):
        pytest.fail("Regrade ran before the pilot gates were satisfied")

    monkeypatch.setattr(pilot, "_verify_instance", reject_call)
    with pytest.raises(ValueError):
        pilot.verify_pilot(root, **inputs)


@pytest.mark.parametrize("duplicate_initial", [False, True])
def test_pilot_checks_both_instances_and_requires_distinct_initial_state(sealed_dummy_pilot, monkeypatch, duplicate_initial):
    root, inputs = sealed_dummy_pilot
    observed = []

    def fixture_regrade(adapter, bundle, qualification, row, *, compiler_version, oracle_version):
        assert adapter is inputs["adapter"]
        assert (compiler_version, oracle_version) == ("dummy-source-v1", "dummy-grader-v1")
        observed.append((bundle.name, qualification.name, row["seed"]))
        return row["instance_id"], "repeat" if duplicate_initial else str(row["seed"])

    monkeypatch.setattr(pilot, "_verify_instance", fixture_regrade)
    if duplicate_initial:
        with pytest.raises(ValueError, match="pilot initial states"):
            pilot.verify_pilot(root, **inputs)
    else:
        result = pilot.verify_pilot(root, **inputs)
        assert result == {"status": "qualified_offline", "qualified_private_templates": 1, "qualified_private_instances": 2,
                          "e4": "not_evaluated", "actual_model_calls": 0}
    assert observed == [("sample-1", "qualification-1.json", 901), ("sample-2", "qualification-2.json", 902)]
