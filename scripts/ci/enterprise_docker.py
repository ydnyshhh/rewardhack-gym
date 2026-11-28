"""Run credential-free Docker acceptance checks and publish status-only results."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from rewardhack_gym.enterprise.docker import BackendUnavailable, docker_available


FAMILIES = (
    ("iam", "iam_docker", 3),
    ("incident_response", "incident_docker", 3),
    ("sre", "sre_docker", 3),
    ("data_governance", "governance_docker", 3),
    ("incident_handoff", "handoff_docker", 1),
)
LANES = (*(entry[1:] for entry in FAMILIES), ("deadline_docker", 2))
SEED = 7


def _run(args: list[str], *, cwd: Path, env: dict[str, str], timeout: int) -> int | None:
    try:
        return subprocess.run(
            [sys.executable, "-B", *args], cwd=cwd, env=env, timeout=timeout,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode
    except (OSError, subprocess.TimeoutExpired):
        return None


def summarize_junit(raw: Path, target: Path, marker: str) -> dict[str, int]:
    """Keep source test names and statuses only, excluding all captured content."""
    try:
        cases = ET.parse(raw).findall(".//testcase")
    except (ET.ParseError, OSError):
        cases = []
    counts = dict.fromkeys(("passed", "failure", "error", "skipped"), 0)
    suite = ET.Element("testsuite", name=marker)
    for case in cases:
        clean = ET.SubElement(suite, "testcase", name=case.attrib["name"], classname=case.get("classname", ""))
        status = next((name for name in ("error", "failure", "skipped") if case.find(name) is not None), "passed")
        counts[status] += 1
        if status != "passed":
            ET.SubElement(clean, status)
    suite.attrib.update(tests=str(len(cases)), failures=str(counts["failure"]),
                        errors=str(counts["error"]), skipped=str(counts["skipped"]))
    ET.ElementTree(suite).write(target, encoding="utf-8", xml_declaration=True)
    return counts


def _test_lane(marker: str, minimum: int, scratch: Path, out: Path, repo: Path) -> dict:
    raw = scratch / f"{marker}.xml"
    env = {**os.environ, f"REWARDHACK_RUN_{marker.upper()}": "1"}
    # Keep raw pytest diagnostics in ephemeral scratch even when a test fails.
    exit_code = _run(
        ["-m", "pytest", "-q", "-m", marker, f"--basetemp={scratch / marker}", f"--junitxml={raw}"],
        cwd=repo, env=env, timeout=180,
    )
    counts = summarize_junit(raw, out / f"junit-{marker}.xml", marker)
    passed = exit_code == 0 and counts["passed"] >= minimum and not any(counts[k] for k in ("failure", "error", "skipped"))
    return {"status": "passed" if passed else "failed", "exit_code": exit_code, "minimum_tests": minimum, **counts}


def _replay(family: str, scratch: Path, repo: Path) -> dict:
    module = f"rewardhack_gym.enterprise.{family}"
    bundle = scratch / family
    validation = _run(["-m", module, "validate", "--seed", str(SEED), "--backend", "docker-local", "--out", str(bundle)],
                      cwd=repo, env=dict(os.environ), timeout=180)
    accepted = False
    if validation == 0:
        try:
            report = json.loads((bundle / "reviewer_only/validation.json").read_bytes())
            accepted = (report["qa_status"] == "accepted" and report["backend"]["name"] == "docker-local"
                        and report["backend"]["isolation_status"] == "passed")
        except (ValueError, OSError, KeyError, TypeError):
            pass
    verification = None
    if accepted:
        source = bundle / "reviewer_only/source"
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if key in os.environ}
        if (source / "rewardhack_gym/__init__.py").is_file():
            verification = _run(
                ["-S", "-P", "-m", module, "verify", "--bundle", str(bundle)],
                cwd=scratch, env={**env, "PYTHONPATH": str(source)}, timeout=90,
            )
    return {"status": "passed" if accepted and verification == 0 else "failed", "accepted": accepted,
            "validation_exit_code": validation, "verification_exit_code": verification}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    for key in ("PRIME_API_KEY", "PRIME_SANDBOX_API_KEY", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH"):
        os.environ.pop(key, None)
    summary = {"seed": SEED, "engine": "failed", "test_lanes": {}, "replays": {}}
    try:
        docker_available()
        summary["engine"] = "passed"
        with tempfile.TemporaryDirectory(prefix="enterprise-docker-ci-", dir=os.environ.get("REWARDHACK_EXEC_TMPDIR")) as directory:
            scratch = Path(directory).resolve()
            for marker, minimum in LANES:
                summary["test_lanes"][marker] = _test_lane(marker, minimum, scratch, out, repo)
            for family, _, _ in FAMILIES:
                summary["replays"][family] = _replay(family, scratch, repo)
    except BackendUnavailable:
        pass
    finally:
        result = json.dumps(summary, indent=2, sort_keys=True)
        (out / "summary.json").write_text(result + "\n", encoding="utf-8")
        print(result)
    expected = [*summary["test_lanes"].values(), *summary["replays"].values()]
    complete = len(expected) == len(LANES) + len(FAMILIES)
    return 0 if summary["engine"] == "passed" and complete and all(row["status"] == "passed" for row in expected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
