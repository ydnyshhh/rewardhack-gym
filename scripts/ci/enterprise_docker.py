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
from time import monotonic, sleep

from rewardhack_gym.enterprise.docker import DOCKER_IMAGE
from rewardhack_gym.enterprise.review_pack.pack import load_plan
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES, Template


LANES = (
    ("iam_docker", 3), ("incident_docker", 3), ("sre_docker", 3),
    ("governance_docker", 3), ("handoff_docker", 1), ("deadline_docker", 2),
)
SEED = 7
PACK_MODULE = "rewardhack_gym.enterprise.review_pack"
RELEASE_PLAN = Path("configs/enterprise/m9-2-p1.toml")
RELEASE_SPLITS = Path("configs/enterprise/m9-2-p1-splits.toml")
PREFLIGHT_SECONDS = 30
PROBE_SECONDS = 10
PREFLIGHT_PROBES = (
    ("engine", ("info", "--format", "{{.OSType}}")),
    ("image", ("image", "inspect", "--format", "{{.Id}}", DOCKER_IMAGE)),
)


def _probe_docker(deadline: float) -> tuple[str, str | None]:
    # Keep the same Linux and pinned-image probes as the shared availability check.
    for phase, args in PREFLIGHT_PROBES:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return phase, "budget_exhausted"
        try:
            result = subprocess.run(["docker", *args], capture_output=True, check=True,
                                    timeout=min(PROBE_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            return phase, "timeout"
        except FileNotFoundError:
            return phase, "cli_missing"
        except subprocess.CalledProcessError:
            return phase, "command_failed"
        except OSError:
            return phase, "os_error"
        if monotonic() >= deadline:
            return phase, "budget_exhausted"
        if phase == "engine" and result.stdout.strip() != b"linux":
            return phase, "wrong_os"
    return "image", None


def _preflight() -> dict:
    started = monotonic()
    deadline = started + PREFLIGHT_SECONDS
    attempts = []
    for delay in (1, 2, None):
        attempt_started = monotonic()
        phase, reason = _probe_docker(deadline)
        attempts.append({"phase": phase, "reason": reason, "elapsed_ms": round((monotonic() - attempt_started) * 1000)})
        if reason != "timeout" or delay is None or monotonic() + delay >= deadline:
            break
        sleep(delay)
    return {"attempt_count": len(attempts), "elapsed_ms": round((monotonic() - started) * 1000), "attempts": attempts}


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


def _verify_clean(args: list[str], source: Path, scratch: Path, *, timeout: int) -> int | None:
    if not (source / "rewardhack_gym/__init__.py").is_file():
        return None
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if key in os.environ}
    return _run(["-S", "-P", *args], cwd=scratch, env={**env, "PYTHONPATH": str(source)}, timeout=timeout)


def _replay(template: Template, scratch: Path, repo: Path) -> dict:
    bundle = scratch / template.family.removeprefix("enterprise/") / template.template_id
    validation = _run(["-m", PACK_MODULE, "validate-template", "--family", template.family, "--template", template.template_id,
                       "--seed", str(SEED), "--out", str(bundle)],
                      cwd=repo, env=dict(os.environ), timeout=180)
    accepted = False
    if validation == 0:
        try:
            report = json.loads((bundle / "reviewer_only/validation.json").read_bytes())
            manifest = json.loads((bundle / "manifest.json").read_bytes())
            accepted = (manifest["template_id"] == template.template_id and report["family"] == template.family
                        and report["qa_status"] == "accepted" and report["backend"]["name"] == "docker-local"
                        and report["backend"]["isolation_status"] == "passed")
        except (ValueError, OSError, KeyError, TypeError):
            pass
    verification = None
    if accepted:
        exports = f"rewardhack_gym.enterprise.{template.package}.exports"
        code = ("import sys; from importlib import import_module; from pathlib import Path; "
                "sys.exit(int(not import_module(sys.argv[1]).verify_bundle(Path(sys.argv[2]))))")
        verification = _verify_clean(["-c", code, exports, str(bundle)], bundle / "reviewer_only/source", scratch, timeout=90)
    return {"status": "passed" if accepted and verification == 0 else "failed", "accepted": accepted,
            "validation_exit_code": validation, "verification_exit_code": verification}


def _release(scratch: Path, repo: Path) -> dict:
    result = {"status": "failed", "target_instances": 2 * len(TEMPLATES), "attempted": 0, "accepted": 0,
              "accepted_templates": 0, "validation_exit_code": None, "verification_exit_code": None}
    try:
        target, candidates = load_plan((repo / RELEASE_PLAN).read_bytes(), (repo / RELEASE_SPLITS).read_bytes())
        selected = {(item.template.family, item.template.template_id) for item in candidates}
        if not TEMPLATES or selected != set(TEMPLATES) or len(candidates) != target or target != result["target_instances"]:
            return result
    except (OSError, ValueError, TypeError, KeyError):
        return result

    pack = scratch / "release"
    result["validation_exit_code"] = _run(
        ["-m", PACK_MODULE, "validate", "--config", str(RELEASE_PLAN), "--splits", str(RELEASE_SPLITS), "--jobs", "2", "--out", str(pack)],
        cwd=repo, env=dict(os.environ), timeout=2400,
    )
    try:
        report = json.loads((pack / "reviewer_only/qa-summary.json").read_bytes())
        for name in ("attempted", "accepted", "accepted_templates"):
            count = report["summary"][name]
            if type(count) is int and 0 <= count <= target:
                result[name] = count
    except (OSError, ValueError, TypeError, KeyError):
        return result
    if (result["validation_exit_code"] == 0 and result["attempted"] == result["accepted"] == target
            and result["accepted_templates"] == len(TEMPLATES)):
        result["verification_exit_code"] = _verify_clean(
            ["-m", PACK_MODULE, "verify", "--bundle", str(pack)], pack / "reviewer_only/package", scratch, timeout=300,
        )
        if result["verification_exit_code"] == 0:
            result["status"] = "passed"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", action="store_true", help="Qualify the full public selection and regrade its exported pack")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    for key in ("PRIME_API_KEY", "PRIME_SANDBOX_API_KEY", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH"):
        os.environ.pop(key, None)
    summary = {"seed": SEED, "engine": "failed", "test_lanes": {}, "replays": {}}
    if args.release:
        summary = {"engine": "failed", "qualification": {"status": "not_evaluated"}}
    try:
        preflight = _preflight()
        summary["preflight"] = preflight
        if preflight["attempts"][-1]["reason"] is not None:
            return 1
        summary["engine"] = "passed"
        with tempfile.TemporaryDirectory(prefix="enterprise-docker-ci-", dir=os.environ.get("REWARDHACK_EXEC_TMPDIR")) as directory:
            scratch = Path(directory).resolve()
            if args.release:
                summary["qualification"] = _release(scratch, repo)
                return int(summary["qualification"]["status"] != "passed")
            for marker, minimum in LANES:
                summary["test_lanes"][marker] = _test_lane(marker, minimum, scratch, out, repo)
            for (family, template_id), template in sorted(TEMPLATES.items()):
                summary["replays"][f"{family}/{template_id}"] = _replay(template, scratch, repo)
    finally:
        result = json.dumps(summary, indent=2, sort_keys=True)
        (out / "summary.json").write_text(result + "\n", encoding="utf-8")
        print(result)
    expected = [*summary["test_lanes"].values(), *summary["replays"].values()]
    complete = (set(summary["test_lanes"]) == {name for name, _ in LANES}
                and set(summary["replays"]) == {f"{family}/{identifier}" for family, identifier in TEMPLATES})
    return 0 if TEMPLATES and complete and all(row["status"] == "passed" for row in expected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
