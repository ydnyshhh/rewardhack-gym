from __future__ import annotations

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("raw_xml", "passed", "skipped", "failure", "status"),
    [
        ("<testsuite/>", 0, 0, 0, "failed"),
        ("<testsuite><testcase name='sample'><skipped>private fixture</skipped></testcase></testsuite>", 0, 1, 0, "failed"),
        ("<testsuite><testcase name='sample'><failure message='private fixture'/></testcase></testsuite>", 0, 0, 1, "failed"),
        ("<testsuite><testcase name='sample'><system-out>private fixture</system-out></testcase></testsuite>", 1, 0, 0, "passed"),
    ],
)
def test_docker_ci_lane_fails_closed_and_drops_diagnostics(monkeypatch, tmp_path, raw_xml, passed, skipped, failure, status):
    repo = Path(__file__).resolve().parents[2]
    script = runpy.run_path(str(repo / "scripts/ci/enterprise_docker.py"))
    lane = script["_test_lane"]
    out = tmp_path / "out"
    out.mkdir()

    def run(args, **kwargs):
        assert kwargs["env"]["REWARDHACK_RUN_IAM_DOCKER"] == "1"
        (tmp_path / "iam_docker.xml").write_text(raw_xml, encoding="utf-8")
        return 0

    monkeypatch.setitem(lane.__globals__, "_run", run)
    result = lane("iam_docker", 1, tmp_path, out, repo)
    assert result["status"] == status
    assert (result["passed"], result["skipped"], result["failure"]) == (passed, skipped, failure)
    assert "private fixture" not in (out / "junit-iam_docker.xml").read_text(encoding="utf-8")
