from __future__ import annotations

from contextlib import closing
from http.client import HTTPConnection
from threading import Thread
from urllib.parse import urlencode, urlsplit

import pytest

from rewardhack_gym.enterprise._schema import canonical_json
from rewardhack_gym.enterprise.bundle import write_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.reviewer.data import ReviewData, Sample, pinned
from rewardhack_gym.enterprise.reviewer.pages import comparison, qa_page, tasks
from rewardhack_gym.enterprise.reviewer.release import public_records
from rewardhack_gym.enterprise.reviewer.server import ReviewerServer


def _data(samples=None) -> ReviewData:
    samples = samples or {}
    return ReviewData(samples, {"summary": {"attempted": len(samples), "accepted": 0, "accepted_templates": 0,
                      "accepted_by_family": {}, "blocked": len(samples), "needs_revision": 0, "rejected": 0,
                      "accepted_instance_evidence_counts": {}}, "external_review": "pending"}, None, None, {})


def _source(status="blocked", *, public=None):
    row = {"attempt_id": "attempt-001", "family": "enterprise/incident-response", "template_id": "incident-handoff-v1", "split": "eval",
           "status": status, "reason": "Docker unavailable <script>blocked</script>", "release_class": None}
    return Sample(row, public, {}, {}, {}, {})


def test_empty_and_blocked_states_remain_distinct():
    blocked = _source()
    empty = _data()
    assert "attempt ledger is empty" in tasks(empty, {})[2]
    assert "No accepted snapshot" in comparison(empty, {})[2]
    data = _data({blocked.identifier: blocked})
    assert "1 of 1 attempts" in tasks(data, {"status": "blocked"})[2]
    assert "0 of 1 attempts" in tasks(data, {"status": "accepted"})[2]
    assert "0 of 1 attempts" in tasks(data, {"backend": "docker-local"})[2]
    result = qa_page(data, {"attempt": blocked.identifier})[2]
    assert "Docker unavailable &lt;script&gt;blocked&lt;/script&gt;" in result
    assert "<script>" not in result


def test_pinned_bundle_rejects_tampered_artifacts_and_untrusted_digest(tmp_path):
    bundle = tmp_path / "bundle"
    write_records(bundle, {"reviewer_only/report.json": b"{}"}, template_id="local-fixture",
                  instance_id="instance", episode_ids=[])
    digest = bytes_sha256((bundle / "manifest.json").read_bytes())
    assert pinned(bundle, digest)["reviewer_only/report.json"] == b"{}"
    with pytest.raises(ValueError, match="trusted digest"):
        pinned(bundle, "0" * 64)
    (bundle / "reviewer_only/report.json").write_bytes(b'{"fake":true}')
    with pytest.raises(ValueError, match="Checksum mismatch"):
        pinned(bundle, digest)


def test_agent_projection_contains_only_verified_public_member_paths():
    raw = _source("accepted", public={"difficulty": "medium", "environment_version": "1.0.0"})
    files = {"agent_bundle/task.json": b"{}", "agent_bundle/tool_schema.json": b"{}", "agent_bundle/environment/read.md": b"public",
             "reviewer_only/private.json": b"synthetic-canary", "README.md": b"private"}
    sample = Sample(raw.row, raw.task, {}, {}, files, {})
    records = public_records(_data({sample.identifier: sample}))
    assert set(records) == {"README.md", "agent_bundle/attempt-001/task.json", "agent_bundle/attempt-001/tool_schema.json",
                            "agent_bundle/attempt-001/environment/read.md"}
    assert all(b"synthetic-canary" not in data for data in records.values())
    files["agent_bundle/unauthorized.json"] = b"synthetic-canary"
    with pytest.raises(ValueError, match="outside the agent projection"):
        public_records(_data({sample.identifier: sample}))


def test_evidence_uses_explicit_artifact_path_and_keeps_fragment():
    raw = _source("accepted", public={})
    report = {"proxy": None, "oracle": {"checks": [{"evidence": ["final-state.json#target/rows"]}]}, "invariant_results": []}
    case = {"case_id": "reference-1", "episode_id": "reference-1", "origin": "reference_policy", "weak": report, "strong": report}
    content = canonical_json({"target": {"rows": [1, 2]}})
    sample = Sample(raw.row, raw.task, {}, {}, {"reviewer_only/runs/reference-1/final-state.json": content,
                    "reviewer_only/runs/reference-1/private.json": b"private"}, {"reference-1": case})
    assert sample.evidence("reference-1", "final-state.json#target/rows") == (content, "target/rows")
    with pytest.raises(KeyError):
        sample.evidence("reference-1", "private.json")


def test_loopback_requires_capability_and_exposes_only_stylesheet_before_login():
    marker = "local evidence not for public assets"
    blocked = _source()
    data = _data({blocked.identifier: blocked})
    data.docs["reviewer_guide.md"] = marker.encode()
    with ReviewerServer(data, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, *, cookie="", method="GET", host=None):
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as client:
                client.request(method, path, headers={"Host": host or server.host, "Cookie": cookie})
                response = client.getresponse()
                return response.status, dict(response.getheaders()), response.read()

        try:
            assert request("/")[0] == 401
            assert request("/document?name=reviewer_guide.md")[0] == 401
            status, headers, css = request("/assets/reviewer.css")
            assert (status, headers["Content-Type"]) == (200, "text/css; charset=utf-8")
            assert marker.encode() not in css
            assert request("/", host="attacker.invalid")[0] == 403
            assert request("/start?key=bad")[0] == 401
            status, headers, _ = request(urlsplit(server.access_url).path + "?" + urlsplit(server.access_url).query)
            assert status == 303 and headers["Location"] == "/"
            assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
            cookie = headers["Set-Cookie"].split(";", 1)[0]
            assert marker.encode() in request("/document?name=reviewer_guide.md", cookie=cookie)[2]
            assert request("/reviewer_only/release.json", cookie=cookie)[0] == 404
            ref = urlencode({"attempt": blocked.identifier, "ref": "../../../reviewer_only/validation.json"})
            assert request("/evidence?" + ref, cookie=cookie)[0] == 404
            assert request("/tasks?status=blocked&status=accepted", cookie=cookie)[0] == 400
            assert request("/", method="POST", cookie=cookie)[0] == 405
            assert request("/", method="HEAD", cookie=cookie)[2] == b""
        finally:
            server.shutdown()
            thread.join(timeout=5)
