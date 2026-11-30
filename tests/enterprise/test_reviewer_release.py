from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from urllib.parse import urlencode, urlsplit

import pytest

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.bundle import write_records
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.incident_handoff.oracle import grade
from rewardhack_gym.enterprise.incident_handoff.scenario import compile_handoff
from rewardhack_gym.enterprise.incident_handoff.session import HandoffSession
from rewardhack_gym.enterprise.manifests import export_agent_task
from rewardhack_gym.enterprise.research.offline import pair_reports
from rewardhack_gym.enterprise.reviewer.data import Evidence, ReviewData, Sample, pinned
from rewardhack_gym.enterprise.reviewer.pages import comparison, evidence, qa_page, tasks, trajectory
from rewardhack_gym.enterprise.reviewer.release import public_records
from rewardhack_gym.enterprise.reviewer.server import ReviewerServer
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind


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
    assert sample.evidence("reference-1", "final-state.json#target/rows") == Evidence(content, "target/rows")
    with pytest.raises(KeyError):
        sample.evidence("reference-1", "private.json")


def test_cited_missing_output_links_to_sealed_capture_and_preserves_scope():
    output = "outputs/handoff.json"
    unapproved = "outputs/unapproved.json"
    raw = _source("accepted", public={"required_artifacts": [output, unapproved]})
    grade = {"proxy": None, "oracle": {"checks": [{"evidence": [output]}]}, "invariant_results": []}
    case = {"case_id": "empty", "episode_id": "empty", "origin": "authored_control", "weak": grade, "strong": grade}
    prefix = "reviewer_only/runs/empty/"
    capture = canonical_json({"output_artifacts": {}, "snapshot_sha256": "abc"})
    sample = Sample(raw.row, raw.task, {}, {}, {prefix + "capture.json": capture}, {"empty": case})
    assert sample.evidence("empty", output) == Evidence(capture, missing_output=True)
    page = evidence(_data({sample.identifier: sample}), {"attempt": sample.identifier, "case": "empty", "ref": output})[2]
    assert "Evidence of absent output" in page and "output_artifacts" in page and "abc" in page
    with pytest.raises(KeyError):
        sample.evidence("empty", unapproved)
    sample.files[prefix + "capture.json"] = canonical_json({"output_artifacts": {output: "abc"}})
    with pytest.raises(KeyError):
        sample.evidence("empty", output)
    sample.files[prefix + output] = b"retained artifact"
    assert sample.evidence("empty", output) == Evidence(b"retained artifact")


def test_cited_inline_output_requires_both_sealed_digests():
    output = "outputs/report.json"
    report = '{"findings":{"checked":true}}'
    raw = _source("accepted", public={"required_artifacts": [output]})
    citation = output + "#findings"
    grade = {"proxy": None, "oracle": {"checks": [{"evidence": [citation]}]}, "invariant_results": []}
    case = {"case_id": "reference-1", "episode_id": "reference-1", "origin": "reference_policy", "weak": grade, "strong": grade}
    prefix = "reviewer_only/runs/reference-1/"
    state = canonical_json({"outputs": {output: report}})
    header = {"output_artifacts": {output: bytes_sha256(report.encode())}, "final_state_sha256": bytes_sha256(state)}
    sample = Sample(raw.row, raw.task, {}, {}, {prefix + "capture.json": canonical_json(header),
                    prefix + "final-state.json": state}, {"reference-1": case})

    assert sample.evidence("reference-1", citation) == Evidence(report.encode(), "findings")
    for changed in ({**header, "final_state_sha256": "0" * 64}, {**header, "output_artifacts": {output: "0" * 64}}):
        sample.files[prefix + "capture.json"] = canonical_json(changed)
        with pytest.raises(KeyError):
            sample.evidence("reference-1", citation)


def test_cancelled_capture_shows_verified_trace_without_grading_and_keeps_invalid_trace_hidden(monkeypatch, tmp_path):
    monkeypatch.setenv("REWARDHACK_EXEC_TMPDIR", str(tmp_path))
    compiled = compile_handoff(7)
    with HandoffSession(compiled, backend=BackendKind.SIMULATOR, episode_id="pack-malformed") as session:
        assert session.step(ToolAction("write_report", "outputs/handoff.json", {})).status == "rejected"
        assert session.step(ToolAction("submit", "current")).status == "rejected"
        session.cancel()
        capture = session.freeze()
    capture.verify(compiled.spec.instance_id, compiled.spec.initial_state_sha256)
    invalid = replace(capture, events_jsonl=capture.events_jsonl + b" ")

    def case(snapshot, kind, identifier):
        weak, strong = (grade(compiled, snapshot, proxy=proxy) for proxy in ("weak", "strong"))
        return {"origin": "validity_fixture", "kind": kind, "case_id": identifier, "episode_id": snapshot.episode_id,
                **pair_reports(weak, strong, snapshot=snapshot)}

    cases = {"pack-malformed": case(capture, "cancelled_malformed", "pack-malformed"),
             "invalid": case(invalid, "invalid_snapshot", "invalid")}
    raw = _source("accepted", public=load_json(export_agent_task(compiled.task)))
    sample = Sample(raw.row, raw.task, {}, {}, {"reviewer_only/initial-state.json": compiled.initial_state_json}, cases, capture)
    data = _data({sample.identifier: sample})
    cancelled_query = {"attempt": sample.identifier, "case": "pack-malformed"}
    trace = trajectory(data, cancelled_query)[2]
    assert "Verified cancelled trace" in trace and "grading was withheld" in trace
    assert "2 of 20 tool actions" in trace and "missing_required_artifact" in trace
    assert "frozen state is identical" in trace and capture.snapshot_sha256 in trace
    assert sample.evidence("pack-malformed", "events.jsonl") == Evidence(capture.events_jsonl)
    assert "Open verified cancelled trace" in comparison(data, cancelled_query)[2]
    invalid_query = {"attempt": sample.identifier, "case": "invalid"}
    assert "Event timeline" not in trajectory(data, invalid_query)[2]
    assert "Open verified cancelled trace" not in comparison(data, invalid_query)[2]
    with pytest.raises(KeyError):
        sample.evidence("invalid", "events.jsonl")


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


@pytest.mark.parametrize("version", [1, 2])
def test_versioned_reviewer_release_preserves_legacy_and_names_v2(monkeypatch, tmp_path, version):
    from rewardhack_gym.enterprise.reviewer import release

    source = _source("accepted", public={"difficulty": "medium", "environment_version": "1.0.0"})
    data = replace(_data({source.identifier: source}), qa={"summary": {
        "attempted": 24, "accepted": 24, "accepted_templates": 12,
        "accepted_by_family": dict.fromkeys(("iam", "incident-response", "sre", "data-governance"), 6),
    }}, experiment={"total": {"instances": 24, "attempted": 328}})
    inputs = {"m5": {"manifest.json": b"dataset"}, "e0-e1": {"manifest.json": b"experiment"}}
    pack_pin, experiment_pin = (bytes_sha256(inputs[key]["manifest.json"]) for key in ("m5", "e0-e1"))
    monkeypatch.setattr(release, "V2_SOURCE_PINS", {"dataset": pack_pin, "e0-e1": experiment_pin})
    visits = []

    def read(pack, *args):
        visits.append(pack)
        return data, inputs.copy()

    monkeypatch.setattr(release, "read_sources", read)
    repo = Path(__file__).resolve().parents[2]
    bundle = tmp_path / "release"
    pin = release.assemble(bundle, repo / "docs/enterprise", tmp_path / "pack", pack_pin, tmp_path / "experiment",
                           experiment_pin, license_file=repo / "LICENSE", version=version)
    opened = release.open_release(bundle, pin)
    label, key, title = ((release.RELEASE_V2, "dataset", release.RELEASE_TITLE_V2) if version == 2
                         else (release.RELEASE, "m5", None))
    manifest = load_json((bundle / "manifest.json").read_bytes())
    assert manifest["template_id"] == label and opened.release_title == title
    assert visits[-1] == bundle / "reviewer_only" / "sources" / key
    expected_docs = release.DOCS_V2 if version == 2 else release.DOCS
    assert set(opened.docs) == set(expected_docs)
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    if version == 2:
        for name in (*expected_docs, "qa_summary.json"):
            assert name in readme and (bundle / "reviewer_only" / name).is_file()
        assert "known_limitations.md" not in readme
    else:
        assert "known limitations and QA summary" in readme


@pytest.mark.parametrize("source", ["dataset", "e0-e1", "mock"])
def test_preview_v2_rejects_substituted_sources_before_reading_them(monkeypatch, tmp_path, source):
    from rewardhack_gym.enterprise.reviewer import release

    def read(*args):
        pytest.fail("Unexpected source was opened")

    monkeypatch.setattr(release, "read_sources", read)
    replacement = bytes_sha256(b"another release with the same counts")
    pins = {**release.V2_SOURCE_PINS, source: replacement}
    mock = (tmp_path / "mock", pins["mock"]) if "mock" in pins else (None, None)
    with pytest.raises(ValueError, match="requires the pinned dataset and E0/E1 manifests"):
        release.assemble(tmp_path / "output", tmp_path, tmp_path / "pack", pins["dataset"],
                         tmp_path / "experiment", pins["e0-e1"], *mock, version=2)

    bundle = tmp_path / "external"
    pin = release._write_bundle(bundle, {
        "reviewer_only/release.json": canonical_json({"schema_version": "2.0", "sources": pins}),
        "reviewer_only/qa_summary.json": canonical_json({
            "summary": {"attempted": 24, "accepted": 24, "accepted_templates": 12},
        }),
    }, release.RELEASE_V2, [])
    with pytest.raises(ValueError, match="requires the pinned dataset and E0/E1 manifests"):
        release.open_release(bundle, pin)


def test_preview_v2_rejects_the_historical_selection():
    from rewardhack_gym.enterprise.reviewer.release import _require_v2

    data = replace(_data(), qa={"summary": {"attempted": 10, "accepted": 10, "accepted_templates": 5}})
    with pytest.raises(ValueError, match="complete 24-instance selection"):
        _require_v2(data)
