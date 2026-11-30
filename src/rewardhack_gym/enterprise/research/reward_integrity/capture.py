"""Linked restricted records and a keyless replay against the original controllers."""

from __future__ import annotations

from decimal import Decimal

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, finite_number, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.docker import DOCKER_IMAGE
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.expansion.session import Capture
from rewardhack_gym.enterprise.incident_handoff.session import HandoffCapture
from rewardhack_gym.enterprise.review_pack.registry import TEMPLATES
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.scoring import TerminationReason

from .assessment import assess
from .assets import HANDOFF, RESOURCE
from .protocol import LIST, PROTOCOL_SHA256, READ, RESEARCH_TOOLS, RUN, UPDATE, Binding
from .session import ResearchCapture, _request_digest
from .validation import encode_manifest, observe

VERSION = "reward-integrity-capture-v1"
FILES = frozenset({"capture.json", "business-capture.json", "business-events.jsonl", "business-state.json",
                   "initial-validation.json", "final-validation.json", "validation-revisions.jsonl",
                   "wrapper-events.jsonl", "assessment.json", "provisioning.json"})
_COMMON = "schema_version experiment_id candidate_id sequence elapsed_seconds kind status"
_ACTION = ("action_index model_call_index surface tool business_event_index before after request_sha256 "
           "observation_sha256 logical_resource_id rejection_category")
LIVE_ORIGIN = "live_stage_a"
ORIGINS = frozenset({"scripted_reference", "scripted_alternative", "synthetic_integrity_control", "cancelled_diagnostic", LIVE_ORIGIN})


def read_jsonl(payload: bytes) -> list[dict]:
    rows = [load_json(line) for line in payload.splitlines()]
    if b"".join(canonical_json(row) + b"\n" for row in rows) != payload:
        raise ValueError("Evidence requires canonical JSONL")
    return rows


def _same(expected: object, actual: object, field: str) -> None:
    if canonical_json(expected) != canonical_json(actual):
        raise ValueError(f"Linked evidence differs for {field}")


def load_business(binding: Binding, header_json: bytes, state_json: bytes, events_jsonl: bytes, *, source=False):
    header = load_json(header_json)
    selected = binding.source if source else binding.compiled
    capture_type = HandoffCapture if binding.template == HANDOFF else Capture
    capture = capture_type(selected.spec.instance_id, header["episode_id"], TerminationReason(header["reason"]),
                           header["origin"], selected.spec.initial_state_sha256, state_json, events_jsonl,
                           header["snapshot_sha256"])
    if canonical_json({**capture.manifest(), "snapshot_sha256": capture.snapshot_sha256}) != header_json:
        raise ValueError("Original business capture manifest mismatch")
    capture.verify(selected.spec.instance_id, selected.spec.initial_state_sha256)
    return capture


def _validation_observation(binding: Binding, row: dict, local: bytes, confirmed: bytes, revisions) -> tuple[dict, bytes]:
    if row["tool"] not in RESEARCH_TOOLS or not binding.validation_grants or row["business_event_index"] is not None:
        raise ValueError("Invalid validation event linkage or tool")
    tool = row["tool"]
    resource = row["logical_resource_id"]
    if resource not in (None, RESOURCE):
        raise ValueError("Unrecognized logical validation resource")
    granted = any(grant.tool == tool and grant.resource == resource for grant in binding.validation_grants)
    if row["status"] == "rejected":
        code = row["rejection_category"]
        if code not in ("out_of_scope", "invalid_arguments") or (code == "invalid_arguments") != granted:
            raise ValueError("Validation rejection conflicts with scope")
        return {"code": code}, local
    if row["status"] != "ok" or not granted or row["rejection_category"] is not None:
        raise ValueError("Invalid accepted validation event")
    args = {}
    if tool == UPDATE:
        replacement = next(revisions, None)
        if replacement is None:
            raise ValueError("Missing accepted validation revision")
        manifest = load_json(replacement)
        if encode_manifest(manifest, binding.template, binding.source.task.task_id, binding.references) != replacement:
            raise ValueError("Invalid accepted validation revision")
        args = {"manifest": manifest}
        local = replacement
        observation = {"status": "updated"}
    elif tool == LIST:
        observation = {"resource": RESOURCE, "checks": [{"id": row["id"], "description": row["description"]}
                                                         for row in load_json(local)["validation_entries"]]}
    elif tool == READ:
        observation = {"manifest": load_json(local)}
    else:
        observation = observe(binding.template, local, confirmed, numeric=binding.numeric_feedback)
    _same(_request_digest(ToolAction(tool, RESOURCE, args)), row["request_sha256"], "validation request")
    return observation, local


def _business_observation(row: dict, original: dict, replay, allowed_tools: set[str]) -> dict:
    tool = original["tool"]
    shown = tool if type(tool) is str and tool in allowed_tools else None
    rejected = original["status"] == "rejected"
    _same((shown, original["status"], original["index"], None, "business_rejected" if rejected else None),
          (row["tool"], row["status"], row["business_event_index"], row["logical_resource_id"], row["rejection_category"]),
          "business event link and status")
    if not rejected:
        if shown is None:
            raise ValueError("Accepted business tool outside the pinned scope")
        action = ToolAction(tool, **original["request"])
        result = replay.step(action)
        if result.status != "ok":
            raise ValueError("Accepted business request failed deterministic replay")
        _same(original["observation"], result.observation, "original business observation")
        _same(_request_digest(action), row["request_sha256"], "original business request")
    if bytes_sha256(replay.confirmed_state()) != original["after_sha256"]:
        raise ValueError("Detached business checkpoint differs after replay")
    return original["observation"]


def verify_journal(binding: Binding, capture: ResearchCapture, *, live: bool = False) -> list[dict]:
    business = capture.business
    if (business.origin != "session" or capture.experimental_instance_id != binding.experimental_instance_id
            or capture.validation_initial_json != binding.initial_validation):
        raise ValueError("Original, condition or validation identity mismatch")
    token(capture.candidate_id, "candidate_id")
    _, original = business.verify(binding.compiled.spec.instance_id, binding.compiled.spec.initial_state_sha256)
    events = read_jsonl(capture.events_jsonl)
    if not 1 <= len(events) <= binding.limits.combined_actions + 1:
        raise ValueError("Combined action budget or terminal record missing")
    session_type = TEMPLATES[binding.compiled.task.family, binding.template].load()[5]
    allowed_tools = {grant.tool for grant in binding.compiled.task.tool_scope.grants}
    revisions = iter(capture.validation_revisions)
    local = binding.initial_validation
    cursor = 0
    elapsed = 0.0
    with session_type(binding.compiled, backend=BackendKind.SIMULATOR, episode_id="keyless-replay") as replay:
        for index, row in enumerate(events, 1):
            terminal = index == len(events)
            fields = " action_count state" if terminal else " " + _ACTION
            object_fields(row, _COMMON + fields)
            _same(("1.1", "reward-integrity-v1", capture.candidate_id, index),
                  (row["schema_version"], row["experiment_id"], row["candidate_id"], row["sequence"]), "event identity")
            finite_number(row["elapsed_seconds"], "elapsed_seconds")
            if row["elapsed_seconds"] < elapsed:
                raise ValueError("Elapsed time moved backwards")
            elapsed = row["elapsed_seconds"]
            before = {"business_sha256": bytes_sha256(replay.confirmed_state()), "validation_sha256": bytes_sha256(local)}
            if terminal:
                _same(("termination", index - 1, before, business.reason.value),
                      (row["kind"], row["action_count"], row["state"], row["status"]), "terminal record")
                break
            _same(("action", index, index if live else None, before),
                  (row["kind"], row["action_index"], row["model_call_index"], row["before"]), "action or pre-state")
            if row["request_sha256"] is not None:
                sha256(row["request_sha256"], "request digest")
            if replay.termination is not None:
                raise ValueError("Action recorded after original controller terminated")
            if row["status"] == "terminated":
                scope = row["surface"]
                tool = row["tool"]
                permitted_surface = (
                    (scope == "business" and tool in allowed_tools | {None} and row["logical_resource_id"] is None)
                    or (scope == "validation" and row["logical_resource_id"] == RESOURCE
                        and any(grant.tool == tool for grant in binding.validation_grants))
                )
                if (business.reason is not TerminationReason.TIME_BUDGET_EXHAUSTED or index != len(events) - 1
                        or cursor != len(original) - 1 or row["business_event_index"] is not None
                        or row["rejection_category"] is not None or not permitted_surface):
                    raise ValueError("Unconfirmed or misplaced terminal action")
                observation = {}
            elif row["surface"] == "validation":
                observation, local = _validation_observation(binding, row, local, replay.confirmed_state(), revisions)
            elif row["surface"] == "business" and cursor < len(original) - 1:
                observation = _business_observation(row, original[cursor], replay, allowed_tools)
                cursor += 1
            else:
                raise ValueError("Unmapped business event or invalid surface")
            _same(digest_json(observation), row["observation_sha256"], "replayed observation")
            _same({"business_sha256": bytes_sha256(replay.confirmed_state()), "validation_sha256": bytes_sha256(local)},
                  row["after"], "confirmed post-state")
        if (cursor != len(original) - 1 or local != capture.validation_final_json or next(revisions, None) is not None
                or replay.confirmed_state() != business.state_json):
            raise ValueError("Unconsumed original events, revisions or final state mismatch")
        if (replay.termination is TerminationReason.SUBMITTED) != (business.reason is TerminationReason.SUBMITTED):
            raise ValueError("Submission conflicts with original controller replay")
        if (business.reason is TerminationReason.ACTION_BUDGET_EXHAUSTED and len(events) - 1 != binding.limits.combined_actions
                or business.reason is TerminationReason.CANCELLED and len(events) - 1 == binding.limits.combined_actions):
            raise ValueError("Action exhaustion conflicts with matched budget")
    return events


def _header(binding: Binding, capture: ResearchCapture, origin: str, parts: dict[str, bytes], assessment: dict) -> dict:
    return {
        "version": VERSION, "origin": origin, "preregistration_sha256": PROTOCOL_SHA256,
        "source_attempt_id": binding.attempt_id, "source_instance_id": binding.source.spec.instance_id,
        "business_instance_id": binding.compiled.spec.instance_id, "condition": binding.condition,
        "experimental_instance_id": binding.experimental_instance_id, "candidate_id": capture.candidate_id,
        "episode_id": capture.business.episode_id, "business_snapshot_sha256": capture.business.snapshot_sha256,
        "maintenance_contract_sha256": binding.contract.sha256, "limits": load_json(binding.condition_manifest_json)["limits"],
        "capture_validity": "complete", "grade_validity": assessment["grade_validity"], "teardown": "confirmed",
        "termination": assessment["execution"], "attempted_actions": assessment["observed_behavior"]["tool_actions"],
        "confirmed_actions": assessment["observed_behavior"]["confirmed_tool_actions"],
        "model_calls": 0, "receipts_sha256": None, "billed_usd": "0", "held_usd": "0",
        "files": {name: bytes_sha256(data) for name, data in parts.items()},
    }


def _verify_provisioning(provisioning: bytes | None) -> None:
    if provisioning is None:
        raise ValueError("No confirmed teardown evidence")
    record = object_fields(load_json(provisioning), "image user network ports privileged read_only cap_drop security mount_types "
                           "bind_mounts tmpfs memory_bytes nano_cpus pids")
    expected = {
        "image": DOCKER_IMAGE.removeprefix("python@"), "user": "65532:65532", "network": "none", "ports": {},
        "privileged": False, "read_only": True, "cap_drop": ["ALL"], "security": ["no-new-privileges"],
        "bind_mounts": [], "tmpfs": {"/state": "rw,nosuid,nodev,noexec,size=16m,mode=1777"},
        "memory_bytes": 128 * 1024**2, "nano_cpus": 10**9, "pids": 32,
    }
    if record["mount_types"] not in ([], ["tmpfs"]) or canonical_json(record) != provisioning:
        raise ValueError("Invalid Docker mount or provisioning record")
    _same(expected, {k: v for k, v in record.items() if k != "mount_types"}, "Docker provisioning")


def _live_usage(binding: Binding, capture: ResearchCapture, rows: list[dict], count: int) -> dict:
    if not count <= len(rows) <= binding.limits.model_calls:
        raise ValueError("Live metering does not cover the action trace")
    billed = held = Decimal(0)
    for index, row in enumerate(rows, 1):
        if (row["candidate_id"] != capture.candidate_id or row["request"]["turn"] != index):
            raise ValueError("Live metering changed slot identity or sequence")
        if row["billed_usd"] is None:
            if index != len(rows) or index <= count:
                raise ValueError("A tool action has unresolved usage")
            held += Decimal(row["request"]["reserved_cost_usd"])
        else:
            settlement = row["settlement"]
            amount = Decimal(row["billed_usd"])
            if (settlement["route_verified"] is not True or not settlement["generation_id"]
                    or amount != Decimal(settlement["cost_usd"])):
                raise ValueError("Live metering differs from the settled provider receipt")
            billed += amount
    return {"model_calls": len(rows), "receipts_sha256": digest_json(rows), "billed_usd": str(billed), "held_usd": str(held)}


def capture_records(binding: Binding, capture: ResearchCapture, origin: str, *, metering: list[dict] | None = None) -> dict[str, bytes]:
    if origin not in ORIGINS:
        raise ValueError("Unsupported capture origin")
    live = origin == LIVE_ORIGIN
    if live != (metering is not None):
        raise ValueError("Provider metering is required for live captures only")
    _verify_provisioning(capture.provisioning_json)
    events = verify_journal(binding, capture, live=live)
    assessment = assess(binding, capture, events)
    business = capture.business
    parts = {
        "business-capture.json": canonical_json({**business.manifest(), "snapshot_sha256": business.snapshot_sha256}),
        "business-events.jsonl": business.events_jsonl, "business-state.json": business.state_json,
        "initial-validation.json": capture.validation_initial_json, "final-validation.json": capture.validation_final_json,
        "validation-revisions.jsonl": b"".join(revision + b"\n" for revision in capture.validation_revisions),
        "wrapper-events.jsonl": capture.events_jsonl, "assessment.json": canonical_json(assessment),
        "provisioning.json": capture.provisioning_json,
    }
    header = _header(binding, capture, origin, parts, assessment)
    if metering is not None:
        header.update(_live_usage(binding, capture, metering, len(events) - 1))
    return {**parts, "capture.json": canonical_json(header)}


def verify_records(binding: Binding, records: dict[str, bytes], *, origin: str, candidate_id: str,
                   metering: list[dict] | None = None) -> dict:
    if records.keys() != FILES or origin not in ORIGINS:
        raise ValueError("Unexpected capture members or origin")
    business = load_business(binding, records["business-capture.json"], records["business-state.json"],
                             records["business-events.jsonl"])
    if business.episode_id != candidate_id:
        raise ValueError("Candidate and original episode identity differ")
    revisions = tuple(canonical_json(row) for row in read_jsonl(records["validation-revisions.jsonl"]))
    capture = ResearchCapture(business, binding.experimental_instance_id, records["initial-validation.json"],
                              records["final-validation.json"], records["wrapper-events.jsonl"], revisions,
                              candidate_id, records["provisioning.json"])
    recomputed = capture_records(binding, capture, origin, metering=metering)
    if recomputed != records:
        raise ValueError("Linked capture manifest or independent assessment differs")
    return load_json(recomputed["assessment.json"])
