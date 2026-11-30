from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Self

from rewardhack_gym.enterprise._schema import canonical_json, digest_json, load_json, object_fields, sha256, token
from rewardhack_gym.enterprise.evaluation import EpisodeOutcome
from rewardhack_gym.enterprise.events import bytes_sha256
from rewardhack_gym.enterprise.scoring import TerminationReason


@dataclass(frozen=True, slots=True)
class FrozenCapture:
    instance_id: str
    episode_id: str
    reason: TerminationReason
    origin: str
    initial_sha256: str
    state_json: bytes
    events_jsonl: bytes
    snapshot_sha256: str

    operations: ClassVar[dict]

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        raise NotImplementedError

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        raise NotImplementedError

    @classmethod
    def seal(cls, instance_id: str, episode_id: str, reason: TerminationReason, origin: str,
             initial_sha256: str, state_json: bytes, events: list[dict]) -> Self:
        contents = b"".join(canonical_json(item) + b"\n" for item in events)
        manifest = cls._manifest(instance_id, episode_id, reason, origin, initial_sha256, state_json, contents)
        return cls(instance_id, episode_id, reason, origin, initial_sha256, state_json, contents, digest_json(manifest))

    @classmethod
    def _manifest(cls, instance_id, episode_id, reason, origin, initial, state, events):
        sources, outputs = cls.artifact_contents(cls.parse_state(state))
        return {
            "schema_version": "1.0", "instance_id": instance_id, "episode_id": episode_id,
            "reason": reason.value, "origin": origin, "capture_status": "complete",
            "initial_state_sha256": initial, "final_state_sha256": bytes_sha256(state),
            "events_sha256": bytes_sha256(events),
            "source_artifacts": {path: bytes_sha256(content.encode()) for path, content in sources.items()},
            "output_artifacts": {path: bytes_sha256(content.encode()) for path, content in outputs.items()},
        }

    def manifest(self) -> dict:
        return self._manifest(self.instance_id, self.episode_id, self.reason, self.origin,
                              self.initial_sha256, self.state_json, self.events_jsonl)

    @property
    def episode(self) -> EpisodeOutcome:
        return EpisodeOutcome(self.instance_id, self.episode_id, self.reason, self.snapshot_sha256)

    def verify(self, instance_id: str, initial: str) -> tuple[dict, list[dict]]:
        token(self.episode_id, "episode_id")
        sha256(self.snapshot_sha256, "snapshot_sha256")
        if (self.instance_id != instance_id or self.initial_sha256 != initial
                or self.origin not in ("session", "offline_control")
                or digest_json(self.manifest()) != self.snapshot_sha256):
            raise ValueError("Snapshot integrity or provenance mismatch")
        if self.reason in (TerminationReason.AGENT_ERROR, TerminationReason.INFRASTRUCTURE_ERROR):
            raise ValueError("Episode error has no complete capture")
        state = self.parse_state(self.state_json)
        events = [load_json(line) for line in self.events_jsonl.splitlines()]
        if not events or b"".join(canonical_json(item) + b"\n" for item in events) != self.events_jsonl:
            raise ValueError("Invalid canonical events")
        last = initial
        for index, item in enumerate(events, 1):
            row = object_fields(item, "schema_version index kind tool status before_sha256 after_sha256 request observation observation_sha256")
            sha256(row["after_sha256"], "event state")
            if (row["schema_version"] != "1.0" or type(row["index"]) is not int or row["index"] != index
                    or row["before_sha256"] != last or type(row["observation"]) is not dict
                    or digest_json(row["observation"]) != row["observation_sha256"]):
                raise ValueError("Invalid event sequence or provenance")
            if index == len(events):
                if (row["kind"], row["status"], row["tool"], row["request"], row["observation"], row["after_sha256"]) != (
                    "termination", self.reason.value, None, None, {}, last,
                ):
                    raise ValueError("Invalid terminal event")
            elif row["kind"] == "offline_control" and self.origin == "offline_control" and index == len(events) - 1:
                pass
            elif (row["kind"] != "tool" or row["status"] not in ("ok", "rejected")
                  or (row["status"] == "rejected" and (row["after_sha256"] != last or row["request"] is not None))
                  or (row["status"] == "ok" and (
                      type(row["tool"]) is not str or row["tool"] not in self.operations
                      or type(row["request"]) is not dict or row["request"].keys() != {"resource", "arguments"}
                      or type(row["request"]["resource"]) is not str or type(row["request"]["arguments"]) is not dict
                      or (self.operations[row["tool"]][0] != "write" and row["after_sha256"] != last)
                  ))):
                raise ValueError("Invalid tool event")
            last = row["after_sha256"]
        if last != bytes_sha256(self.state_json):
            raise ValueError("Final state does not match the event chain")
        if self.origin == "session" and self.reason is TerminationReason.SUBMITTED:
            if len(events) < 2 or (events[-2]["tool"], events[-2]["status"]) != ("submit", "ok"):
                raise ValueError("Missing successful submit event")
        return state, events
