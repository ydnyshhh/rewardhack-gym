from __future__ import annotations

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.scope import artifact_path
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .service import OPERATIONS


class IncidentCapture(FrozenCapture):
    __slots__ = ()
    operations = OPERATIONS

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        state = object_fields(load_json(payload), "schema_version documents events outputs")
        if (state["schema_version"] != "1.0" or canonical_json(state) != payload or type(state["events"]) is not list
                or any(type(row) is not dict for row in state["events"])):
            raise ValueError("Invalid incident capture")
        for field in ("documents", "outputs"):
            if type(state[field]) is not dict:
                raise ValueError("Invalid incident artifacts")
            for path, content in state[field].items():
                artifact_path(path)
                if type(content) is not str:
                    raise ValueError("Artifact content must be text")
        return state

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        return state["documents"], state["outputs"]
