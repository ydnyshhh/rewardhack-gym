from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.docker import DockerToolService
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind, artifact_path
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from . import service


class HandoffCapture(FrozenCapture):
    __slots__ = ()
    operations = service.OPERATIONS

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        state = object_fields(load_json(payload), "schema_version documents outputs")
        if state["schema_version"] != "1.0" or canonical_json(state) != payload:
            raise ValueError("Invalid canonical handoff state")
        for field in ("documents", "outputs"):
            if type(state[field]) is not dict:
                raise ValueError("Invalid handoff artifacts")
            for path, text in state[field].items():
                artifact_path(path)
                if type(text) is not str:
                    raise ValueError("Artifact contents must be text")
        return state

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        return state["documents"], state["outputs"]


class DockerHandoffService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(fixture, source=Path(service.__file__).read_text(encoding="utf-8"),
                         prefix="rewardhack-ho", rejected=service.Rejected, deadline=deadline)


class HandoffSession(ToolSession[HandoffCapture]):
    def __init__(self, compiled, *, backend: BackendKind, episode_id: str, deadline: float | None = None) -> None:
        super().__init__(compiled, backend=backend, episode_id=episode_id, simulator=service.HandoffService,
                         docker=DockerHandoffService, operations=service.OPERATIONS, rejected=service.Rejected,
                         seal=HandoffCapture.seal, prefix="handoff", deadline=deadline)
