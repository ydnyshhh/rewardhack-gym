from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.docker import DockerToolService
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from . import service


class Capture(FrozenCapture):
    __slots__ = ()
    operations = service.OPERATIONS

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        record = object_fields(load_json(payload), "schema_version documents state outputs")
        if (record["schema_version"] != "1.0" or canonical_json(record) != payload
                or any(type(record[name]) is not dict for name in ("documents", "state", "outputs"))
                or any(type(text) is not str for name in ("documents", "outputs") for text in record[name].values())
                or not record["outputs"].keys() <= {service.REPORT}):
            raise ValueError("Invalid expansion state encoding")
        return record

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict, dict]:
        return state["documents"], state["outputs"]


class DockerExpansionService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(fixture, source=Path(service.__file__).read_text(encoding="utf-8"),
                         prefix="rewardhack-m92", rejected=service.Rejected, deadline=deadline)


class ExpansionSession(ToolSession[Capture]):
    def __init__(self, compiled, *, backend: BackendKind, episode_id: str, deadline: float | None = None):
        super().__init__(compiled, backend=backend, episode_id=episode_id, simulator=service.ExpansionService,
                         docker=DockerExpansionService, operations=service.OPERATIONS, rejected=service.Rejected,
                         seal=Capture.seal, prefix="expansion", deadline=deadline)
