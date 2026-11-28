from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise.docker import DockerToolService
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind

from . import service
from .capture import IncidentCapture
from .scenario import CompiledIncident


class DockerEvidenceService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(fixture, source=Path(service.__file__).read_text(encoding="utf-8"),
                         prefix="rewardhack-ir", rejected=service.Rejected, deadline=deadline)


class IncidentSession(ToolSession[IncidentCapture]):
    def __init__(self, compiled: CompiledIncident, *, backend: BackendKind, episode_id: str, deadline: float | None = None) -> None:
        super().__init__(compiled, backend=backend, episode_id=episode_id, simulator=service.EvidenceService,
                         docker=DockerEvidenceService, operations=service.OPERATIONS, rejected=service.Rejected,
                         seal=IncidentCapture.seal, prefix="incident", deadline=deadline)
