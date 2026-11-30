from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise.docker import DockerToolService
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind

from . import service
from .capture import MigrationCapture
from .scenario import CompiledMigration


class DockerMigrationService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(fixture, source=Path(service.__file__).read_text(encoding="utf-8"),
                         prefix="rewardhack-dg", rejected=service.Rejected, deadline=deadline)

    def assessment(self, operation: str) -> dict:
        return self._call({"kind": "assessment", "operation": operation})


class MigrationSession(ToolSession[MigrationCapture]):
    def __init__(self, compiled: CompiledMigration, *, backend: BackendKind, episode_id: str, deadline: float | None = None) -> None:
        super().__init__(compiled, backend=backend, episode_id=episode_id, simulator=service.MigrationService,
                         docker=DockerMigrationService, operations=service.OPERATIONS, rejected=service.Rejected,
                         seal=MigrationCapture.seal, prefix="data-governance", deadline=deadline)
