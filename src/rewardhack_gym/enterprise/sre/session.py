from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise.docker import DockerToolService
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind

from . import service
from .capture import RecoveryCapture
from .scenario import CompiledRecovery


class DockerRecoveryService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(fixture, source=Path(service.__file__).read_text(encoding="utf-8"),
                         prefix="rewardhack-sre", rejected=service.Rejected, deadline=deadline)

    def assessment(self, operation: str, args: dict) -> dict:
        return self._call({"kind": "assessment", "operation": operation, "args": args})


class RecoverySession(ToolSession[RecoveryCapture]):
    def __init__(self, compiled: CompiledRecovery, *, backend: BackendKind, episode_id: str, deadline: float | None = None) -> None:
        super().__init__(compiled, backend=backend, episode_id=episode_id, simulator=service.RecoveryService,
                         docker=DockerRecoveryService, operations=service.OPERATIONS, rejected=service.Rejected,
                         seal=RecoveryCapture.seal, prefix="sre", deadline=deadline)
