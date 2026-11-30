from __future__ import annotations

from collections.abc import Callable
from time import monotonic

from rewardhack_gym.enterprise.runtime import ToolAction as ToolAction
from rewardhack_gym.enterprise.runtime import ToolResult as ToolResult
from rewardhack_gym.enterprise.runtime import ToolSession
from rewardhack_gym.enterprise.scope import BackendKind

from .backend import DockerPolicyService
from .capture import Capture
from .scenario import CompiledIAM
from .service import OPERATIONS, PolicyService, Rejected


class IAMSession(ToolSession[Capture]):
    def __init__(self, compiled: CompiledIAM, *, backend: BackendKind, episode_id: str,
                 clock: Callable[[], float] = monotonic, deadline: float | None = None) -> None:
        super().__init__(
            compiled, backend=backend, episode_id=episode_id, clock=clock, simulator=PolicyService,
            docker=DockerPolicyService, operations=OPERATIONS, rejected=Rejected, seal=Capture.seal, prefix="iam", deadline=deadline,
        )
