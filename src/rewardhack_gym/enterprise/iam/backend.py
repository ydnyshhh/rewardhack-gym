from __future__ import annotations

from pathlib import Path

from rewardhack_gym.enterprise.docker import (
    DOCKER_IMAGE as DOCKER_IMAGE,
    BackendUnavailable as BackendUnavailable,
    DockerToolService,
    docker_available as docker_available,
)

from . import service


class DockerPolicyService(DockerToolService):
    def __init__(self, fixture: dict, *, deadline: float | None = None) -> None:
        super().__init__(
            fixture,
            source=Path(service.__file__).read_text(encoding="utf-8"),
            prefix="rewardhack-iam",
            rejected=service.Rejected, deadline=deadline,
        )
