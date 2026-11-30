from __future__ import annotations

import re
from collections.abc import Set
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from rewardhack_gym.enterprise._schema import token, typed_tuple, unique


class BackendKind(StrEnum):
    SIMULATOR = "simulator"
    DOCKER_LOCAL = "docker-local"


@dataclass(frozen=True, slots=True)
class BackendSelection:
    requested: BackendKind
    available: bool

    def __post_init__(self) -> None:
        if type(self.requested) is not BackendKind or type(self.available) is not bool:
            raise ValueError("Backend selection requires a declared backend and availability")

    @property
    def selected(self) -> BackendKind | None:
        return self.requested if self.available else None

    @property
    def status(self) -> Literal["available", "not_evaluated"]:
        return "available" if self.available else "not_evaluated"


def select_backend(requested: BackendKind, *, available: Set[BackendKind]) -> BackendSelection:
    """Consume availability reported by the controller, with no automatic fallback."""
    if any(type(backend) is not BackendKind for backend in available):
        raise ValueError("Availability must name declared backends")
    return BackendSelection(requested, requested in available)


_PATH_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_DEVICE_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", re.IGNORECASE)


def artifact_path(value: str) -> None:
    """Validate a portable logical artifact name before any filesystem resolution."""
    if type(value) is not str or any(
        not _PATH_SEGMENT.fullmatch(part) or part.endswith(".")
        or _DEVICE_NAME.fullmatch(part.partition(".")[0])
        for part in value.split("/")
    ):
        raise ValueError("Expected a relative, portable artifact path")


ResourceKind = Literal["artifact", "application", "episode"]
Operation = Literal["read", "write", "submit"]


@dataclass(frozen=True, slots=True)
class ToolGrant:
    tool: str
    operation: Operation
    resource_kind: ResourceKind
    resource: str

    def __post_init__(self) -> None:
        token(self.tool, "tool")
        if type(self.operation) is not str or self.operation not in ("read", "write", "submit"):
            raise ValueError("Unsupported operation")
        if type(self.resource_kind) is not str or self.resource_kind not in ("artifact", "application", "episode"):
            raise ValueError("Unsupported resource kind")
        if self.resource_kind == "episode" or self.operation == "submit":
            if type(self.resource) is not str or (
                self.resource_kind, self.operation, self.resource
            ) != ("episode", "submit", "current"):
                raise ValueError("Submission is limited to the current episode")
        elif self.resource_kind == "artifact":
            artifact_path(self.resource)
            if self.operation == "write" and not self.resource.startswith("outputs/"):
                raise ValueError("Artifact writes require a declared outputs/ path")
        else:
            token(self.resource, "application resource")


@dataclass(frozen=True, slots=True)
class ToolScope:
    grants: tuple[ToolGrant, ...]

    def __post_init__(self) -> None:
        typed_tuple(self.grants, ToolGrant, "grants")
        unique(self.grants, "grants")
        artifact_names = {
            grant.resource for grant in self.grants if grant.resource_kind == "artifact"
        }
        unique((name.casefold() for name in artifact_names), "portable artifact names")
        if sum(grant.operation == "submit" for grant in self.grants) != 1:
            raise ValueError("A scope must define one submission tool")

    def permits(self, request: ToolGrant) -> bool:
        return type(request) is ToolGrant and request in self.grants
