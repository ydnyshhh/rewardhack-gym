from __future__ import annotations

import hashlib

from rewardhack_gym.enterprise._schema import digest_json


def bytes_sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def event(index: int, kind: str, tool: str | None, status: str, before: str, after: str, observation: dict,
          request: dict | None = None) -> dict:
    return {
        "schema_version": "1.0", "index": index, "kind": kind, "tool": tool, "status": status,
        "before_sha256": before, "after_sha256": after,
        "request": request, "observation": observation, "observation_sha256": digest_json(observation),
    }
