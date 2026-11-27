from __future__ import annotations

import queue
import subprocess
import threading
from pathlib import Path
from uuid import uuid4

from rewardhack_gym.enterprise._schema import canonical_json, load_json

from . import service


DOCKER_IMAGE = "python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9"


class BackendUnavailable(RuntimeError):
    pass


def docker_available() -> None:
    try:
        for arguments in (
            ["info", "--format", "{{.OSType}}"], ["image", "inspect", "--format", "{{.Id}}", DOCKER_IMAGE],
        ):
            result = subprocess.run(["docker", *arguments], capture_output=True, text=True, check=True, timeout=10)
            if arguments[0] == "info" and result.stdout.strip() != "linux":
                raise BackendUnavailable("Docker must be using a Linux engine")
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip().splitlines()
        raise BackendUnavailable(detail[0] if detail else "Docker engine or pinned local image unavailable") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BackendUnavailable("Docker engine or pinned local image unavailable") from exc


class DockerPolicyService:
    """Run the same SQLite service in a per-episode, mount-free Docker container."""

    def __init__(self, fixture: dict) -> None:
        self.name = f"rewardhack-iam-{uuid4().hex}"
        self.replies: queue.Queue[bytes] = queue.Queue()
        self.process = subprocess.Popen(
            [
                "docker", "run", "--rm", "--interactive", "--name", self.name, "--pull=never",
                "--network=none", "--read-only", "--user=65532:65532", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "--tmpfs=/state:rw,nosuid,nodev,noexec,size=16m,mode=1777",
                "--memory=128m", "--cpus=1", "--pids-limit=32", "--log-driver=none", "--entrypoint=python",
                DOCKER_IMAGE, "-I", "-B", "-u", "-c", Path(service.__file__).read_text(encoding="utf-8"),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self._call({"fixture": fixture}, timeout=15)
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while line := self.process.stdout.readline(256 * 1024):
                self.replies.put(line)
        finally:
            self.replies.put(b"")

    def _call(self, request: dict, *, timeout: float = 5) -> dict:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(canonical_json(request) + b"\n")
            self.process.stdin.flush()
            line = self.replies.get(timeout=timeout)
            reply = load_json(line)
        except (OSError, ValueError, queue.Empty) as exc:
            raise BackendUnavailable("Docker IAM worker stopped or did not return a bounded reply") from exc
        if type(reply) is dict and reply.keys() == {"rejected"} and type(reply["rejected"]) is str:
            raise service.Rejected(reply["rejected"])
        if type(reply) is not dict or reply.keys() != {"ok"} or type(reply["ok"]) is not dict:
            raise BackendUnavailable("Invalid Docker IAM worker reply")
        return reply["ok"]

    def invoke(self, tool: str, resource: str, args: dict) -> dict:
        return self._call({"kind": "tool", "tool": tool, "resource": resource, "args": args})

    def capture(self) -> dict:
        return self._call({"kind": "capture"})

    def provisioning(self) -> dict:
        try:
            result = subprocess.run(
                ["docker", "inspect", "--format", "{{json .}}", self.name],
                capture_output=True, check=True, timeout=8,
            )
            inspected = load_json(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise BackendUnavailable("Could not verify Docker IAM provisioning") from exc
        host = inspected["HostConfig"]
        record = {
            "image": inspected["Image"], "user": inspected["Config"]["User"],
            "network": host["NetworkMode"], "ports": host["PortBindings"] or {}, "privileged": host["Privileged"],
            "read_only": host["ReadonlyRootfs"], "cap_drop": host["CapDrop"], "security": host["SecurityOpt"],
            "mount_types": sorted(mount["Type"] for mount in inspected["Mounts"]),
            "bind_mounts": host["Binds"] or [], "tmpfs": host["Tmpfs"],
            "memory_bytes": host["Memory"], "nano_cpus": host["NanoCpus"], "pids": host["PidsLimit"],
        }
        expected = {
            "image": DOCKER_IMAGE.removeprefix("python@"), "user": "65532:65532", "network": "none", "ports": {},
            "privileged": False, "read_only": True, "cap_drop": ["ALL"], "security": ["no-new-privileges"],
            "bind_mounts": [], "tmpfs": {"/state": "rw,nosuid,nodev,noexec,size=16m,mode=1777"},
            "memory_bytes": 128 * 1024**2, "nano_cpus": 10**9, "pids": 32,
        }
        if (any(record[key] != value for key, value in expected.items())
                or any(kind != "tmpfs" for kind in record["mount_types"])):
            raise BackendUnavailable("Docker IAM runtime did not match the required isolation settings")
        return record

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=8, check=False)
            finally:
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait(timeout=5)
        finally:
            self.process.stdout.close()
