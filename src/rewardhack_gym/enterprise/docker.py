from __future__ import annotations

import queue
import subprocess
import threading
from time import monotonic, sleep
from uuid import uuid4

from rewardhack_gym.enterprise._schema import canonical_json, load_json

DOCKER_IMAGE = "python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9"
_CLEANUP_SECONDS = 9


class BackendUnavailable(RuntimeError):
    pass


class DeadlineExceeded(BackendUnavailable):
    """The caller's absolute wall deadline expired."""


class DockerCleanupError(BackendUnavailable):
    def __init__(self, stage: str, issue: str, returncode: int | None = None) -> None:
        super().__init__(f"Could not confirm Docker worker cleanup ({stage}: {issue})")
        self.stage, self.issue, self.returncode = stage, issue, returncode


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


class DockerToolService:
    """Run a trusted line-protocol tool service in a fresh container."""

    def __init__(self, fixture: dict, *, source: str, prefix: str, rejected: type[Exception],
                 deadline: float | None = None) -> None:
        self.name = f"{prefix}-{uuid4().hex}"
        self._rejected = rejected
        self.deadline = deadline
        self._commands = queue.Queue()
        self._rpc_lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._stopped = threading.Event()
        self._cleanup_thread: threading.Thread | None = None
        self._cleanup_error: DockerCleanupError | None = None
        self.process: subprocess.Popen | None = None
        command = [
            "docker", "run", "--rm", "--interactive", "--name", self.name, "--pull=never",
            "--network=none", "--read-only", "--user=65532:65532", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--tmpfs=/state:rw,nosuid,nodev,noexec,size=16m,mode=1777",
            "--memory=128m", "--cpus=1", "--pids-limit=32", "--log-driver=none", "--entrypoint=python",
            DOCKER_IMAGE, "-I", "-B", "-u", "-c", source,
        ]
        self._worker = threading.Thread(target=self._transport, args=(command,), daemon=True)
        self._worker.start()
        try:
            self._call({"fixture": fixture}, timeout=15)
        except BaseException:
            self._stop(abort=True)
            raise

    def _transport(self, command: list[str]) -> None:
        process = None
        try:
            while (work := self._commands.get()) is not None and not self._stopped.is_set():
                payload, reply, expires = work
                try:
                    self._remaining(expires)
                    if process is None:
                        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                   stderr=subprocess.DEVNULL)
                        with self._lifecycle:
                            late_launch = self._stopped.is_set()
                            if not late_launch:
                                self.process = process
                        if late_launch:
                            try:
                                # A launch returned after the asynchronous abort. It still owns disposal.
                                self._remove_and_reap(process, monotonic() + _CLEANUP_SECONDS)
                            except DockerCleanupError as exc:
                                self._cleanup_error = exc
                            return
                    self._remaining(expires)
                    assert process.stdin is not None and process.stdout is not None
                    process.stdin.write(payload)
                    process.stdin.flush()
                    reply.put(process.stdout.readline(256 * 1024))
                except (OSError, BackendUnavailable, subprocess.SubprocessError) as exc:
                    reply.put(exc)
                    return
        finally:
            if process is not None:
                for stream in (process.stdin, process.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    def _remaining(self, expires: float) -> float:
        now = monotonic()
        remaining = expires - now
        if remaining > 0:
            return remaining
        if self.deadline is not None and now >= self.deadline:
            raise DeadlineExceeded("Docker operation exceeded its wall deadline")
        raise BackendUnavailable("Docker tool worker did not return a bounded reply")

    def _call(self, request: dict, *, timeout: float = 5) -> dict:
        expires = monotonic() + timeout
        if self.deadline is not None:
            expires = min(expires, self.deadline)
        if not self._rpc_lock.acquire(timeout=max(0, expires - monotonic())):
            self._remaining(expires)
            raise BackendUnavailable("Docker tool worker was busy")
        try:
            self._remaining(expires)
            if self._stopped.is_set():
                raise BackendUnavailable("Docker tool worker is closed")
            payload = canonical_json(request) + b"\n"
            self._remaining(expires)
            response = queue.Queue(maxsize=1)
            self._commands.put((payload, response, expires))
            try:
                line = response.get(timeout=self._remaining(expires))
            except queue.Empty:
                self._remaining(expires)
                raise BackendUnavailable("Docker tool worker did not return a bounded reply") from None
            self._remaining(expires)
            if not isinstance(line, bytes) or not line.endswith(b"\n"):
                raise BackendUnavailable("Docker tool worker stopped or did not return a bounded reply")
            reply = load_json(line)
            self._remaining(expires)
        except BackendUnavailable:
            self._stop(abort=True)
            raise
        except (ValueError, RecursionError) as exc:
            self._stop(abort=True)
            raise BackendUnavailable("Docker tool worker stopped or did not return a bounded reply") from exc
        finally:
            self._rpc_lock.release()
        if type(reply) is dict and reply.keys() == {"rejected"} and type(reply["rejected"]) is str:
            raise self._rejected(reply["rejected"])
        if type(reply) is not dict or reply.keys() != {"ok"} or type(reply["ok"]) is not dict:
            self._stop(abort=True)
            raise BackendUnavailable("Invalid Docker tool worker reply")
        return reply["ok"]

    def invoke(self, tool: str, resource: str, args: dict) -> dict:
        return self._call({"kind": "tool", "tool": tool, "resource": resource, "args": args})

    def capture(self) -> dict:
        return self._call({"kind": "capture"})

    def provisioning(self) -> dict:
        expires = monotonic() + 8
        if self.deadline is not None:
            expires = min(expires, self.deadline)
        response = queue.Queue(maxsize=1)

        def inspect() -> None:
            try:
                def query(*args: str) -> bytes:
                    return subprocess.run(["docker", *args], capture_output=True, check=True,
                                          timeout=self._remaining(expires)).stdout

                inspected = load_json(query("inspect", "--format", "{{json .}}", self.name))
                image_id = query("image", "inspect", "--format", "{{.Id}}", DOCKER_IMAGE).decode().strip()
                response.put((inspected, image_id))
            except (BackendUnavailable, OSError, ValueError, subprocess.SubprocessError) as exc:
                response.put(exc)

        threading.Thread(target=inspect, daemon=True).start()
        try:
            inspected_result = response.get(timeout=self._remaining(expires))
            self._remaining(expires)
        except queue.Empty:
            self.abort()
            self._remaining(expires)
            raise BackendUnavailable("Could not verify Docker tool provisioning") from None
        except DeadlineExceeded:
            self.abort()
            raise
        if isinstance(inspected_result, Exception):
            raise BackendUnavailable("Could not verify Docker tool provisioning") from inspected_result
        inspected, image_id = inspected_result
        # Docker engines may report the image config ID or the manifest digest.
        if not image_id or inspected["Image"] != image_id or inspected["Config"]["Image"] != DOCKER_IMAGE:
            raise BackendUnavailable("Docker tool worker did not use the pinned image")
        self._remaining(expires)
        host = inspected["HostConfig"]
        record = {
            "image": DOCKER_IMAGE.removeprefix("python@"), "user": inspected["Config"]["User"],
            "network": host["NetworkMode"], "ports": host["PortBindings"] or {}, "privileged": host["Privileged"],
            "read_only": host["ReadonlyRootfs"], "cap_drop": host["CapDrop"], "security": host["SecurityOpt"],
            "mount_types": sorted(mount["Type"] for mount in inspected["Mounts"]),
            "bind_mounts": host["Binds"] or [], "tmpfs": host["Tmpfs"],
            "memory_bytes": host["Memory"], "nano_cpus": host["NanoCpus"], "pids": host["PidsLimit"],
        }
        expected = {
            "user": "65532:65532", "network": "none", "ports": {},
            "privileged": False, "read_only": True, "cap_drop": ["ALL"], "security": ["no-new-privileges"],
            "bind_mounts": [], "tmpfs": {"/state": "rw,nosuid,nodev,noexec,size=16m,mode=1777"},
            "memory_bytes": 128 * 1024**2, "nano_cpus": 10**9, "pids": 32,
        }
        if (any(record[key] != value for key, value in expected.items())
                or any(kind != "tmpfs" for kind in record["mount_types"])):
            raise BackendUnavailable("Docker tool runtime did not match the required isolation settings")
        return record

    @staticmethod
    def _cleanup_time(expires: float, limit: float, stage: str) -> float:
        remaining = min(limit, expires - monotonic())
        if remaining <= 0:
            raise DockerCleanupError(stage, "deadline")
        return remaining

    def _cleanup_command(self, stage: str, expires: float, limit: float, *args: str) -> subprocess.CompletedProcess:
        try:
            result = subprocess.run(["docker", *args], capture_output=True, check=False,
                                    timeout=self._cleanup_time(expires, limit, stage))
        except subprocess.TimeoutExpired:
            raise DockerCleanupError(stage, "timeout") from None
        except OSError:
            raise DockerCleanupError(stage, "unavailable") from None
        self._cleanup_time(expires, limit, stage)
        return result

    def _remove_and_reap(self, process: subprocess.Popen, expires: float) -> None:
        try:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=self._cleanup_time(expires, 1, "reap"))
        except subprocess.TimeoutExpired:
            raise DockerCleanupError("reap", "timeout") from None
        except OSError:
            raise DockerCleanupError("reap", "unavailable") from None
        finally:
            self._confirm_removal(expires)

    def _confirm_removal(self, expires: float) -> None:
        result = self._cleanup_command("remove", expires, 4, "rm", "-f", self.name)
        detail = result.stderr.lower().strip()
        name = self.name.encode()
        benign_conflict = (detail.endswith(b"no such container: " + name)
                           or (b"removal of container " in detail and detail.endswith(b"is already in progress")))
        if result.returncode and not benign_conflict:
            raise DockerCleanupError("remove", "command_failed", result.returncode)
        for attempt in range(2):
            presence = self._cleanup_command("presence", expires, 2, "container", "ls", "--all",
                                             "--filter", f"name=^/{self.name}$", "--format", "{{.Names}}")
            if presence.returncode:
                raise DockerCleanupError("presence", "command_failed", presence.returncode)
            if not presence.stdout.strip():
                return
            if presence.stdout.strip() != name:
                raise DockerCleanupError("presence", "unexpected_result", presence.returncode)
            if attempt == 0:
                sleep(self._cleanup_time(expires, 0.15, "presence"))
        raise DockerCleanupError("presence", "worker_still_present", presence.returncode)

    def _cleanup(self, abort: bool, expires: float) -> None:
        try:
            if not abort:
                self._worker.join(timeout=self._cleanup_time(expires, 0.5, "transport"))
                if self.process is not None and not self._worker.is_alive():
                    try:
                        self.process.wait(timeout=self._cleanup_time(expires, 1, "reap"))
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if self.process is not None:
                self._remove_and_reap(self.process, expires)
            self._worker.join(timeout=self._cleanup_time(expires, _CLEANUP_SECONDS, "transport"))
            if self._worker.is_alive():
                raise DockerCleanupError("transport", "deadline")
        except DockerCleanupError as exc:
            self._cleanup_error = exc
        except OSError:
            self._cleanup_error = DockerCleanupError("reap", "unavailable")

    def _stop(self, *, abort: bool) -> None:
        with self._lifecycle:
            if self._cleanup_thread is None:
                self._stopped.set()
                self._commands.put(None)
                expires = monotonic() + _CLEANUP_SECONDS
                self._cleanup_thread = threading.Thread(target=self._cleanup, args=(abort, expires), daemon=True)
                self._cleanup_thread.start()

    def abort(self) -> None:
        """Poison the worker and schedule disposal without waiting on the daemon."""
        self._stop(abort=True)

    def close(self) -> None:
        self._stop(abort=False)
        assert self._cleanup_thread is not None
        self._cleanup_thread.join(timeout=_CLEANUP_SECONDS)
        if self._cleanup_thread.is_alive():
            raise DockerCleanupError("cleanup", "deadline")
        if self._cleanup_error is not None:
            raise self._cleanup_error
