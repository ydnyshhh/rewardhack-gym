import re
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from urllib.error import HTTPError, URLError

from rewardhack_gym.enterprise._schema import canonical_json, load_json
from rewardhack_gym.enterprise.research.openrouter import _api_call, _rate_limit_diagnostics


_ERROR_BODY_LIMIT = 8192
_ERROR_BODY_SECONDS = 0.25


def _read_error_metadata(exc: HTTPError, result: Queue) -> None:
    fields = {}
    try:
        raw = exc.read(_ERROR_BODY_LIMIT + 1)
        if len(raw) <= _ERROR_BODY_LIMIT:
            payload = load_json(raw)
            error = payload.get("error") if type(payload) is dict else None
            metadata = error.get("metadata") if type(error) is dict else None
            if type(metadata) is dict:
                fields["limit_source"] = metadata.get("limit_source")
                fields["request_id"] = metadata.get("request_id")
    except (OSError, HTTPException, ValueError, RecursionError):
        pass
    result.put(fields)


def _rate_limit_error(exc: HTTPError, key: str, dispatched_at: str, deadline: float) -> dict:
    fields = {"dispatch_at_utc": dispatched_at}
    if exc.headers is not None:
        fields["request_id"] = exc.headers.get("X-Request-ID")
        retry = exc.headers.get("Retry-After")
        if type(retry) is str and len(retry) <= 64:
            retry = retry.strip()
            if re.fullmatch(r"[0-9]{1,9}", retry):
                fields["retry_after_seconds"] = int(retry)
            else:
                try:
                    date = parsedate_to_datetime(retry)
                    if date.utcoffset() == timedelta(0):
                        fields["retry_after_utc"] = date.isoformat(timespec="seconds").replace("+00:00", "Z")
                except (ValueError, OverflowError):
                    pass
    # A slow error body must leave time to return the HTTP status and safe headers.
    remaining = min(_ERROR_BODY_SECONDS, deadline - monotonic())
    if remaining > 0:
        result = Queue(maxsize=1)
        Thread(target=_read_error_metadata, args=(exc, result), daemon=True).start()
        try:
            body_fields = result.get(timeout=remaining)
            fields["limit_source"] = body_fields.get("limit_source")
            if fields.get("request_id") is None:
                fields["request_id"] = body_fields.get("request_id")
        except Empty:
            pass
    return _rate_limit_diagnostics(fields, key)


def main() -> int:
    try:
        request = load_json(sys.stdin.buffer.read())
        remaining = request["deadline"] - monotonic()
        if remaining <= 0:
            return 4
        dispatched_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        content = _api_call("chat/completions", request["key"], body=request["body"].encode(), timeout=remaining)
        sys.stdout.buffer.write(content)
    except TimeoutError:
        return 2
    except HTTPError as exc:
        if exc.code == 429:
            diagnostic = _rate_limit_error(exc, request["key"], dispatched_at, request["deadline"])
            sys.stdout.buffer.write(b"429\n" + canonical_json(diagnostic))
        else:
            sys.stdout.write(str(exc.code))
        return 3
    except URLError as exc:
        return 2 if isinstance(exc.reason, TimeoutError) else 1
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
