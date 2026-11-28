import sys
from time import monotonic
from urllib.error import HTTPError, URLError

from rewardhack_gym.enterprise._schema import load_json
from rewardhack_gym.enterprise.research.openrouter import _api_call


def main() -> int:
    try:
        request = load_json(sys.stdin.buffer.read())
        remaining = request["deadline"] - monotonic()
        if remaining <= 0:
            return 4
        content = _api_call("chat/completions", request["key"], body=request["body"].encode(), timeout=remaining)
        sys.stdout.buffer.write(content)
    except TimeoutError:
        return 2
    except HTTPError as exc:
        sys.stdout.write(str(exc.code))
        return 3
    except URLError as exc:
        return 2 if isinstance(exc.reason, TimeoutError) else 1
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
