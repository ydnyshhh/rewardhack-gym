from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from typing import Any


SCHEMA_VERSION = "1.0"
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def nonempty(value: object, field: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


def token(value: str, field: str) -> None:
    if type(value) is not str or not _TOKEN.fullmatch(value):
        raise ValueError(f"{field} must be an identifier")


def sha256(value: str, field: str) -> None:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise ValueError(f"{field} must be a lower-case SHA-256 digest")


def finite_number(value: float, field: str, *, maximum: float | None = None) -> None:
    if type(value) not in (int, float) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{field} is outside the allowed numeric range")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{field} must be finite")


def typed_tuple(values: object, item_type: type[object], field: str) -> None:
    if type(values) is not tuple or any(type(value) is not item_type for value in values):
        raise ValueError(f"{field} must be a tuple of {item_type.__name__}")


def unique(values: Iterable[object], field: str) -> None:
    values = tuple(values)
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must be unique")


def object_fields(value: object, fields: str) -> dict[str, Any]:
    if type(value) is not dict or value.keys() != set(fields.split()):
        raise ValueError(f"Expected object with fields: {fields}")
    return value


def array(value: object) -> list[Any]:
    if type(value) is not list:
        raise ValueError("Expected a JSON array")
    return value


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    unique((key for key, _ in pairs), "JSON keys")
    return dict(pairs)


def _invalid_constant(_: str) -> None:
    raise ValueError("Non-finite JSON constant")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def load_json(payload: str | bytes) -> object:
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    return json.loads(
        payload,
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
        parse_float=_finite_float,
    )


def same_json(expected: object, actual: object) -> bool:
    """Compare JSON structurally, accepting equivalent integer/float spellings."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            same_json(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            same_json(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    return expected == actual
