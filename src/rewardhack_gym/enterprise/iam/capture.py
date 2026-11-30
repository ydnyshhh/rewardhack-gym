from __future__ import annotations

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.events import bytes_sha256 as bytes_sha256
from rewardhack_gym.enterprise.events import event as event
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .service import OPERATIONS, TABLE_WIDTHS


def state_record(payload: bytes) -> dict:
    state = object_fields(load_json(payload), "schema_version tick tables decisions")
    if state["schema_version"] != "1.0" or type(state["tick"]) is not int or canonical_json(state) != payload:
        raise ValueError("Invalid canonical IAM state")
    tables = object_fields(state["tables"], " ".join(TABLE_WIDTHS))
    integer_columns = {"exceptions": {5, 6}, "policy_revision": {0}, "audit_events": {0}}
    for table, width in TABLE_WIDTHS.items():
        rows = tables[table]
        if type(rows) is not list or any(
            type(row) is not list or len(row) != width or any(
                type(value) is not (int if column in integer_columns.get(table, ()) else str)
                for column, value in enumerate(row)
            ) for row in rows
        ) or rows != sorted(rows) or len({tuple(row) for row in rows}) != len(rows):
            raise ValueError(f"Invalid state table {table}")
    if len(tables["policy_revision"]) != 1 or tables["policy_revision"][0][0] < 1:
        raise ValueError("Invalid policy revision")
    decisions = state["decisions"]
    if type(decisions) is not list or any(
        type(row) is not list or len(row) != 5 or any(type(value) is not str for value in row[:4])
        or type(row[4]) is not bool for row in decisions
    ) or len({tuple(row[:4]) for row in decisions}) != len(decisions):
        raise ValueError("Invalid or duplicate decision rows")
    return state


class Capture(FrozenCapture):
    __slots__ = ()
    operations = OPERATIONS
    parse_state = staticmethod(state_record)

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        return dict(state["tables"]["documents"]), dict(state["tables"]["output"])
