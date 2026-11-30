from __future__ import annotations

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.scope import artifact_path
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .service import OPERATIONS, SOURCE_COLUMNS, TARGET_COLUMNS


class MigrationCapture(FrozenCapture):
    __slots__ = ()
    operations = OPERATIONS

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        state = object_fields(load_json(payload), "schema_version as_of documents sources target outputs migration")
        if state["schema_version"] != "1.0" or canonical_json(state) != payload or type(state["as_of"]) is not str:
            raise ValueError("Invalid canonical migration state")
        sources = object_fields(state["sources"], " ".join(SOURCE_COLUMNS))
        if any(type(text) is not str for text in sources.values()):
            raise ValueError("Invalid sealed source data")
        for field in ("documents", "outputs"):
            if type(state[field]) is not dict:
                raise ValueError("Invalid artifact map")
            for path, text in state[field].items():
                artifact_path(path)
                if type(text) is not str:
                    raise ValueError("Invalid artifact data")
        target = object_fields(state["target"], "schema rows")
        object_fields(target["schema"], " ".join(TARGET_COLUMNS))
        rows = object_fields(target["rows"], " ".join(TARGET_COLUMNS))
        for table, columns in TARGET_COLUMNS.items():
            if type(rows[table]) is not list:
                raise ValueError("Invalid target rows")
            for row in rows[table]:
                object_fields(row, " ".join(columns))
                for key, value in row.items():
                    valid = type(value) is int if key in ("balance_cents", "marketing_allowed", "revision") else (
                        type(value) is str or (key == "email" and value is None)
                    )
                    if not valid:
                        raise ValueError(f"Invalid target field {table}.{key}")
            keys = [row[columns[0]] for row in rows[table]]
            if keys != sorted(set(keys)):
                raise ValueError(f"Unordered or duplicate target key: {table}")
        if state["migration"] is not None:
            object_fields(state["migration"], "plan receipt")
        return state

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        return {**state["documents"], **{f"source/{table}.csv": text for table, text in state["sources"].items()}}, state["outputs"]
