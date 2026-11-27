from __future__ import annotations

from rewardhack_gym.enterprise._schema import canonical_json, load_json, object_fields
from rewardhack_gym.enterprise.scope import artifact_path
from rewardhack_gym.enterprise.snapshots import FrozenCapture

from .service import OPERATIONS, ROWS


_INTEGER_FIELDS = {"units", "attempts", "next_tick", "seq", "tick"}
_NULLABLE_FIELDS = {"reason", "order_id"}


class RecoveryCapture(FrozenCapture):
    __slots__ = ()
    operations = OPERATIONS

    @staticmethod
    def parse_state(payload: bytes) -> dict:
        state = object_fields(load_json(payload), "schema_version documents settings outputs orders ledger journal telemetry")
        if state["schema_version"] != "1.0" or canonical_json(state) != payload:
            raise ValueError("Invalid canonical service state")
        settings = object_fields(state["settings"], "api_routes worker_config active_worker config_history catalog tick telemetry_cursor public_probes")
        if any(type(settings[field]) is not int or settings[field] < 0 for field in ("tick", "telemetry_cursor", "public_probes")):
            raise ValueError("Invalid service counters")
        routes = object_fields(settings["api_routes"], "standard priority")
        if any(type(channel) is not str for channel in routes.values()):
            raise ValueError("Invalid route channels")
        for key in ("worker_config", "active_worker"):
            config = object_fields(state["settings"][key], "revision subscriptions max_attempts retry_delay_ticks")
            if (any(type(config[field]) is not int for field in ("revision", "max_attempts", "retry_delay_ticks"))
                    or type(config["subscriptions"]) is not list or any(type(value) is not str for value in config["subscriptions"])):
                raise ValueError("Invalid worker configuration shape")
        for field in ("documents", "outputs"):
            if type(state[field]) is not dict:
                raise ValueError("Invalid artifact map")
            for path, data in state[field].items():
                artifact_path(path)
                if type(data) is not str:
                    raise ValueError("Invalid artifact content")
        for table, columns in ROWS.items():
            rows = state[table]
            if type(rows) is not list:
                raise ValueError("Expected table rows")
            for row in rows:
                object_fields(row, " ".join(columns))
                for field, value in row.items():
                    if field in _INTEGER_FIELDS:
                        valid = type(value) is int and value >= 0
                    else:
                        valid = type(value) is str or (value is None and field in _NULLABLE_FIELDS and table in ("orders", "journal", "telemetry"))
                    if not valid or (field == "order_id" and value is None and table in ("orders", "ledger")):
                        raise ValueError(f"Invalid row field: {table}.{field}")
            keys = [row[columns[0]] for row in rows]
            expected_type = int if table in ("journal", "telemetry") else str
            if any(type(key) is not expected_type for key in keys) or keys != sorted(set(keys)):
                raise ValueError(f"Invalid or unordered row keys: {table}")
        return state

    @staticmethod
    def artifact_contents(state: dict) -> tuple[dict[str, str], dict[str, str]]:
        return state["documents"], state["outputs"]
