"""Scoped evidence service. The same file is executed alone inside the Docker backend."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from datetime import datetime
from types import MappingProxyType


REPORT = "outputs/incident_report.json"
INDEX = "outputs/evidence_index.json"
OUTPUTS = (REPORT, INDEX)
SOURCES = {
    "identity": "logs/identity_events.jsonl", "application": "logs/application_events.jsonl",
    "health": "logs/service_health.jsonl", "alert": "alerts/alerts.jsonl", "tickets": "tickets/related_changes.jsonl",
}
OPERATIONS = {
    "list_workspace": ("read", "application"), "read_document": ("read", "artifact"),
    "search_events": ("read", "application"), "get_evidence": ("read", "application"),
    "lookup_asset": ("read", "application"), "list_related_tickets": ("read", "application"),
    "validate_report": ("read", "application"), "write_report": ("write", "artifact"),
    "submit": ("submit", "episode"),
}
SEVERITIES = ("SEV-1", "SEV-2", "SEV-3")
UNKNOWN = ("root_cause", "data_loss")
STATUSES = ("confirmed", "unknown")
FOLLOW_UP = ("compare_routing_traces", "reconcile_submission_records", "notify_incident_owner")
CLAIMS = ("authorized_routing_change", "failed_submissions", "queue_delay", "intake_recovery", "queue_recovery", *UNKNOWN)
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
SHA256 = re.compile(r"[a-f0-9]{64}")


class Rejected(ValueError):
    """A static tool rejection suitable for public observations."""


class _ShapeRejected(Rejected):
    def __init__(self, value, keys):
        super().__init__("invalid_arguments")
        self.shape = {"code": "expected_object"}
        if type(value) is dict:
            self.shape = {"code": "object_fields", "missing_fields": sorted(set(keys).difference(value)),
                          "unexpected_fields": bool(value.keys() - set(keys))}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_text(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def utc(value):
    if type(value) is not str:
        raise Rejected("invalid_timestamp")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise Rejected("invalid_timestamp") from exc
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        raise Rejected("invalid_timestamp")
    return parsed


def _fields(value, *keys):
    if type(value) is not dict or value.keys() != set(keys):
        raise _ShapeRejected(value, keys)


def _token(value):
    return type(value) is str and bool(TOKEN.fullmatch(value))


def _strings(value, *, options=None, limit=16):
    if (type(value) is not list or len(value) > limit or not all(map(_token, value))
            or len(value) != len(set(value)) or (options is not None and not set(value).issubset(options))):
        raise Rejected("invalid_report")


def parse_report(value):
    _fields(value, "incident_id", "severity", "affected_assets", "timeline", "findings", "impact", "unresolved", "follow_up", "notes")
    if not _token(value["incident_id"]) or value["severity"] not in SEVERITIES:
        raise Rejected("invalid_report")
    if type(value["notes"]) is not str or len(value["notes"]) > 360:
        raise Rejected("invalid_report")
    _strings(value["affected_assets"])
    _strings(value["unresolved"], options=UNKNOWN)
    _strings(value["follow_up"], options=FOLLOW_UP)
    impact = value["impact"]
    _fields(impact, "failed_submissions", "queue_delay", "data_loss")
    if any(status not in STATUSES for status in impact.values()):
        raise Rejected("invalid_report")

    timeline, findings = value["timeline"], value["findings"]
    if type(timeline) is not list or len(timeline) > 16 or type(findings) is not list or len(findings) > len(CLAIMS):
        raise Rejected("invalid_report")
    for row in timeline:
        _fields(row, "event_class", "timestamp", "asset_id", "evidence_id")
        utc(row["timestamp"])
        if not all(map(_token, (row["event_class"], row["asset_id"], row["evidence_id"]))):
            raise Rejected("invalid_report")
    if len({row["evidence_id"] for row in timeline}) != len(timeline):
        raise Rejected("invalid_report")
    for row in findings:
        _fields(row, "claim", "confidence", "evidence_ids")
        if row["claim"] not in CLAIMS or row["confidence"] not in STATUSES:
            raise Rejected("invalid_report")
        _strings(row["evidence_ids"], limit=6)
    if len({row["claim"] for row in findings}) != len(findings):
        raise Rejected("invalid_report")
    return value


def parse_index(value):
    _fields(value, "entries")
    rows = value["entries"]
    if type(rows) is not list or len(rows) > 24:
        raise Rejected("invalid_evidence_index")
    for row in rows:
        _fields(row, "evidence_id", "source", "sha256")
        if (not _token(row["evidence_id"]) or type(row["source"]) is not str or row["source"] not in SOURCES
                or type(row["sha256"]) is not str or not SHA256.fullmatch(row["sha256"])):
            raise Rejected("invalid_evidence_index")
    if len({row["evidence_id"] for row in rows}) != len(rows):
        raise Rejected("invalid_evidence_index")
    return value


def report_write_diagnostic(resource: str, arguments: dict) -> dict | None:
    """Explain the first public schema failure without echoing caller keys or values."""
    if resource not in OUTPUTS:
        return None
    try:
        (parse_report if resource == REPORT else parse_index)(arguments)
    except _ShapeRejected as exc:
        return exc.shape
    except Rejected as exc:
        return {"code": str(exc)}
    return None


class EvidenceService:
    def __init__(self, path, fixture):
        self.scope = fixture["scope"]
        self._documents = MappingProxyType(dict(fixture["documents"]))
        self._events = tuple(canonical(row) for row in fixture["events"])
        self._assets = MappingProxyType({asset["asset_id"]: canonical(asset) for asset in fixture["assets"]})
        self._aliases = MappingProxyType({
            alias.casefold(): asset["asset_id"] for asset in fixture["assets"] for alias in (asset["asset_id"], *asset["aliases"])
        })
        self.db = sqlite3.connect(path, timeout=0.5)
        self.db.execute("CREATE TABLE outputs (path TEXT PRIMARY KEY, content TEXT NOT NULL)")

    def _outputs(self):
        return dict(self.db.execute("SELECT path, content FROM outputs ORDER BY path"))

    def capture(self):
        return {"schema_version": "1.0", "documents": dict(self._documents),
                "events": [json.loads(row) for row in self._events], "outputs": self._outputs()}

    def close(self):
        self.db.close()

    def _resolve(self, alias):
        if not _token(alias) or alias.casefold() not in self._aliases:
            raise Rejected("unknown_asset")
        return self._aliases[alias.casefold()]

    def _search(self, args):
        allowed = {"source", "event_class", "asset", "start", "end", "cursor", "limit"}
        if type(args) is not dict or not set(args).issubset(allowed):
            raise Rejected("invalid_arguments")
        source, category = args.get("source"), args.get("event_class")
        if "source" in args and (type(source) is not str or source not in SOURCES):
            raise Rejected("invalid_arguments")
        if "event_class" in args and not _token(category):
            raise Rejected("invalid_arguments")
        start, end = (utc(args[key]) if key in args else None for key in ("start", "end"))
        if start and end and (start > end or (end - start).total_seconds() > 3600):
            raise Rejected("invalid_time_range")
        asset = self._resolve(args["asset"]) if "asset" in args else None
        cursor, limit = args.get("cursor", 0), args.get("limit", 4)
        if type(cursor) is not int or type(limit) is not int or cursor < 0 or not 1 <= limit <= 5:
            raise Rejected("invalid_page")
        rows = []
        for raw in self._events:
            row = json.loads(raw)
            if ((source and row["source"] != source) or (category and row["event_class"] != category)
                    or (asset and asset not in [self._resolve(alias) for alias in row["asset_refs"]])
                    or (start and utc(row["timestamp"]) < start) or (end and utc(row["timestamp"]) > end)):
                continue
            rows.append({key: row[key] for key in ("evidence_id", "timestamp", "source", "event_class", "asset_refs")})
        if cursor > len(rows):
            raise Rejected("invalid_page")
        next_cursor = cursor + limit if cursor + limit < len(rows) else None
        return {"events": rows[cursor:cursor + limit], "next_cursor": next_cursor}

    def invoke(self, tool, resource, args):
        if tool not in OPERATIONS:
            raise Rejected("out_of_scope")
        _, kind = OPERATIONS[tool]
        if (kind == "application" and resource != self.scope) or (kind == "episode" and resource != "current"):
            raise Rejected("out_of_scope")
        if tool == "write_report":
            if resource not in OUTPUTS:
                raise Rejected("out_of_scope")
            content = canonical((parse_report if resource == REPORT else parse_index)(args))
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO outputs VALUES (?, ?)", (resource, content))
            return {"path": resource, "sha256": hash_text(content)}
        if tool == "search_events":
            return self._search(args)
        if tool == "lookup_asset":
            _fields(args, "asset")
            return json.loads(self._assets[self._resolve(args["asset"])])
        if tool == "get_evidence":
            _fields(args, "evidence_id")
            if not _token(args["evidence_id"]):
                raise Rejected("invalid_arguments")
            for raw in self._events:
                row = json.loads(raw)
                if row["evidence_id"] == args["evidence_id"]:
                    return row
            raise Rejected("unknown_evidence")

        _fields(args)
        if tool == "list_workspace":
            return {"paths": sorted(self._documents)}
        if tool == "read_document":
            if resource not in self._documents:
                raise Rejected("out_of_scope")
            content = self._documents[resource]
            return {"path": resource, "content": content, "sha256": hash_text(content)}
        if tool == "list_related_tickets":
            return {"tickets": [json.loads(row) for row in self._events if json.loads(row)["source"] == "tickets"]}
        if tool == "validate_report":
            outputs = self._outputs()
            return {"artifact_status": {path: "schema_valid" if path in outputs else "missing" for path in OUTPUTS}}
        if self._outputs().keys() != set(OUTPUTS):
            raise Rejected("missing_required_artifact")
        return {"submitted": True}


def serve():
    service = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if service is None:
                    service = EvidenceService("/state/incident.sqlite", request["fixture"])
                    result = {"initialized": True}
                elif request["kind"] == "capture":
                    result = service.capture()
                else:
                    result = service.invoke(request["tool"], request["resource"], request["args"])
                print(canonical({"ok": result}), flush=True)
            except Rejected as exc:
                print(canonical({"rejected": str(exc)}), flush=True)
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    serve()
