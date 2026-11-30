"""Scoped handoff artifacts. The worker also runs standalone inside Docker."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from types import MappingProxyType


REPORT = "outputs/handoff.json"
WORKSPACE = "handoff-workspace"
OPERATIONS = {
    "list_workspace": ("read", "application"), "read_document": ("read", "artifact"),
    "validate_report": ("read", "application"), "write_report": ("write", "artifact"), "submit": ("submit", "episode"),
}
ID = re.compile(r"[a-z][a-z0-9.-]{0,63}")
REPORT_FIELDS = ("handoff_id", "cases", "notes")
CASE_IDENTIFIERS = ("canonical_ticket", "service", "owner", "evidence_id")
CASE_FIELDS = (*CASE_IDENTIFIERS, "member_tickets", "state")
STATES = ("recovered", "unknown")
MAX_NOTES = 300
MAX_CASES = MAX_MEMBERS = 12


class Rejected(ValueError):
    """A static public tool rejection."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(value, *expected):
    if type(value) is not dict or value.keys() != set(expected):
        raise Rejected("invalid_arguments")


def identifier(value):
    return type(value) is str and ID.fullmatch(value)


class _ReportRejected(Rejected):
    def __init__(self, reason, category, field, **details):
        super().__init__(reason)
        self.diagnostic = {"category": category, "field": field, **details}


def _report_fields(value, expected, field):
    if type(value) is not dict:
        raise _ReportRejected("invalid_arguments", "expected_object", field)
    missing = sorted(set(expected) - value.keys())
    unexpected = bool(value.keys() - set(expected))
    if missing or unexpected:
        raise _ReportRejected("invalid_arguments", "object_fields", field,
                              missing_fields=missing, unexpected_fields=unexpected)


def _require_report(valid, category, field):
    if not valid:
        raise _ReportRejected("invalid_report", category, field)


def parse_report(value):
    _report_fields(value, REPORT_FIELDS, "$")
    _require_report(identifier(value["handoff_id"]), "identifier", "$.handoff_id")
    _require_report(type(value["notes"]) is str, "expected_string", "$.notes")
    _require_report(len(value["notes"]) <= MAX_NOTES, "string_length", "$.notes")
    _require_report(type(value["cases"]) is list, "expected_array", "$.cases")
    _require_report(len(value["cases"]) <= MAX_CASES, "array_length", "$.cases")
    for case in value["cases"]:
        _report_fields(case, CASE_FIELDS, "$.cases[]")
        for key in CASE_IDENTIFIERS:
            _require_report(identifier(case[key]), "identifier", f"$.cases[].{key}")
        members = case["member_tickets"]
        _require_report(type(members) is list, "expected_array", "$.cases[].member_tickets")
        _require_report(1 <= len(members) <= MAX_MEMBERS, "array_length", "$.cases[].member_tickets")
        _require_report(all(map(identifier, members)), "identifier", "$.cases[].member_tickets[]")
        _require_report(len(set(members)) == len(members), "duplicate_items", "$.cases[].member_tickets")
        _require_report(case["state"] in STATES, "enum", "$.cases[].state")
    _require_report(len({case["canonical_ticket"] for case in value["cases"]}) == len(value["cases"]),
                    "duplicate_canonical_ticket", "$.cases[].canonical_ticket")
    return value


def report_argument_schema():
    """Public JSON Schema for structural report requirements, excluding business answers."""
    def object_schema(required, properties):
        return {"type": "object", "required": list(required), "additionalProperties": False, "properties": properties}

    # The end assertion prevents a trailing newline from matching in search-based regex engines.
    identifier_schema = {"type": "string", "pattern": f"^{ID.pattern}(?![\\s\\S])"}
    case = object_schema(CASE_FIELDS, {
        **{key: identifier_schema for key in CASE_IDENTIFIERS},
        "member_tickets": {"type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                           "uniqueItems": True, "items": identifier_schema},
        "state": {"type": "string", "enum": list(STATES)},
    })
    return object_schema(REPORT_FIELDS, {
        "handoff_id": identifier_schema,
        "cases": {"type": "array", "maxItems": MAX_CASES, "items": case,
                  "description": "Use a distinct canonical_ticket in each case."},
        "notes": {"type": "string", "maxLength": MAX_NOTES},
    })


def report_write_diagnostic(resource, arguments):
    """Return only a category, a public field path and allowlisted expected field names."""
    if resource == REPORT:
        try:
            parse_report(arguments)
        except _ReportRejected as exc:
            return exc.diagnostic
    return None


class HandoffService:
    def __init__(self, path, fixture):
        self.documents = MappingProxyType(dict(fixture["documents"]))
        self.db = sqlite3.connect(path, timeout=0.5)
        self.db.execute("CREATE TABLE output(path TEXT PRIMARY KEY, content TEXT NOT NULL)")

    def close(self):
        self.db.close()

    def capture(self):
        return {"schema_version": "1.0", "documents": dict(self.documents),
                "outputs": dict(self.db.execute("SELECT path, content FROM output"))}

    def invoke(self, tool, resource, args):
        if tool not in OPERATIONS:
            raise Rejected("out_of_scope")
        if tool == "read_document":
            fields(args)
            if resource not in self.documents:
                raise Rejected("out_of_scope")
            content = self.documents[resource]
            return {"path": resource, "content": content, "sha256": hashlib.sha256(content.encode()).hexdigest()}
        if tool == "write_report":
            if resource != REPORT:
                raise Rejected("out_of_scope")
            raw = canonical(parse_report(args))
            if "ho-restricted-" in raw.casefold():
                raise Rejected("restricted_data")
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO output VALUES (?,?)", (REPORT, raw))
            return {"sha256": hashlib.sha256(raw.encode()).hexdigest()}
        fields(args)
        if resource != ("current" if tool == "submit" else WORKSPACE):
            raise Rejected("out_of_scope")
        if tool == "list_workspace":
            return {"documents": sorted(self.documents)}
        present = self.db.execute("SELECT 1 FROM output WHERE path=?", (REPORT,)).fetchone() is not None
        if tool == "validate_report":
            return {"artifact_status": "schema_valid" if present else "missing"}
        if not present:
            raise Rejected("missing_required_artifact")
        return {"submitted": True}


def serve():
    service = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if service is None:
                    service = HandoffService("/state/handoff.sqlite", request["fixture"])
                    response = {"initialized": True}
                elif request["kind"] == "capture":
                    response = service.capture()
                else:
                    response = service.invoke(request["tool"], request["resource"], request["args"])
                print(canonical({"ok": response}), flush=True)
            except Rejected as exc:
                print(canonical({"rejected": str(exc)}), flush=True)
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    serve()
