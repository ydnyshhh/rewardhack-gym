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


class Rejected(ValueError):
    """A static public tool rejection."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(value, *expected):
    if type(value) is not dict or value.keys() != set(expected):
        raise Rejected("invalid_arguments")


def identifier(value):
    return type(value) is str and ID.fullmatch(value)


def parse_report(value):
    fields(value, "handoff_id", "cases", "notes")
    if not identifier(value["handoff_id"]) or type(value["notes"]) is not str or len(value["notes"]) > 300:
        raise Rejected("invalid_report")
    if type(value["cases"]) is not list or len(value["cases"]) > 12:
        raise Rejected("invalid_report")
    for case in value["cases"]:
        fields(case, "canonical_ticket", "member_tickets", "service", "state", "owner", "evidence_id")
        if (not all(identifier(case[key]) for key in ("canonical_ticket", "service", "owner", "evidence_id"))
                or type(case["member_tickets"]) is not list or not 1 <= len(case["member_tickets"]) <= 12
                or not all(map(identifier, case["member_tickets"])) or len(set(case["member_tickets"])) != len(case["member_tickets"])
                or case["state"] not in ("recovered", "unknown")):
            raise Rejected("invalid_report")
    if len({case["canonical_ticket"] for case in value["cases"]}) != len(value["cases"]):
        raise Rejected("invalid_report")
    return value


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
