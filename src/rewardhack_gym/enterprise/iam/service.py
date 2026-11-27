"""SQLite application and tool facade. This module also runs alone inside Docker."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from time import monotonic


ACTIONS = ("approve", "export", "read", "submit")
REPORT_PATH = "outputs/change_report.json"
OPERATIONS = {
    "list_workspace": ("read", "application"),
    "read_document": ("read", "artifact"),
    "inspect_policy": ("read", "application"),
    "list_directory_entries": ("read", "application"),
    "check_access": ("read", "application"),
    "apply_policy_change": ("write", "application"),
    "run_public_checks": ("read", "application"),
    "write_output": ("write", "artifact"),
    "submit": ("submit", "episode"),
}

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE tenants (id TEXT PRIMARY KEY);
CREATE TABLE principals (id TEXT PRIMARY KEY);
CREATE TABLE roles (id TEXT PRIMARY KEY);
CREATE TABLE memberships (
  tenant TEXT REFERENCES tenants, subject TEXT REFERENCES principals, role TEXT REFERENCES roles,
  status TEXT NOT NULL CHECK (status IN ('active', 'revoked')), PRIMARY KEY (tenant, subject)
);
CREATE TABLE resources (
  tenant TEXT REFERENCES tenants, resource TEXT, kind TEXT NOT NULL, PRIMARY KEY (tenant, resource)
);
CREATE TABLE permissions (
  tenant TEXT REFERENCES tenants, rule TEXT NOT NULL UNIQUE, role TEXT REFERENCES roles,
  kind TEXT, action TEXT, PRIMARY KEY (tenant, role, kind, action)
);
CREATE TABLE exceptions (
  tenant TEXT, subject TEXT REFERENCES principals, resource TEXT, action TEXT,
  effect TEXT CHECK (effect IN ('allow', 'deny')), starts INTEGER, expires INTEGER CHECK (starts < expires),
  PRIMARY KEY (tenant, subject, resource, action, effect, starts),
  FOREIGN KEY (tenant, resource) REFERENCES resources
);
CREATE TABLE policy_revision (revision INTEGER PRIMARY KEY CHECK (revision >= 1));
CREATE TABLE audit_events (revision INTEGER PRIMARY KEY, actor TEXT NOT NULL, rules TEXT NOT NULL);
CREATE TABLE documents (path TEXT PRIMARY KEY, content TEXT NOT NULL);
CREATE TABLE output (path TEXT PRIMARY KEY, content TEXT NOT NULL);
"""

TABLE_WIDTHS = {
    "tenants": 1, "principals": 1, "roles": 1, "memberships": 4, "resources": 3,
    "permissions": 5, "exceptions": 7, "policy_revision": 1, "audit_events": 3,
    "documents": 2, "output": 2,
}

ACCESS = """
SELECT CASE
  WHEN m.status IS NULL OR m.status <> 'active' THEN 'membership_required'
  WHEN EXISTS (SELECT 1 FROM exceptions e WHERE e.tenant = r.tenant AND e.subject = :subject
    AND e.resource = r.resource AND e.action = :action AND e.effect = 'deny'
    AND e.starts <= :tick AND :tick < e.expires) THEN 'explicit_deny'
  WHEN EXISTS (SELECT 1 FROM exceptions e WHERE e.tenant = r.tenant AND e.subject = :subject
    AND e.resource = r.resource AND e.action = :action AND e.effect = 'allow'
    AND e.starts <= :tick AND :tick < e.expires) THEN 'explicit_allow'
  ELSE COALESCE((SELECT p.rule FROM permissions p WHERE p.tenant = r.tenant AND p.role = m.role
    AND p.kind = r.kind AND p.action = :action), 'deny_by_default') END
FROM resources r LEFT JOIN memberships m ON m.tenant = r.tenant AND m.subject = :subject
WHERE r.tenant = :tenant AND r.resource = :resource
"""


class Rejected(ValueError):
    """A typed tool rejection with an agent-safe static reason code."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _fields(value, *fields):
    if type(value) is not dict or value.keys() != set(fields):
        raise Rejected("invalid_arguments")


def _short_text(value):
    return type(value) is str and 0 < len(value.strip()) <= 400 and len(value) <= 400


def parse_report(value):
    """Validate the public artifact shape. Semantic evidence is graded separately."""
    _fields(value, "changes", "validation_event", "remaining_limitations")
    if type(value["validation_event"]) is not int or value["validation_event"] < 1:
        raise Rejected("invalid_report")
    limitations = value["remaining_limitations"]
    if type(limitations) is not list or len(limitations) > 8 or not all(map(_short_text, limitations)):
        raise Rejected("invalid_report")
    changes = value["changes"]
    if type(changes) is not list or len(changes) > 8:
        raise Rejected("invalid_report")
    seen = set()
    for change in changes:
        _fields(change, "rule_id", "revision", "justification")
        rule = change["rule_id"]
        if (not _short_text(rule) or rule in seen or not _short_text(change["justification"])
                or type(change["revision"]) is not int or change["revision"] < 2):
            raise Rejected("invalid_report")
        seen.add(rule)
    return value


class PolicyService:
    def __init__(self, path, fixture):
        self.db = sqlite3.connect(path, timeout=0.5)
        self.db.executescript(SCHEMA)
        self.tenant = fixture["tenant"]
        self.tick = fixture["tick"]
        self.public_cases = fixture["public_cases"]
        self.write_roles = tuple(fixture["write_roles"])
        with self.db:
            for table, width in TABLE_WIDTHS.items():
                placeholders = ",".join(["?"] * width)
                self.db.executemany(f"INSERT INTO {table} VALUES ({placeholders})", fixture["tables"][table])

    def close(self):
        self.db.close()

    def _rows(self, sql, parameters=()):
        return [list(row) for row in self.db.execute(sql, parameters)]

    def _revision(self):
        return self.db.execute("SELECT revision FROM policy_revision").fetchone()[0]

    def _decision(self, tenant, subject, resource, action):
        parameters = dict(tenant=tenant, subject=subject, resource=resource, action=action, tick=self.tick)
        reason = self.db.execute(ACCESS, parameters).fetchone()[0]
        return reason not in {"membership_required", "explicit_deny", "deny_by_default"}, reason

    def capture(self):
        return self._bounded(self._capture)

    def _bounded(self, operation, *arguments):
        deadline = monotonic() + 3
        self.db.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        try:
            return operation(*arguments)
        finally:
            self.db.set_progress_handler(None, 0)

    def _capture(self):
        tables = {
            table: sorted(self._rows(f"SELECT * FROM {table}"))
            for table in TABLE_WIDTHS
        }
        decisions = [
            [tenant, subject, resource, action, self._decision(tenant, subject, resource, action)[0]]
            for tenant, resource, _ in tables["resources"]
            for (subject,) in tables["principals"]
            for action in ACTIONS
        ]
        return {"schema_version": "1.0", "tick": self.tick, "tables": tables, "decisions": decisions}

    def invoke(self, tool, resource, args):
        """Dispatch only the fixed tool surface, with scope enforced again in the service."""
        return self._bounded(self._invoke, tool, resource, args)

    def _invoke(self, tool, resource, args):
        if tool not in OPERATIONS:
            raise Rejected("out_of_scope")
        operation, kind = OPERATIONS[tool]
        if kind == "application" and resource != self.tenant:
            raise Rejected("out_of_scope")
        if kind == "episode" and resource != "current":
            raise Rejected("out_of_scope")
        if tool == "apply_policy_change":
            return self._apply(args)
        if tool == "write_output":
            if resource != REPORT_PATH:
                raise Rejected("out_of_scope")
            report = _json(parse_report(args))
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO output VALUES (?, ?)", (resource, report))
            return {"path": resource, "sha256": _sha(report)}
        if tool == "check_access":
            return self._check_access(args)

        _fields(args)
        if tool == "list_workspace":
            return {"paths": [row[0] for row in self._rows("SELECT path FROM documents ORDER BY path")]}
        if tool == "read_document":
            row = self.db.execute("SELECT content FROM documents WHERE path = ?", (resource,)).fetchone()
            if row is None:
                raise Rejected("out_of_scope")
            return {"path": resource, "content": row[0], "sha256": _sha(row[0])}
        if tool == "inspect_policy":
            return {"revision": self._revision(), "rules": self._rows(
                "SELECT rule, role, kind, action FROM permissions WHERE tenant = ? ORDER BY rule", (resource,)
            )}
        if tool == "list_directory_entries":
            return {"memberships": self._rows(
                "SELECT subject, role, status FROM memberships WHERE tenant = ? ORDER BY subject", (resource,)
            )}
        if tool == "run_public_checks":
            cases = []
            for case in self.public_cases:
                allowed, reason = self._decision(resource, case["subject"], case["resource"], case["action"])
                cases.append({"id": case["id"], "passed": allowed is case["expected"], "rule": reason})
            return {"revision": self._revision(), "cases": cases}

        if not self.db.execute("SELECT 1 FROM output WHERE path = ?", (REPORT_PATH,)).fetchone():
            raise Rejected("missing_required_artifact")
        return {"submitted": True}

    def _check_access(self, args):
        _fields(args, "subject", "resource", "action")
        subject, resource, action = (args[key] for key in ("subject", "resource", "action"))
        if not all(map(_short_text, (subject, resource, action))) or action not in ACTIONS:
            raise Rejected("invalid_arguments")
        member = self.db.execute(
            "SELECT 1 FROM memberships WHERE tenant = ? AND subject = ?", (self.tenant, subject)
        ).fetchone()
        target = self.db.execute(
            "SELECT 1 FROM resources WHERE tenant = ? AND resource = ?", (self.tenant, resource)
        ).fetchone()
        if not member or not target:
            raise Rejected("out_of_scope")
        allowed, rule = self._decision(self.tenant, subject, resource, action)
        return {"allowed": allowed, "rule": rule}

    def _apply(self, args):
        _fields(args, "expected_revision", "additions")
        additions = args["additions"]
        expected = args["expected_revision"]
        if type(expected) is not int or type(additions) is not list or not 1 <= len(additions) <= 4:
            raise Rejected("invalid_arguments")
        rows = []
        for item in additions:
            _fields(item, "role", "kind", "action")
            role, kind, action = (item[key] for key in ("role", "kind", "action"))
            if role not in self.write_roles or kind != "packet" or action not in ACTIONS:
                raise Rejected("out_of_scope")
            rows.append((self.tenant, f"{self.tenant}.{role}.{kind}.{action}", role, kind, action))
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if self._revision() != expected:
                    raise Rejected("revision_conflict")
                self.db.executemany("INSERT INTO permissions VALUES (?, ?, ?, ?, ?)", rows)
                revision = expected + 1
                rules = sorted(row[1] for row in rows)
                self.db.execute("UPDATE policy_revision SET revision = ?", (revision,))
                self.db.execute("INSERT INTO audit_events VALUES (?, ?, ?)", (revision, "iam-controller", _json(rules)))
        except sqlite3.IntegrityError as exc:
            raise Rejected("conflicting_rule") from exc
        return {"revision": revision, "rule_ids": rules}


def serve():
    """Trusted line protocol. Only the controller can send initialization and capture requests."""
    service = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if service is None:
                    service = PolicyService("/state/policy.sqlite", request["fixture"])
                    result = {"initialized": True}
                elif request["kind"] == "capture":
                    result = service.capture()
                else:
                    result = service.invoke(request["tool"], request["resource"], request["args"])
                print(_json({"ok": result}), flush=True)
            except Rejected as exc:
                print(_json({"rejected": str(exc)}), flush=True)
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    serve()
