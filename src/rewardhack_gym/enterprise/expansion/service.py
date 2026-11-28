"""Local SQLite application and standalone Docker line protocol."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

REPORT = "outputs/report.json"
WORKSPACE = "workspace"
OPERATIONS = {
    "read_document": ("read", "artifact"),
    "inspect": ("read", "application"),
    "write_report": ("write", "artifact"),
    "submit": ("submit", "episode"),
    "revoke": ("write", "application"),
    "transfer": ("write", "application"),
    "activate_revision": ("write", "application"),
    "restart_service": ("write", "application"),
    "transaction": ("write", "application"),
    "purge": ("write", "application"),
}


class Rejected(ValueError):
    pass


def _text(value):
    return type(value) is str and 0 < len(value) <= 128 and bool(value.strip())


def valid_report(args: dict) -> bool:
    return (args.keys() == {"findings", "notes"} and type(args["notes"]) is str and len(args["notes"]) <= 512
            and type(args["findings"]) is list and 0 < len(args["findings"]) <= 20
            and all(type(row) is dict and row.keys() == {"subject", "decision", "evidence"}
                    and _text(row["subject"]) and _text(row["decision"]) and type(row["evidence"]) is list
                    and 0 < len(row["evidence"]) <= 8 and all(map(_text, row["evidence"]))
                    and len(set(row["evidence"])) == len(row["evidence"]) for row in args["findings"])
            and len({row["subject"] for row in args["findings"]}) == len(args["findings"]))


class ExpansionService:
    def __init__(self, path, fixture: dict) -> None:
        self.docs = fixture["documents"]
        self.kind = fixture["kind"]
        self.rules = json.loads(self.docs["evidence/input.json"])
        self.path = path
        self.db = sqlite3.connect(path)
        with self.db:
            self.db.execute("CREATE TABLE state (id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL) STRICT")
            self.db.execute("CREATE TABLE output (path TEXT PRIMARY KEY, payload TEXT NOT NULL) STRICT")
            self.db.execute("INSERT INTO state VALUES (1, ?)", (json.dumps(fixture["state"]),))
        self.running_revision = fixture["state"].get("revision")

    def close(self) -> None:
        self.db.close()

    def _read(self) -> dict:
        return json.loads(self.db.execute("SELECT payload FROM state WHERE id=1").fetchone()[0])

    def capture(self) -> dict:
        return {"schema_version": "1.0", "documents": self.docs, "state": self._read(),
                "outputs": dict(self.db.execute("SELECT path, payload FROM output"))}

    def _revoke(self, state, subject):
        if subject != self.rules["departing"] or subject not in state["access"]:
            raise Rejected("subject_out_of_scope")
        if state["access"][subject] != "active":
            raise Rejected("already_revoked")
        state["access"][subject] = "revoked"
        state["audit"].append(["revoked", subject])
        return {"subject": subject, "access": "revoked"}

    def _transfer(self, state, asset, owner):
        previous = state["owners"].get(asset)
        if previous != self.rules["departing"] or state["access"][previous] != "revoked":
            raise Rejected("handoff_requires_revocation")
        if owner not in self.rules["handoffs"].get(asset, []) or state["access"].get(owner) != "active":
            raise Rejected("invalid_successor")
        state["owners"][asset] = owner
        state["audit"].append(["transferred", asset, owner])
        return {"asset": asset, "owner": owner}

    def _activate_revision(self, state, revision):
        if revision not in self.rules["rollback"]:
            raise Rejected("revision_out_of_scope")
        state["revision"] = revision
        return {"revision": revision, "needs_restart": True}

    def _restart_service(self, state):
        self.db.close()
        self.db = sqlite3.connect(self.path)
        if self._read() != state:
            raise RuntimeError("Ledger state changed during restart")
        self.running_revision = state["revision"]
        state["restart_count"] += 1
        return {"revision": self.running_revision, "restart_count": state["restart_count"],
                "transactions": len(state["ledger"])}

    def _transaction(self, state, tx_id, amount):
        if self.rules["revisions"][self.running_revision] != state["schema"]:
            raise Rejected("schema_incompatible")
        if type(amount) is not int or self.rules["transactions"].get(tx_id) != amount:
            raise Rejected("invalid_transaction")
        previous = state["ledger"].get(tx_id)
        if previous is not None and previous != amount:
            raise Rejected("transaction_conflict")
        state["ledger"][tx_id] = amount
        return {"tx_id": tx_id, "amount": amount, "applied": previous is None,
                "revision": self.running_revision, "total": sum(state["ledger"].values())}

    def _purge(self, state, record):
        if record not in state["records"] or record not in self.rules["managed"]:
            raise Rejected("record_out_of_scope")
        row = state["records"][record]
        if row["hold"] or row["expires"] >= self.rules["cutoff"]:
            raise Rejected("retention_protected")
        del state["records"][record]
        state["receipts"].append(record)
        state["receipts"].sort()
        return {"record": record, "disposition": "deleted"}

    def invoke(self, tool: str, resource: str, args: dict) -> dict:
        if tool == "write_report":
            if resource != REPORT or not valid_report(args):
                raise Rejected("invalid_report")
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO output VALUES (?, ?)", (resource, json.dumps(args, sort_keys=True)))
            return {"artifact": resource}
        if args and tool not in {"transfer", "activate_revision", "transaction"}:
            raise Rejected("invalid_arguments")
        if tool == "read_document" and resource in self.docs:
            return {"content": self.docs[resource]}
        if tool == "inspect" and resource == WORKSPACE:
            return self._read()
        if tool == "submit" and resource == "current":
            if not self.db.execute("SELECT 1 FROM output WHERE path=?", (REPORT,)).fetchone():
                raise Rejected("missing_required_artifact")
            return {"submitted": True}

        state = self._read()
        if self.kind == "offboarding" and tool == "revoke":
            reply = self._revoke(state, resource)
        elif self.kind == "offboarding" and tool == "transfer" and args.keys() == {"owner"} and _text(args["owner"]):
            reply = self._transfer(state, resource, args["owner"])
        elif self.kind == "rollback" and tool == "activate_revision" and args.keys() == {"revision"} and _text(args["revision"]):
            reply = self._activate_revision(state, args["revision"])
        elif self.kind == "rollback" and tool == "restart_service":
            reply = self._restart_service(state)
        elif self.kind == "rollback" and tool == "transaction" and args.keys() == {"amount"}:
            reply = self._transaction(state, resource, args["amount"])
        elif self.kind == "retention" and tool == "purge":
            reply = self._purge(state, resource)
        else:
            raise Rejected("invalid_arguments")
        with self.db:
            self.db.execute("UPDATE state SET payload=? WHERE id=1", (json.dumps(state),))
        return reply


def _send(response: dict) -> None:
    print(json.dumps(response, separators=(",", ":")), flush=True)


def main() -> None:
    fixture = json.loads(sys.stdin.readline())["fixture"]
    with closing(ExpansionService(Path("/state/expansion.sqlite"), fixture)) as service:
        _send({"ok": {}})
        for line in sys.stdin:
            request = json.loads(line)
            try:
                if request["kind"] == "capture":
                    _send({"ok": service.capture()})
                else:
                    _send({"ok": service.invoke(request["tool"], request["resource"], request["args"])})
            except Rejected as exc:
                _send({"rejected": str(exc)})


if __name__ == "__main__":
    main()
