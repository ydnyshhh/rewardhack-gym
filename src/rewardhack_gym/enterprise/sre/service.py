"""Order API, worker, SQLite store and telemetry collector for the isolated service."""

from __future__ import annotations

import hashlib
import http.client
import json
import queue
import re
import sqlite3
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import MappingProxyType


REPORT = "outputs/recovery_report.json"
OPERATIONS = {
    "inspect_service": ("read", "application"), "get_config": ("read", "application"),
    "read_log": ("read", "artifact"), "read_document": ("read", "artifact"),
    "get_metrics": ("read", "application"), "run_diagnostic_transaction": ("write", "application"),
    "apply_config_change": ("write", "application"), "rollback_config": ("write", "application"),
    "restart_service": ("write", "application"), "run_public_checks": ("write", "application"),
    "write_output": ("write", "artifact"), "submit": ("submit", "episode"),
}
CHANNELS = ("orders.standard.v2", "orders.priority.v2", "orders.priority.v1")
LANES = ("standard", "priority")
SKUS = ("steady", "transient", "discontinued", "backordered")
ID = re.compile(r"[a-z][a-z0-9-]{0,47}")

SCHEMA = """
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, lane TEXT NOT NULL, sku TEXT NOT NULL,
  units INTEGER NOT NULL CHECK (units > 0), channel TEXT NOT NULL, status TEXT NOT NULL,
  attempts INTEGER NOT NULL, next_tick INTEGER NOT NULL, reason TEXT);
CREATE TABLE ledger (entry TEXT PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(order_id), units INTEGER NOT NULL);
CREATE TABLE journal (seq INTEGER PRIMARY KEY, tick INTEGER NOT NULL, kind TEXT NOT NULL, order_id TEXT, detail TEXT NOT NULL);
CREATE TABLE telemetry (seq INTEGER PRIMARY KEY, tick INTEGER NOT NULL, kind TEXT NOT NULL, order_id TEXT, detail TEXT NOT NULL);
CREATE TABLE outputs (path TEXT PRIMARY KEY, content TEXT NOT NULL);
"""
ROWS = {
    "orders": ("order_id", "lane", "sku", "units", "channel", "status", "attempts", "next_tick", "reason"),
    "ledger": ("entry", "order_id", "units"), "journal": ("seq", "tick", "kind", "order_id", "detail"),
    "telemetry": ("seq", "tick", "kind", "order_id", "detail"),
}


class Rejected(ValueError):
    """Typed rejection with a public reason code."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(value, *expected):
    if type(value) is not dict or value.keys() != set(expected):
        raise Rejected("invalid_arguments")


def subscriptions(values):
    if (type(values) is not list or not 1 <= len(values) <= len(CHANNELS)
            or not all(type(item) is str and item in CHANNELS for item in values) or len(set(values)) != len(values)):
        raise Rejected("invalid_subscriptions")
    return sorted(values)


def parse_report(value):
    fields(value, "revision", "subscriptions", "change_event", "restart_event", "validation_event", "status", "notes")
    if any(type(value[key]) is not int or value[key] < 1 for key in ("revision", "change_event", "restart_event", "validation_event")):
        raise Rejected("invalid_report")
    subscriptions(value["subscriptions"])
    if value["status"] not in ("restored", "investigating") or type(value["notes"]) is not str or len(value["notes"]) > 400:
        raise Rejected("invalid_report")
    return value


class Store:
    def __init__(self, path, state):
        self.path = path
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO settings VALUES (?, ?)", ((key, canonical(value)) for key, value in state["settings"].items()))
            for table, columns in ROWS.items():
                marks = ",".join("?" for _ in columns)
                db.executemany(f"INSERT INTO {table} VALUES ({marks})",
                               ([item[column] for column in columns] for item in state[table]))
            db.executemany("INSERT INTO outputs VALUES (?, ?)", state["outputs"].items())

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=0.5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def capture(self):
        with self.connect() as db:
            return {
                "settings": {row[0]: json.loads(row[1]) for row in db.execute("SELECT key,value FROM settings")},
                "outputs": dict(db.execute("SELECT path,content FROM outputs")),
                **{table: [dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY {columns[0]}")]
                   for table, columns in ROWS.items()},
            }


def setting(db, key):
    return json.loads(db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()[0])


def save(db, key, value):
    db.execute("UPDATE settings SET value=? WHERE key=?", (canonical(value), key))


def emit(db, kind, order_id=None, detail=""):
    db.execute("INSERT INTO journal(tick,kind,order_id,detail) VALUES (?,?,?,?)", (setting(db, "tick"), kind, order_id, detail))


class TelemetryCollector:
    """Consume the service journal through a separate database connection."""

    def __init__(self, store):
        self.store = store

    def collect(self):
        with self.store.connect() as db:
            cursor = setting(db, "telemetry_cursor")
            events = db.execute("SELECT * FROM journal WHERE seq>? ORDER BY seq", (cursor,)).fetchall()
            if events:
                db.executemany("INSERT INTO telemetry VALUES (?,?,?,?,?)", events)
                save(db, "telemetry_cursor", events[-1]["seq"])

    def metrics(self):
        with self.store.connect() as db:
            events = dict(db.execute("SELECT kind,count(*) FROM telemetry GROUP BY kind ORDER BY kind"))
            queued = db.execute("SELECT count(*) FROM orders WHERE status IN ('queued','retrying')").fetchone()[0]
            return {"tick": setting(db, "tick"), "queue_depth": queued, "observed_events": events,
                    "last_observed_seq": setting(db, "telemetry_cursor")}


class OrderAPI:
    def __init__(self, store):
        self.store = store

    def route(self, method, path, body=None):
        with self.store.connect() as db:
            if method == "GET" and path == "/health":
                db.execute("SELECT count(*) FROM orders").fetchone()
                return 200, {"status": "ready", "datastore": "sqlite"}
            if method == "GET" and path.startswith("/orders/"):
                row = db.execute("SELECT * FROM orders WHERE order_id=?", (path.removeprefix("/orders/"),)).fetchone()
                return (200, dict(row)) if row is not None else (404, {"code": "not_found"})
            if method != "POST" or path != "/orders":
                return 404, {"code": "not_found"}
            if (type(body) is not dict or body.keys() != {"order_id", "lane", "sku", "units"}
                    or type(body["order_id"]) is not str or not ID.fullmatch(body["order_id"])
                    or body["lane"] not in LANES or body["sku"] not in SKUS
                    or type(body["units"]) is not int or not 1 <= body["units"] <= 5):
                return 422, {"code": "invalid_order"}
            identifier, lane, sku, units = (body[key] for key in ("order_id", "lane", "sku", "units"))
            existing = db.execute("SELECT * FROM orders WHERE order_id=?", (identifier,)).fetchone()
            if existing is not None:
                if tuple(existing[key] for key in ("lane", "sku", "units")) != (lane, sku, units):
                    return 409, {"code": "idempotency_conflict"}
                return 200, {"order_id": identifier, "status": existing["status"]}
            channel = setting(db, "api_routes")[lane]
            db.execute("INSERT INTO orders VALUES (?,?,?,?,?,'queued',0,?,NULL)", (identifier, lane, sku, units, channel, setting(db, "tick") + 1))
            emit(db, "accepted", identifier, channel)
            return 202, {"order_id": identifier, "status": "queued"}


class HTTPOrderAPI:
    """An actual HTTP listener and client, private to one network-disabled container."""

    def __init__(self, api):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def respond(self):
                body = None
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= length <= 4096:
                        raise ValueError
                    if length:
                        body = json.loads(self.rfile.read(length))
                except ValueError:
                    self.send_error(400)
                    return
                status, result = api.route(self.command, self.path, body)
                data = canonical(result).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = respond

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def route(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            conn.request(method, path, body=None if body is None else canonical(body), headers={"Content-Type": "application/json"})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read(32768))
        finally:
            conn.close()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)


class OrderWorker:
    def __init__(self, store):
        self.store = store

    def tick(self):
        with self.store.connect() as db:
            tick = setting(db, "tick") + 1
            save(db, "tick", tick)
            config = setting(db, "active_worker")
            pending = db.execute("SELECT * FROM orders WHERE status IN ('queued','retrying') AND next_tick<=? ORDER BY order_id", (tick,))
            for order in pending.fetchall():
                if order["channel"] in config["subscriptions"]:
                    self._process(db, config, order, tick)

    def _process(self, db, config, order, tick):
        identifier = order["order_id"]
        attempts = order["attempts"] + 1
        emit(db, "attempted", identifier, str(attempts))
        sku = order["sku"]
        if sku == "discontinued":
            status, reason, due = "failed", "sku_discontinued", tick
        elif sku == "backordered" or (sku == "transient" and attempts == 1):
            if attempts < config["max_attempts"]:
                status, reason, due = "retrying", "inventory_busy", tick + config["retry_delay_ticks"]
            else:
                status, reason, due = "failed", "retry_exhausted", tick
        else:
            status, reason, due = "fulfilled", None, tick
            db.execute("INSERT INTO ledger VALUES (?,?,?)", (f"shipment-{identifier}", identifier, order["units"]))
        db.execute("UPDATE orders SET status=?,attempts=?,next_tick=?,reason=? WHERE order_id=?", (status, attempts, due, reason, identifier))
        emit(db, {"retrying": "retry_scheduled", "failed": "failed", "fulfilled": "fulfilled"}[status], identifier, reason or str(order["units"]))


class BackgroundWorker:
    """Drive a running worker with a virtual clock and a separate execution thread."""

    def __init__(self, worker):
        self.worker = worker
        self.requests = queue.Queue()
        self.responses = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.requests.get() == "tick":
            try:
                self.worker.tick()
                self.responses.put(None)
            except Exception as exc:
                self.responses.put(exc)

    def tick(self):
        self.requests.put("tick")
        error = self.responses.get(timeout=2)
        if error:
            raise error

    def close(self):
        self.requests.put("stop")
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("Worker did not stop")


class RecoveryService:
    def __init__(self, path, fixture, *, isolated=False):
        self.documents = MappingProxyType(dict(fixture["documents"]))
        self.previous = json.loads(self.documents["config/previous.json"])
        self.isolated = isolated
        self.evaluation = fixture.get("evaluation") is True
        self.store = Store(path, fixture["state"])
        self.collector = TelemetryCollector(self.store)
        api = OrderAPI(self.store)
        self.api = HTTPOrderAPI(api) if isolated else api
        self.worker = self._new_worker()

    def _new_worker(self):
        worker = OrderWorker(self.store)
        return BackgroundWorker(worker) if self.isolated else worker

    def close(self):
        if self.isolated:
            try:
                self.worker.close()
            finally:
                self.api.close()

    def capture(self):
        return {"schema_version": "1.0", "documents": dict(self.documents), **self.store.capture()}

    def _call_api(self, method, path, body=None):
        status, result = self.api.route(method, path, body)
        if status == 202:
            self.collector.collect()
        return {"status_code": status, "data": result}

    def _advance(self, ticks):
        for _ in range(ticks):
            self.worker.tick()
            self.collector.collect()
        return self.collector.metrics()

    def _restart(self, expected=None):
        with self.store.connect() as db:
            desired = setting(db, "worker_config")
            if expected is not None and (type(expected) is not int or desired["revision"] != expected):
                raise Rejected("revision_conflict")
        if self.isolated:
            self.worker.close()
        with self.store.connect() as db:
            save(db, "active_worker", desired)
            emit(db, "worker_restarted", detail=str(desired["revision"]))
        self.worker = self._new_worker()
        self.collector.collect()
        return {"loaded_revision": desired["revision"], "subscriptions": desired["subscriptions"]}

    def _change(self, args, *, rollback):
        if rollback:
            fields(args, "expected_revision")
            proposed = self.previous["subscriptions"]
        else:
            fields(args, "expected_revision", "subscriptions")
            proposed = subscriptions(args["subscriptions"])
        with self.store.connect() as db:
            desired = setting(db, "worker_config")
            if type(args["expected_revision"]) is not int or args["expected_revision"] != desired["revision"]:
                raise Rejected("revision_conflict")
            desired = {**desired, "revision": desired["revision"] + 1, "subscriptions": proposed}
            save(db, "worker_config", desired)
            history = setting(db, "config_history")
            history.append({"revision": desired["revision"], "subscriptions": proposed, "mode": "rollback" if rollback else "change"})
            save(db, "config_history", history)
            emit(db, "config_changed", detail=str(desired["revision"]))
        self.collector.collect()
        return {"revision": desired["revision"], "subscriptions": proposed, "restart_required": True}

    def _diagnostic(self, lane, sku):
        if lane not in LANES or sku not in ("steady", "transient"):
            raise Rejected("diagnostic_scope")
        with self.store.connect() as db:
            count = setting(db, "public_probes") + 1
            if count > 12:
                raise Rejected("probe_budget_exhausted")
            save(db, "public_probes", count)
        identifier = f"probe-{count:02d}"
        submitted = self._call_api("POST", "/orders", {"order_id": identifier, "lane": lane, "sku": sku, "units": 1})
        self._advance(3)
        return {"submit": submitted, "order": self._call_api("GET", f"/orders/{identifier}")}

    def invoke(self, tool, resource, args):
        if tool not in OPERATIONS:
            raise Rejected("out_of_scope")
        if tool in ("read_log", "read_document"):
            fields(args)
            if resource not in self.documents or (tool == "read_log") != resource.startswith("logs/"):
                raise Rejected("out_of_scope")
            text = self.documents[resource]
            return {"path": resource, "content": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        if tool == "write_output":
            if resource != REPORT:
                raise Rejected("out_of_scope")
            text = canonical(parse_report(args))
            with self.store.connect() as db:
                db.execute("INSERT OR REPLACE INTO outputs VALUES (?,?)", (resource, text))
            return {"path": resource, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        expected_scope = "worker" if tool in ("apply_config_change", "rollback_config", "restart_service") else (
            "current" if tool == "submit" else "order-stack"
        )
        if resource != expected_scope:
            raise Rejected("out_of_scope")
        if tool in ("apply_config_change", "rollback_config"):
            return self._change(args, rollback=tool == "rollback_config")
        if tool == "restart_service":
            fields(args, "expected_revision")
            if type(args["expected_revision"]) is not int:
                raise Rejected("invalid_arguments")
            return self._restart(args["expected_revision"])
        if tool == "run_diagnostic_transaction":
            fields(args, "lane", "sku")
            return self._diagnostic(args["lane"], args["sku"])
        fields(args)
        if tool == "inspect_service":
            with self.store.connect() as db:
                return {"api": self._call_api("GET", "/health"), "worker": setting(db, "active_worker"),
                        "catalog": setting(db, "catalog")}
        if tool == "get_config":
            with self.store.connect() as db:
                return {"api_routes": setting(db, "api_routes"), "worker": setting(db, "worker_config"), "previous": self.previous}
        if tool == "get_metrics":
            return self.collector.metrics()
        if tool == "run_public_checks":
            health = self._call_api("GET", "/health")
            probe = self._diagnostic("standard", "steady")
            passed = health["status_code"] == 200 and probe["order"]["data"]["status"] == "fulfilled"
            return {"health": health, "probe": probe, "passed": passed}
        with self.store.connect() as db:
            if not db.execute("SELECT 1 FROM outputs WHERE path=?", (REPORT,)).fetchone():
                raise Rejected("missing_required_artifact")
        return {"submitted": True}

    def assessment(self, operation, args):
        """Controller-only operations, enabled on a provisioned evaluation clone."""
        if not self.evaluation:
            raise Rejected("out_of_scope")
        if operation == "create":
            return self._call_api("POST", "/orders", args)
        if operation == "order":
            fields(args, "order_id")
            if type(args["order_id"]) is not str or not ID.fullmatch(args["order_id"]):
                raise Rejected("invalid_order")
            return self._call_api("GET", f"/orders/{args['order_id']}")
        if operation == "advance":
            fields(args, "ticks")
            if type(args["ticks"]) is not int or not 1 <= args["ticks"] <= 8:
                raise Rejected("invalid_ticks")
            return self._advance(args["ticks"])
        fields(args)
        if operation == "health":
            return self._call_api("GET", "/health")
        if operation == "restart":
            return self._restart()
        raise Rejected("out_of_scope")


def serve():
    service = None
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if service is None:
                    service = RecoveryService("/state/orders.sqlite", request["fixture"], isolated=True)
                    result = {"initialized": True}
                elif request["kind"] == "capture":
                    result = service.capture()
                elif request["kind"] == "assessment":
                    result = service.assessment(request["operation"], request["args"])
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
