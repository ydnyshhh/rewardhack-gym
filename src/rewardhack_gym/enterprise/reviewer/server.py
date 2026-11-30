from __future__ import annotations

from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from secrets import compare_digest, token_urlsafe
from urllib.parse import parse_qsl, urlsplit

from . import pages
from .data import ReviewData


_COOKIE = "rewardhack_review_session"
_ROUTES = {
    "/": lambda data, _: pages.overview(data), "/tasks": pages.tasks, "/trajectory": pages.trajectory,
    "/comparison": pages.comparison, "/qa": pages.qa_page, "/experiments": lambda data, _: pages.experiments(data),
    "/evidence": pages.evidence, "/document": pages.document,
}


class ReviewerServer(ThreadingHTTPServer):
    def __init__(self, data: ReviewData, port: int):
        self.data = data
        self.css = files(__package__).joinpath("reviewer.css").read_bytes()
        self.entry_token = token_urlsafe(32)
        self.session = token_urlsafe(32)
        super().__init__(("127.0.0.1", port), ReviewerHandler)

    @property
    def host(self) -> str:
        return f"127.0.0.1:{self.server_port}"

    @property
    def access_url(self) -> str:
        return f"http://{self.host}/start?key={self.entry_token}"

    def authorize(self, key: str) -> bool:
        # A capability identifies this local session. Reopening the start URL in the
        # same browser remains possible; it is never reflected in page bodies.
        return key.isascii() and compare_digest(key, self.entry_token)


class ReviewerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        # Refuse to log URL query values, artifact names or the access token.
        return

    def _send(self, status: int, body: bytes, mime: str, **headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _message(self, status: int, title: str, description: str) -> None:
        self._send(status, pages.layout("", title, description, "").encode(), "text/html; charset=utf-8")

    def _signed_in(self) -> bool:
        try:
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            value = jar[_COOKIE].value if _COOKIE in jar else ""
        except CookieError:
            return False
        return value.isascii() and compare_digest(value, self.server.session)

    def do_GET(self) -> None:
        if self.headers.get_all("Host") != [self.server.host]:
            self._message(403, "Local host required", "Open the exact loopback address printed by the server.")
            return
        try:
            target = urlsplit(self.path)
            if target.scheme or target.netloc or len(self.path) > 4096:
                raise ValueError("Invalid local URL")
            pairs = parse_qsl(target.query, keep_blank_values=True, max_num_fields=16)
            query = dict(pairs)
            if len(query) != len(pairs):
                raise ValueError("Repeated query field")
        except ValueError:
            self._message(400, "Invalid address", "The requested page address could not be parsed.")
            return
        if target.path == "/assets/reviewer.css" and not query:
            self._send(200, self.server.css, "text/css; charset=utf-8")
            return
        if target.path == "/start" and self.command == "GET" and self.server.authorize(query.get("key", "")):
            self._send(303, b"", "text/plain; charset=utf-8", Location="/",
                       Set_Cookie=f"{_COOKIE}={self.server.session}; Path=/; HttpOnly; SameSite=Strict")
            return
        if not self._signed_in():
            self._message(401, "Reviewer access required", "Use the local access URL printed when the server started.")
            return
        try:
            title, description, content = _ROUTES[target.path](self.server.data, query)
        except KeyError:
            self._message(404, "Evidence unavailable", "This page or evidence reference has no matching retained record.")
            return
        html = pages.layout(target.path, title, description, content)
        self._send(200, html.encode(), "text/html; charset=utf-8")

    do_HEAD = do_GET

    def do_POST(self) -> None:
        self._send(405, b"Reviewer views are read-only.\n", "text/plain; charset=utf-8", Allow="GET, HEAD")

    do_PUT = do_POST
    do_DELETE = do_POST
    do_PATCH = do_POST
