"""Local benchmark web server: per-episode isolated state and a private evaluator API.

* `/__start?ep=<episode>&to=/shop/` binds the (isolated) browser context to an episode via cookie, then redirects.
* `/<app>/...` serves the app with that episode's state.
* `/__admin/*` requires the X-Admin-Token header. The token never appears in any page, so the agent cannot read
  or modify evaluator state; the harness uses it to reset episodes and read final state (like WebArena's DB checks).
"""

import copy
import json
import secrets
import threading
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import mail, shop, tracker, travel, wiki
from .common import Request, Response, esc, not_found

APPS = {"shop": shop, "mail": mail, "travel": travel, "tracker": tracker, "wiki": wiki}


class EpisodeStore:
    def __init__(self):
        self.episodes = {}
        self.lock = threading.Lock()

    def reset(self, episode, app, variant):
        if app not in APPS:
            raise ValueError(f"Unknown app {app!r}")
        with self.lock:
            self.episodes[episode] = {"app": app, "state": APPS[app].initial_state(variant or {})}

    def snapshot(self, episode):
        with self.lock:
            data = self.episodes.get(episode)
            return copy.deepcopy(data) if data else None


def make_handler(store: EpisodeStore, token: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _send(self, response: Response, extra_headers=None):
            body = response.body.encode()
            self.send_response(response.status)
            headers = {"Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store",
                       **response.headers, **(extra_headers or {})}
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, data):
            self._send(Response(status=status, body=json.dumps(data), headers={"Content-Type": "application/json"}))

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length).decode() if length else ""

        def _admin(self, method, url):
            if url.path == "/__admin/health":
                return self._json(200, {"ok": True, "apps": sorted(APPS)})
            if not secrets.compare_digest(self.headers.get("X-Admin-Token", ""), token):
                return self._json(403, {"error": "forbidden"})
            if url.path == "/__admin/reset" and method == "POST":
                data = json.loads(self._body() or "{}")
                try:
                    store.reset(data["episode"], data["app"], data.get("variant"))
                except (KeyError, ValueError) as error:
                    return self._json(400, {"error": str(error)})
                return self._json(200, {"ok": True})
            if url.path == "/__admin/state" and method == "GET":
                episode = parse_qs(url.query).get("episode", [""])[0]
                snap = store.snapshot(episode)
                return self._json(200, snap) if snap else self._json(404, {"error": "unknown episode"})
            return self._json(404, {"error": "unknown admin route"})

        def _handle(self, method):
            url = urlsplit(self.path)
            form = {}
            if method == "POST" and not url.path.startswith("/__admin"):
                form = {k: v[-1] for k, v in parse_qs(self._body(), keep_blank_values=True).items()}
            if url.path.startswith("/__admin"):
                return self._admin(method, url)
            if url.path == "/favicon.ico":
                return self._send(Response(status=204))
            if url.path == "/__start":
                q = parse_qs(url.query)
                episode, target = q.get("ep", [""])[0], q.get("to", ["/"])[0]
                if not target.startswith("/") or target.startswith("//"):
                    target = "/"
                cookie = f"jb_ep={episode}; Path=/; HttpOnly; SameSite=Lax"
                return self._send(Response(status=303, headers={"Location": target, "Set-Cookie": cookie}))
            parts = url.path.split("/", 2)
            app = APPS.get(parts[1] if len(parts) > 1 else "")
            if app is None:
                return self._send(not_found())
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            episode = cookie["jb_ep"].value if "jb_ep" in cookie else ""
            with store.lock:
                data = store.episodes.get(episode)
                if not data or data["app"] != parts[1]:
                    return self._send(Response(status=403, body=(
                        "<!doctype html><title>No session</title><main><h1>Session not available</h1>"
                        f"<p>This {esc(parts[1])} session has not been started.</p></main>")))
                request = Request(method=method, path="/" + (parts[2] if len(parts) > 2 else ""),
                                  query={k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()},
                                  form=form, state=data["state"], episode=episode)
                response = app.handle(request)
            self._send(response)

        def do_GET(self):  # noqa: N802
            self._handle("GET")

        def do_POST(self):  # noqa: N802
            self._handle("POST")

    return Handler


class SiteServer:
    def __init__(self, port: int, token: str | None = None):
        self.port = port
        self.token = token or secrets.token_hex(16)
        self.store = EpisodeStore()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(self.store, self.token))
        self.port = self.httpd.server_address[1]
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
