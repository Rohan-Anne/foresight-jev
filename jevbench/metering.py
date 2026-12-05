"""The single place where cost is measured.

Every HTTP attempt to a model (Jev, the text helper, or an auxiliary model used by a technique) passes through
`MeteredTransport`, including retries, errors and requests whose result is later discarded. Techniques cannot
reach a model endpoint any other way: `guard_sockets` refuses unmetered connections to model hosts.

Tokens: `input_tokens_reported` is what the provider returned in `usage` (authoritative when present).
`input_tokens_est` is a provider-independent estimate (UTF-8 characters / 4) computed on the exact bytes sent,
so pruning/compression effects are comparable even when a provider omits usage.
"""

import contextlib
import contextvars
import json
import math
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

_purpose = contextvars.ContextVar("jevbench_purpose", default="unknown")
_metered = threading.local()


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


# Jev bills by request size: billed input tokens ~= SLOPE * estimate_tokens(request body) + INTERCEPT, per request.
# Fit on results/baseline-test_task-100 (1,602 Jev calls, median absolute error 5.8%). Used when the backend does
# not bill (Laya reports 0) or for offline estimates, so costs stay in Jev's units whichever model answers.
JEV_BILLED_SLOPE, JEV_BILLED_INTERCEPT = 2.135, -2760.0


def jev_billed_estimate(body_tokens_est: int) -> float:
    return max(0.0, JEV_BILLED_SLOPE * body_tokens_est + JEV_BILLED_INTERCEPT)


def jev_token_field(rows) -> str:
    """Token field for cost comparisons: Jev's reported usage when every request reported a real bill, otherwise the
    billing estimate from request size (backends such as Laya report 0)."""
    reported = [r.get("jev_input_tokens_reported") for r in rows if r.get("jev_requests")]
    if reported and all(v is not None for v in reported) and any(v > 0 for v in reported):
        return "jev_input_tokens_reported"
    return "jev_input_tokens_billed_est"


def backfill_billed_estimate(row: dict) -> None:
    """Rows recorded before the billing estimate existed: derive it from the stored size estimate."""
    if "jev_input_tokens_billed_est" not in row:
        requests = row.get("jev_requests") or 0
        row["jev_input_tokens_billed_est"] = max(0.0, JEV_BILLED_SLOPE * (row.get("jev_input_tokens_est") or 0)
                                                 + JEV_BILLED_INTERCEPT * requests)


TOKEN_SOURCES = {"jev_input_tokens_reported": "reported by Jev",
                 "jev_input_tokens_billed_est": "estimated Jev billing (from request size; backend reports none)"}


def _reported_usage(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None, None
    inp = usage.get("input_tokens", usage.get("prompt_tokens"))
    out = usage.get("output_tokens", usage.get("completion_tokens"))
    return (inp if isinstance(inp, (int, float)) else None), (out if isinstance(out, (int, float)) else None)


class Recorder:
    """Append-only JSONL event log for one episode (or one replay)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sequence = 0
        self.lock = threading.Lock()

    def emit(self, event: str, **data):
        with self.lock:
            self.sequence += 1
            row = {"event": event, "seq": self.sequence, "t_ns": time.time_ns(), **data}
            with self.path.open("a") as stream:
                stream.write(json.dumps(row, default=str) + "\n")

    def events(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]


@contextlib.contextmanager
def purpose(name: str):
    token = _purpose.set(name)
    try:
        yield
    finally:
        _purpose.reset(token)


class Endpoints:
    """Which hosts are models, and how a request is classified."""

    def __init__(self, jev_url: str, text_url: str | None, aux_url: str | None, jev_rewrite: str | None = None):
        self.jev = urlsplit(jev_url)
        self.text = urlsplit(text_url) if text_url else None
        self.aux = urlsplit(aux_url) if aux_url else None
        self.jev_rewrite = urlsplit(jev_rewrite) if jev_rewrite else None

    @staticmethod
    def _hostport(parts):
        return parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)

    def model_hostports(self):
        out = set()
        for parts in (self.jev, self.text, self.aux, self.jev_rewrite):
            if parts is not None and parts.hostname:
                out.add(self._hostport(parts))
        return out

    def classify(self, url: httpx.URL, current_purpose: str) -> str:
        if current_purpose.startswith("aux"):
            return "aux"
        if str(url.path).endswith("/v1/systemone"):
            return "jev"
        return "text"


class MeteredTransport(httpx.BaseTransport):
    def __init__(self, inner: httpx.BaseTransport, recorder: Recorder, endpoints: Endpoints, budget=None):
        self.inner, self.recorder, self.endpoints, self.budget = inner, recorder, endpoints, budget

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        current = _purpose.get()
        backend = self.endpoints.classify(request.url, current)
        if backend == "jev" and self.endpoints.jev_rewrite is not None:
            rw = self.endpoints.jev_rewrite
            request.url = request.url.copy_with(scheme=rw.scheme, host=rw.hostname, port=rw.port)
            request.headers["host"] = rw.netloc
        if self.budget is not None and backend == "jev":
            self.budget.charge()
        body = request.content.decode("utf-8", errors="replace") if request.content else ""
        try:
            requested_model = json.loads(body).get("model") if body else None
        except ValueError:
            requested_model = None
        row = {
            "backend": backend,
            "purpose": current,
            "host": request.url.host,
            "path": request.url.path,
            "request_bytes": len(request.content or b""),
            "input_tokens_est": estimate_tokens(body),
            "model_requested": requested_model,
        }
        if backend == "jev":
            row["input_tokens_billed_est"] = jev_billed_estimate(row["input_tokens_est"])
        started = time.perf_counter()
        _metered.active = True
        try:
            response = self.inner.handle_request(request)
            response.read()
        except Exception as error:
            row.update(status=None, error=f"{type(error).__name__}: {error}",
                       ms=(time.perf_counter() - started) * 1000)
            self.recorder.emit("http", **row)
            raise
        finally:
            _metered.active = False
        row["ms"] = (time.perf_counter() - started) * 1000
        row["status"] = response.status_code
        try:
            data = json.loads(response.content)
        except ValueError:
            data = None
        row["input_tokens_reported"], row["output_tokens_reported"] = _reported_usage(data)
        row["model_reported"] = data.get("model") if isinstance(data, dict) else None
        self.recorder.emit("http", **row)
        return response

    def close(self):
        self.inner.close()


class JevBudget:
    """Hard stop on Jev requests for a whole campaign (protects real money). Shared through a file counter."""

    def __init__(self, path: Path | None, limit: int | None):
        self.path, self.limit = path, limit

    def charge(self):
        if self.path is None or self.limit is None:
            return
        used = int(self.path.read_text() or 0) if self.path.exists() else 0
        if used >= self.limit:
            raise RuntimeError(f"Campaign Jev request budget ({self.limit}) exhausted; no request sent.")
        self.path.write_text(str(used + 1))


def metered_client(recorder: Recorder, endpoints: Endpoints, budget=None, timeout=60) -> httpx.Client:
    inner = httpx.HTTPTransport(http2=True)
    return httpx.Client(http2=True, timeout=timeout, transport=MeteredTransport(inner, recorder, endpoints, budget))


_unguarded_connect = None


def guard_sockets(endpoints: Endpoints) -> None:
    """Refuse TCP connections to model hosts that do not originate inside the metered transport, until
    `release_sockets()`. Installing again replaces the previous guard instead of stacking on it."""
    global _unguarded_connect
    if _unguarded_connect is None:
        _unguarded_connect = socket.socket.connect
    original = _unguarded_connect
    guarded = set()
    for host, port in endpoints.model_hostports():
        try:
            for info in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP):
                guarded.add((info[4][0], port))
        except OSError:
            continue

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
            if (address[0], address[1]) in guarded and not getattr(_metered, "active", False):
                raise PermissionError(
                    f"Unmetered connection to model endpoint {address[0]}:{address[1]} refused. "
                    "Use ctx.llm(...) or the provided call_jev/call_text functions.")
        return original(self, address)

    socket.socket.connect = connect


def release_sockets() -> None:
    global _unguarded_connect
    if _unguarded_connect is not None:
        socket.socket.connect = _unguarded_connect
        _unguarded_connect = None


class LocalMeter:
    """Techniques record in-process model inference (no HTTP) here so it appears in cost reports."""

    def __init__(self, recorder: Recorder):
        self.recorder = recorder

    @contextlib.contextmanager
    def __call__(self, name: str, input_tokens: int | None = None):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.recorder.emit("local_model", name=name, ms=(time.perf_counter() - started) * 1000,
                               input_tokens=input_tokens)


def summarize(events) -> dict:
    """Per-episode cost metrics from the event log. Failures and retries are always included."""
    http = [e for e in events if e["event"] == "http"]
    out = {}
    for backend in ("jev", "text", "aux"):
        rows = [e for e in http if e["backend"] == backend]
        reported = [e.get("input_tokens_reported") for e in rows]
        out[f"{backend}_requests"] = len(rows)
        out[f"{backend}_requests_failed"] = sum(1 for e in rows if not e.get("status") or e["status"] >= 400)
        out[f"{backend}_input_tokens_est"] = sum(e.get("input_tokens_est", 0) for e in rows)
        out[f"{backend}_input_tokens_reported"] = (
            sum(reported) if rows and all(isinstance(r, (int, float)) for r in reported) else None)
        out[f"{backend}_ms"] = sum(e.get("ms", 0) for e in rows)
    out["jev_input_tokens_billed_est"] = sum(e.get("input_tokens_billed_est", 0) for e in http if e["backend"] == "jev")
    local = [e for e in events if e["event"] == "local_model"]
    out["local_model_calls"] = len(local)
    out["local_model_ms"] = sum(e.get("ms", 0) for e in local)
    out["model_wait_ms"] = out["jev_ms"] + out["text_ms"] + out["aux_ms"]
    out["jev_models_reported"] = sorted({e["model_reported"] for e in http
                                         if e["backend"] == "jev" and e.get("model_reported")})
    return out
