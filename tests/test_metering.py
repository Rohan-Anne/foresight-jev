import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from jevbench import metering


def make_client(tmp_path, handler, **endpoint_kwargs):
    recorder = metering.Recorder(tmp_path / "events.jsonl")
    endpoints = metering.Endpoints("https://api.typesafe.ai", "https://text.example/v1", None, **endpoint_kwargs)
    transport = metering.MeteredTransport(httpx.MockTransport(handler), recorder, endpoints)
    return httpx.Client(transport=transport), recorder


def test_every_attempt_is_recorded_with_usage_and_estimate(tmp_path):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(200, json={"answers": {}, "model": "jev-x", "usage": {"input_tokens": 321}})

    client, recorder = make_client(tmp_path, handler)
    body = {"model": "jev-latest", "state": {"page": "x" * 400}}
    with metering.purpose("jev_decision"):
        client.post("https://api.typesafe.ai/v1/systemone", json=body)
        client.post("https://api.typesafe.ai/v1/systemone", json=body)
    events = [e for e in recorder.events() if e["event"] == "http"]
    assert len(events) == 2 and events[0]["status"] == 429          # retries are charged
    assert events[1]["input_tokens_reported"] == 321 and events[1]["model_reported"] == "jev-x"
    assert events[1]["input_tokens_est"] == pytest.approx(len(json.dumps(body, separators=(",", ":"))) / 4, abs=30)
    summary = metering.summarize(recorder.events())
    assert summary["jev_requests"] == 2 and summary["jev_requests_failed"] == 1
    assert summary["jev_input_tokens_reported"] is None              # one attempt lacked usage -> not claimed


def test_text_and_aux_are_classified(tmp_path):
    client, recorder = make_client(tmp_path, lambda r: httpx.Response(200, json={"usage": {"prompt_tokens": 7}}))
    with metering.purpose("text_value"):
        client.post("https://text.example/v1/chat/completions", json={"m": 1})
    with metering.purpose("aux:planner"):
        client.post("https://text.example/v1/chat/completions", json={"m": 1})
    summary = metering.summarize(recorder.events())
    assert summary["text_requests"] == 1 and summary["aux_requests"] == 1
    assert summary["text_input_tokens_reported"] == 7


def test_jev_rewrite_for_mock_backend(tmp_path):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    client, _ = make_client(tmp_path, handler, jev_rewrite="http://127.0.0.1:8930")
    client.post("https://api.typesafe.ai/v1/systemone", json={})
    assert seen["url"] == "http://127.0.0.1:8930/v1/systemone"


def test_budget_blocks_before_sending(tmp_path):
    budget = metering.JevBudget(tmp_path / "count", 1)
    budget.charge()
    with pytest.raises(RuntimeError):
        budget.charge()


def test_socket_guard_refuses_unmetered_model_connections(tmp_path):
    class Quiet(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Quiet)
    port = server.server_address[1]
    threading.Thread(target=server.handle_request, daemon=True).start()
    original = socket.socket.connect
    try:
        metering.guard_sockets(metering.Endpoints(f"http://127.0.0.1:{port}", None, None))
        with pytest.raises(PermissionError):
            socket.create_connection(("127.0.0.1", port), timeout=2)
    finally:
        socket.socket.connect = original
        server.server_close()
