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
    try:
        metering.guard_sockets(metering.Endpoints(f"http://127.0.0.1:{port}", None, None))
        with pytest.raises(PermissionError):
            socket.create_connection(("127.0.0.1", port), timeout=2)
    finally:
        metering.release_sockets()
        server.server_close()


def test_released_guard_lets_the_next_run_check_its_model_server():
    server = socket.create_server(("127.0.0.1", 0))
    port = server.getsockname()[1]
    original = socket.socket.connect
    try:
        endpoints = metering.Endpoints(f"http://127.0.0.1:{port}", None, None)
        metering.guard_sockets(endpoints)
        metering.guard_sockets(endpoints)
        metering.release_sockets()
        assert socket.socket.connect is original
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    finally:
        socket.socket.connect = original
        server.close()


def test_backend_that_bills_nothing_is_costed_at_jevs_estimated_bill(tmp_path):
    reply = {"answers": {}, "model": "laya-browser", "usage": {"input_tokens": 0, "output_tokens": 0}}
    client, recorder = make_client(tmp_path, lambda r: httpx.Response(200, json=reply))
    with metering.purpose("jev_decision"):
        client.post("https://api.typesafe.ai/v1/systemone", json={"state": {"page": "x" * 20000}})
    event = next(e for e in recorder.events() if e["event"] == "http")
    assert event["input_tokens_billed_est"] == metering.jev_billed_estimate(event["input_tokens_est"]) > 0
    summary = metering.summarize(recorder.events())
    assert summary["jev_input_tokens_reported"] == 0 and summary["jev_input_tokens_billed_est"] > 0


def test_token_field_uses_real_bills_only():
    billed = {"jev_requests": 1, "jev_input_tokens_reported": 7000}
    zero = {"jev_requests": 1, "jev_input_tokens_reported": 0}
    missing = {"jev_requests": 1, "jev_input_tokens_reported": None}
    jev_free = {"jev_requests": 0, "jev_input_tokens_reported": 0}
    assert metering.jev_token_field([billed, jev_free]) == "jev_input_tokens_reported"
    assert metering.jev_token_field([zero, zero]) == "jev_input_tokens_billed_est"
    assert metering.jev_token_field([billed, missing]) == "jev_input_tokens_billed_est"


def test_old_rows_get_a_billing_estimate_per_request():
    row = {"jev_requests": 2, "jev_input_tokens_est": 4000}
    metering.backfill_billed_estimate(row)
    assert row["jev_input_tokens_billed_est"] == pytest.approx(2.135 * 4000 - 2 * 2760)
