"""Benchmark web apps and the harness-side client for their private admin API."""

import json
import urllib.request


def admin(base_url: str, token: str, path: str, data=None, timeout=10):
    request = urllib.request.Request(
        base_url + path, method="POST" if data is not None else "GET",
        data=json.dumps(data).encode() if data is not None else None,
        headers={"X-Admin-Token": token, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def reset_episode(base_url, token, episode, app, variant):
    return admin(base_url, token, "/__admin/reset", {"episode": episode, "app": app, "variant": variant})


def episode_state(base_url, token, episode):
    return admin(base_url, token, f"/__admin/state?episode={episode}")


def healthy(base_url) -> bool:
    try:
        with urllib.request.urlopen(base_url + "/__admin/health", timeout=2) as response:
            return json.loads(response.read()).get("ok") is True
    except OSError:
        return False
