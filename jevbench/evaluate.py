"""Outcome evaluation: functional correctness from the final environment state, never from the agent's DONE.

Check types (WebArena-equivalent in brackets):
  state  - query the app's backend state for this episode            [DB/API checks]
  url    - final URL                                                   [url_match]
  page   - run a JS locator in the final page (or a fresh tab at url)  [program_html]
  answer - the Option-B final answer                                  [string_match: exact_match / must_include]
  judge  - outcome decided later by the benchmark's official judge (Online-Mind2Web WebJudge) -> "pending"
  unsupported - task needs something this harness cannot evaluate (reported as UNVERIFIED)

Result status: "passed" | "failed" | "error" (could not evaluate -> UNVERIFIED, never a pass) | "pending" (awaiting
the official judge; counted as unverified until judged).
"""

import re
from urllib.parse import urlsplit


def norm(value):
    if isinstance(value, str):
        return re.sub(r"[.!?]+$", "", " ".join(value.lower().split()))
    if isinstance(value, list):
        return [norm(v) for v in value]
    if isinstance(value, dict):
        return {k: norm(v) for k, v in value.items()}
    return value


def matches(actual, expected) -> bool:
    """Deep match: dicts are subset-matched, lists must match element-wise, strings are normalized."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            matches(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    return norm(actual) == norm(expected)


_SEGMENT = re.compile(r"^(?P<name>[^\[\]]*)(?:\[(?P<sel>[^\]]+)\])?$")


class PathError(LookupError):
    pass


def resolve(data, path: str):
    """`issues[number=13].status`, `orders[0]`, `emails[id=m05].archived`, `last_search`."""
    current = data
    for segment in path.split("."):
        m = _SEGMENT.match(segment)
        if not m:
            raise PathError(f"bad path segment {segment!r}")
        if m["name"]:
            if not isinstance(current, dict) or m["name"] not in current:
                raise PathError(f"{m['name']!r} not found")
            current = current[m["name"]]
        if m["sel"] is not None:
            if not isinstance(current, list):
                raise PathError(f"cannot select [{m['sel']}] from non-list")
            if "=" in m["sel"]:
                key, value = m["sel"].split("=", 1)
                found = [x for x in current if isinstance(x, dict) and str(x.get(key)) == value]
                if not found:
                    raise PathError(f"no element with {key}={value}")
                current = found[0]
            else:
                index = int(m["sel"])
                if not -len(current) <= index < len(current):
                    raise PathError(f"index {index} out of range")
                current = current[index]
    return current


def apply_op(op: str, actual, value) -> bool:
    if op == "equals":
        return matches(actual, value)
    if op == "subset":
        return isinstance(value, dict) and matches(actual, value)
    if op == "contains":
        return isinstance(actual, list) and any(matches(a, value) for a in actual)
    if op == "not_contains":
        return isinstance(actual, list) and not any(matches(a, value) for a in actual)
    if op == "length":
        return hasattr(actual, "__len__") and len(actual) == value
    if op == "count":
        items = actual.values() if isinstance(actual, dict) else actual
        return sum(1 for a in items if matches(a, value["where"])) == value["equals"]
    if op == "includes_text":
        return norm(value) in norm(actual if isinstance(actual, str) else str(actual))
    if op == "excludes_text":
        return norm(value) not in norm(actual if isinstance(actual, str) else str(actual))
    if op == "exact_match":
        return norm(actual) == norm(value)
    if op == "must_include":
        values = value if isinstance(value, list) else [value]
        return all(norm(v) in norm(str(actual)) for v in values)
    if op == "includes_all":
        return all(norm(v) in norm(str(actual)) for v in value)
    raise ValueError(f"unknown op {op!r}")


def url_check(op, actual_url, value) -> bool:
    actual = urlsplit(actual_url or "")
    if op == "path_equals":
        return actual.path.rstrip("/") == value.rstrip("/")
    if op == "equals":
        return (actual_url or "").rstrip("/") == value.rstrip("/")
    if op == "prefix":
        return (actual_url or "").startswith(value)
    if op == "webarena":
        # WebArena url_match: same path and the reference query parameters are present with the same values.
        ref = urlsplit(value)
        if actual.path.rstrip("/") != ref.path.rstrip("/"):
            return False
        from urllib.parse import parse_qs
        got, want = parse_qs(actual.query), parse_qs(ref.query)
        return all(sorted(got.get(k, [])) == sorted(v) for k, v in want.items())
    raise ValueError(f"unknown url op {op!r}")


def evaluate(task: dict, *, state=None, page=None, answer=None) -> dict:
    """`state`: backend state dict (or None if the suite has no backend). `page`: object with
    `.url()`, `.run(js)`, `.run_at(url, js)` bound to the episode's final browser context."""
    results = []
    for check in task["eval"]["checks"]:
        entry = {"check": check, "passed": False}
        try:
            kind = check["type"]
            if kind == "unsupported":
                raise RuntimeError(check.get("reason", "unsupported check"))
            if kind == "judge":
                entry["pending"] = True
                results.append(entry)
                continue
            if kind == "answer":
                entry["actual"] = answer
                entry["passed"] = answer is not None and apply_op(check["op"], answer, check["value"])
                results.append(entry)
                continue
            if kind == "state":
                if state is None:
                    raise RuntimeError("no backend state available")
                try:
                    actual = resolve(state, check["path"])
                except PathError as missing:
                    actual, entry["detail"] = None, str(missing)
                entry["actual"] = actual
                entry["passed"] = actual is not None and apply_op(check["op"], actual, check["value"])
            elif kind == "url":
                actual = page.url()
                entry["actual"] = actual
                entry["passed"] = url_check(check["op"], actual, check["value"])
            elif kind == "page":
                target = check.get("url", "last")
                actual = page.run(check["locator"]) if target == "last" else page.run_at(target, check["locator"])
                entry["actual"] = actual
                entry["passed"] = actual is not None and apply_op(check["op"], actual, check["value"])
        except Exception as error:  # noqa: BLE001 - evaluation failures must be visible, not silent passes
            entry["error"] = f"{type(error).__name__}: {error}"
        results.append(entry)
    # A definite failure fails the task; otherwise any evaluation error makes it unverified.
    if any(not r["passed"] and "error" not in r and not r.get("pending") for r in results):
        status = "failed"
    elif any(r.get("pending") for r in results):
        status = "pending"
    elif any("error" in r for r in results):
        status = "error"
    else:
        status = "passed"
    return {"status": status, "success": status == "passed", "checks": results}
