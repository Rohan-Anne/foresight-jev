"""Benchmark self-validation (the practice behind WebArena-Verified / OSWorld-Verified).

For every task:
  1. NULL agent: evaluate the untouched initial state -> must FAIL (no task is passable by doing nothing / DONE).
  2. ORACLE: execute the scripted reference solution through Jev's OWN observation and executor
     (same snapshot.js element list, same freshness/occlusion checks) -> must PASS.
     This proves the task is solvable inside Jev's action space and that the checker accepts a correct solution.
  3. PARTIAL: the reference solution minus its final step -> must FAIL (the checker cannot pass early).
  4. DETERMINISM: independent resets produce the same initial observation fingerprint.
"""

import time

MAX_SCROLLS = 12


class OracleError(RuntimeError):
    pass


def _find(page, kind, label):
    if kind == "select":
        field, option = label
        hits = [a for a in page["actions"] if a["kind"] == "select" and a["label"] == f"{field} → {option}"]
    else:
        hits = [a for a in page["actions"] if a["kind"] == kind and a["label"] == label]
    if len(hits) > 1:
        raise OracleError(f"ambiguous {kind} target {label!r}: {len(hits)} matches (benchmark labelling bug)")
    return hits[0] if hits else None


def _already_selected(page, field, option):
    return any(a["kind"] == "select" and a["label"].startswith(field + " → ") and a.get("current_value") == option
               for a in page["actions"])


def execute(browser, steps, observe):
    """Run oracle steps. `observe()` returns a fresh Jev observation for `browser`."""
    page = observe()
    for step in steps:
        op, args = step[0], step[1:]
        kind = {"fill": "fill", "click": "click", "check": "click", "select": "select"}[op]
        label = (args[0], args[1]) if op == "select" else args[0]
        for _ in range(MAX_SCROLLS + 1):
            if op == "select" and _already_selected(page, *label):
                target = "skip"
                break
            target = _find(page, kind, label)
            if target:
                break
            scroll = next((a for a in page["actions"] if a["id"] == "scroll_down"), None)
            if not scroll:
                break
            browser.act(scroll, page)
            page = observe()
        if target is None:
            raise OracleError(f"step {step!r}: target not observable in Jev's action space")
        if target == "skip":
            continue
        if op == "check" and target.get("checked") == "true":
            continue
        browser.act(target, page, text=args[1] if op == "fill" else None)
        time.sleep(0.05)
        page = observe()
    return page


def observe_fn(browser):
    def observe():
        for _ in range(40):
            try:
                return browser.observe(screenshot=False)
            except Exception:  # StalePage while navigating
                time.sleep(0.1)
        raise OracleError("page never settled")
    return observe
