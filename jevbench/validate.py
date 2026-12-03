"""`jevbench validate`: prove every task is solvable, non-trivial and deterministic BEFORE spending Jev calls."""

import json
import time
import uuid
from datetime import datetime, timezone

from . import config, suites


def validate_tasks(tasks, site_base, token, *, progress=print):
    config.apply_browser_env()
    from . import browser as jbrowser
    from . import sites
    from .evaluate import evaluate
    from .oracle import OracleError, execute, observe_fn

    jbrowser.ensure_daemon()
    Browser = jbrowser.isolated_browser_class()
    rows = []
    for task in tasks:
        row = {"task_id": task["id"], "null": None, "partial": None, "oracle": None, "deterministic": None,
               "error": None}
        started = time.perf_counter()
        fingerprints = []
        try:
            for phase in ("null", "partial", "oracle"):
                episode = f"validate-{uuid.uuid4().hex[:10]}"
                sites.reset_episode(site_base, token, episode, task["app"], task.get("variant"))
                browser = Browser(f"{site_base}/__start?ep={episode}&to={task['start_path']}")
                try:
                    observe = observe_fn(browser)
                    fingerprints.append(observe()["fingerprint"])
                    if phase == "oracle":
                        execute(browser, task["oracle"], observe)
                    elif phase == "partial":
                        execute(browser, task["oracle"][:-1], observe)
                    state = sites.episode_state(site_base, token, episode)["state"]
                    verdict = evaluate(task, state=state, page=jbrowser.EvalPage(browser))
                    row[phase] = verdict["status"]
                    if phase == "oracle" and verdict["status"] != "passed":
                        row["oracle_detail"] = [c for c in verdict["checks"] if not c["passed"]]
                finally:
                    browser.close()
            row["deterministic"] = len(set(fingerprints)) == 1
        except OracleError as error:
            row["error"] = f"oracle: {error}"
        except Exception as error:  # noqa: BLE001
            row["error"] = f"{type(error).__name__}: {error}"
        row["ok"] = (row["null"] == "failed" and row["partial"] == "failed" and row["oracle"] == "passed"
                     and row["deterministic"] is True)
        row["seconds"] = round(time.perf_counter() - started, 2)
        rows.append(row)
        progress(f"{'OK ' if row['ok'] else 'BAD'} {task['id']:<38} null={row['null']} partial={row['partial']} "
                 f"oracle={row['oracle']} "
                 f"deterministic={row['deterministic']}{'  ' + row['error'] if row['error'] else ''}")
    return rows


def write_record(tasks, rows):
    record = {
        "created": datetime.now(timezone.utc).isoformat(),
        "suite_hash": suites.suite_hash(tasks),
        "harness_hash": config.package_hash(),
        "tasks": len(rows),
        "passed": sum(r["ok"] for r in rows),
        "rows": rows,
    }
    folder = config.RESULTS / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['suite_hash']}.json"
    path.write_text(json.dumps(record, indent=1))
    return path, record


def validation_status(suite_tasks, selected=None):
    """Validation is recorded per FULL-suite hash; `selected` (default: all) must all have passed."""
    path = config.RESULTS / "validation" / f"{suites.suite_hash(suite_tasks)}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    ok_ids = {r["task_id"] for r in record["rows"] if r["ok"]}
    selected = suite_tasks if selected is None else selected
    # Sites, evaluator and executor code can break tasks without changing the task list: tie validity to both.
    stale = record.get("harness_hash") != config.package_hash()
    return {"path": str(path), "suite_hash": record["suite_hash"], "harness_hash": record.get("harness_hash"),
            "stale": stale, "all_ok": not stale and all(t["id"] in ok_ids for t in selected),
            "bad": sorted(t["id"] for t in selected if t["id"] not in ok_ids)}
