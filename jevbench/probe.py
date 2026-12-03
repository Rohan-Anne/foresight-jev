"""`./jb probe`: open every live task's start page through Jev's own observation, with NO model calls.

Live websites change and some block automated browsers. Probing before a campaign records which tasks are
currently reachable, so a failure caused by a site outage or bot wall is distinguishable from a technique failure.
The probe never excludes tasks automatically: excluding tasks after seeing results would bias comparisons.
"""

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config

BLOCKED = re.compile(r"(captcha|access denied|are you a robot|verify you are (a )?human|unusual traffic|"
                     r"request blocked|forbidden|attention required|pardon our interruption|press (&|and) hold)", re.I)


def probe(tasks, out: Path, progress=print):
    config.apply_browser_env()
    from . import browser as jbrowser
    from .oracle import observe_fn

    jbrowser.ensure_daemon()
    Browser = jbrowser.isolated_browser_class()
    rows = []
    for task in tasks:
        row = {"task_id": task["id"], "start_url": task["start_url"], "status": "error"}
        started = time.perf_counter()
        browser = None
        try:
            browser = Browser(task["start_url"])
            page = observe_fn(browser)()
            text = f"{page.get('title', '')}\n{page.get('text', '')[:3000]}"
            row.update(final_url=page["url"], title=page.get("title"), actions=len(page["actions"]),
                       text_chars=len(page.get("text", "")))
            if BLOCKED.search(text):
                row["status"] = "blocked"
            elif len(page["actions"]) <= 3:
                row["status"] = "empty"
            else:
                row["status"] = "ok"
        except Exception as error:  # noqa: BLE001
            row["error"] = f"{type(error).__name__}: {error}"
        finally:
            if browser is not None:
                try:
                    browser.close()
                except Exception:  # noqa: BLE001
                    pass
        row["seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        progress(f"{row['status']:<8} {task['id']:<45} {row.get('actions', '-'):>4} actions  {row.get('title', '')!s:.60}")
    record = {"created": datetime.now(timezone.utc).isoformat(), "tasks": len(rows),
              "counts": {s: sum(r["status"] == s for r in rows) for s in ("ok", "blocked", "empty", "error")},
              "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    return record
