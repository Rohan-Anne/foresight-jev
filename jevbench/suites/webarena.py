"""Load WebArena task configs into jevbench tasks (requires a self-hosted WebArena deployment).

`--webarena-config path/to/webarena.json`:
{
  "config_dir": "/path/to/webarena/config_files",        # the generated per-task JSON files (0.json, 1.json, ...)
  "sites": {"__SHOPPING__": "http://localhost:7770", "__SHOPPING_ADMIN__": "http://localhost:7780/admin",
            "__REDDIT__": "http://localhost:9999", "__GITLAB__": "http://localhost:8023",
            "__MAP__": "http://localhost:3000", "__WIKIPEDIA__": "http://localhost:8888", "__HOMEPAGE__": "..."},
  "auth_dir": "/path/to/webarena/.auth",                  # Playwright storage_state files from WebArena's auto-login
  "task_ids": [0, 1, 2],                                   # optional subset
  "include_unsupported": false
}

Evaluator mapping (verify against the WebArena release you deploy):
  url_match     -> url check, op "webarena" (same path, reference query params present)
  program_html  -> page checks; locator "" = full page HTML; url "last" = final page; "func:..." locators need
                   WebArena's Python helpers -> unsupported
  string_match  -> answer checks on the Option-B final answer (exact_match, must_include). fuzzy_match needs
                   WebArena's LLM grader and is excluded unless include_unsupported (then UNVERIFIED).
Tasks with require_reset=true change shared site state; run them only on a freshly reset deployment.
"""

import json
import re
from pathlib import Path


def _substitute(text, sites):
    for key, value in sites.items():
        text = text.replace(key, value.rstrip("/"))
    return text


def _cookies(storage_state: Path):
    data = json.loads(storage_state.read_text())
    out = []
    for c in data.get("cookies", []):
        cookie = {k: c[k] for k in ("name", "value", "domain", "path", "httpOnly", "secure") if k in c}
        if c.get("expires", -1) not in (-1, None):
            cookie["expires"] = c["expires"]
        if c.get("sameSite") in ("Strict", "Lax", "None"):
            cookie["sameSite"] = c["sameSite"]
        out.append(cookie)
    return out


def convert(raw: dict, sites: dict, auth_dir: Path | None = None) -> dict:
    ev = raw.get("eval", {})
    checks = []
    for kind in ev.get("eval_types", []):
        if kind == "url_match":
            checks.append({"type": "url", "op": "webarena", "value": _substitute(ev.get("reference_url", ""), sites)})
        elif kind == "program_html":
            for item in ev.get("program_html", []):
                locator = item.get("locator", "")
                url = item.get("url", "last")
                if locator.startswith("func:") or url.startswith("func:"):
                    checks.append({"type": "unsupported", "reason": f"WebArena helper function: {locator or url}"})
                    continue
                js = "document.documentElement.outerHTML" if not locator.strip() else locator
                target = "last" if url == "last" else _substitute(url, sites)
                req = item.get("required_contents", {})
                if "exact_match" in req:
                    checks.append({"type": "page", "url": target, "locator": js, "op": "equals",
                                   "value": req["exact_match"]})
                if "must_include" in req:
                    checks.append({"type": "page", "url": target, "locator": js, "op": "includes_all",
                                   "value": [m for m in req["must_include"]]})
                if "must_exclude" in req:
                    for m in req["must_exclude"]:
                        checks.append({"type": "page", "url": target, "locator": js, "op": "excludes_text", "value": m})
        elif kind == "string_match":
            # Answered by the Option-B answer step (identical for every technique).
            refs = ev.get("reference_answers") or {}
            if "exact_match" in refs:
                checks.append({"type": "answer", "op": "exact_match", "value": refs["exact_match"]})
            if "must_include" in refs:
                checks.append({"type": "answer", "op": "must_include", "value": list(refs["must_include"])})
            if "fuzzy_match" in refs:
                checks.append({"type": "unsupported",
                               "reason": "fuzzy_match needs WebArena's LLM grader (not implemented)"})
        else:
            checks.append({"type": "unsupported", "reason": f"unknown eval type {kind}"})
    task = {
        "id": f"webarena.{raw['task_id']}",
        "suite": "webarena",
        "app": (raw.get("sites") or ["unknown"])[0],
        "template": f"webarena.tpl{raw.get('intent_template_id', raw['task_id'])}",
        "split": "test",
        "generalization": "webarena",
        "goal": raw["intent"],
        "start_url": _substitute(raw["start_url"].split(" |AND| ")[0], sites),
        "eval": {"checks": checks},
        "require_reset": bool(raw.get("require_reset")),
        "supported": all(c["type"] != "unsupported" for c in checks),
        "answer_step": True,
        "difficulty": None,
        "tags": sorted(ev.get("eval_types", [])),
    }
    state = raw.get("storage_state")
    if raw.get("require_login") and state and auth_dir:
        path = auth_dir / Path(state).name
        if path.exists():
            task["cookies"] = _cookies(path)
        else:
            task["supported"] = False
            task["eval"]["checks"].append({"type": "unsupported", "reason": f"missing login state {path}"})
    return task


def load(config_path: Path) -> list[dict]:
    cfg = json.loads(Path(config_path).read_text())
    folder = Path(cfg["config_dir"])
    auth = Path(cfg["auth_dir"]) if cfg.get("auth_dir") else None
    wanted = set(cfg.get("task_ids") or [])
    files = sorted(folder.glob("*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    tasks = []
    for path in files:
        raw = json.loads(path.read_text())
        if "task_id" not in raw or (wanted and raw["task_id"] not in wanted):
            continue
        task = convert(raw, cfg["sites"], auth)
        if task["supported"] or cfg.get("include_unsupported"):
            tasks.append(task)
    return tasks
