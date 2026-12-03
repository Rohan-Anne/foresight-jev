"""Record episodes in the official Online-Mind2Web v2 submission schema (`online-mind2web-v2`).

Layout per episode:  <episode>/om2w/<task_id>/result.json  +  trajectory/0000.jpg, 0001.jpg, ...
Each executed Jev action becomes one ActionStep whose screenshot is the page RIGHT BEFORE the action (v2 rule).
A final TASK_COMPLETE step carries the final page and the Option-B answer. Grammar A action strings are used.
Jev has no free-text reasoning, so `thought` is null (allowed by the schema; WebJudge's Online-Mind2Web mode
does not read thoughts).
"""

import base64
import json
import re
from pathlib import Path

SCHEMA = "online-mind2web-v2"
TASK_ID = re.compile(r"^[A-Za-z0-9_\-]+$")
SCREENSHOT = re.compile(r"^(\d{4}|\d+_full_screenshot_\d+)\.(png|jpg|jpeg|webp)$")


def _quote(text, limit=80):
    text = " ".join(str(text or "").split())
    return (text[:limit] + "…") if len(text) > limit else text


def action_string(action: dict, text: str | None, changed: bool | None) -> str:
    kind = action.get("kind")
    status = "SUCCESS" if changed is not False else "FAILED"
    rect = action.get("rect") or {}
    target = (f"coords({round(rect['x'] + rect['w'] / 2)}, {round(rect['y'] + rect['h'] / 2)})"
              if rect else "page")
    label = action.get("label", "")
    if kind == "fill":
        return f"TYPE {target} -> type '{_quote(text)}' into the '{_quote(label)}' field | {status}"
    if kind == "select":
        field, _, option = label.partition(" → ")
        return f"SELECT {target} -> select '{_quote(option)}' from the '{_quote(field)}' dropdown | {status}"
    if kind == "scroll":
        direction = "down" if action.get("delta", 0) > 0 else "up"
        return f"SCROLL page -> scroll {direction} | {status}"
    if kind == "wait":
        return "WAIT page -> wait for the page to update | SUCCESS"
    role = action.get("role") or "element"
    return f"CLICK {target} -> click the '{_quote(label)}' {role} | {status}"


class TrajectoryRecorder:
    def __init__(self, folder: Path, task_id: str, task: str, reference_length: int):
        if not TASK_ID.match(task_id):
            raise ValueError(f"task_id {task_id!r} is not a valid Online-Mind2Web id")
        self.folder = Path(folder) / task_id
        (self.folder / "trajectory").mkdir(parents=True, exist_ok=True)
        self.task_id, self.task, self.reference_length = task_id, task, reference_length
        self.steps = []

    def _save(self, screenshot_b64: str | None) -> str:
        name = f"{len(self.steps):04d}.jpg"
        if screenshot_b64:
            (self.folder / "trajectory" / name).write_bytes(base64.b64decode(screenshot_b64))
        return name

    def add_action(self, page_before: dict, action: dict, text: str | None, changed: bool | None):
        name = self._save(page_before.get("screenshot"))
        self.steps.append({"step": len(self.steps), "screenshot": name, "url": page_before.get("url") or None,
                           "action": action_string(action, text, changed),
                           "action_status": "SUCCESS" if changed is not False else "FAILED", "thought": None})
        if action.get("kind") == "wait":
            self.steps[-1]["action_status"] = "SUCCESS"

    def finish(self, final_page: dict, answer: str | None) -> Path:
        name = self._save(final_page.get("screenshot"))
        answer = answer if answer else None
        self.steps.append({"step": len(self.steps), "screenshot": name, "url": final_page.get("url") or None,
                           "action": f"TASK_COMPLETE -> ANSWER: {answer or ''}".rstrip(), "thought": None})
        result = {"schema_version": SCHEMA, "task": self.task, "task_id": self.task_id,
                  "agent_final_answer": answer, "reference_length": int(self.reference_length),
                  "action_history": self.steps}
        path = self.folder / "result.json"
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
        problems = validate(self.folder)
        if problems:
            raise ValueError(f"trajectory violates {SCHEMA}: {problems}")
        return path


def validate(folder: Path) -> list[str]:
    """Checks the v2 README §6 rules and the JSON-schema constraints we rely on."""
    folder = Path(folder)
    problems = []
    try:
        data = json.loads((folder / "result.json").read_text())
    except (OSError, ValueError) as error:
        return [f"result.json unreadable: {error}"]
    allowed = {"schema_version", "task", "task_id", "agent_final_answer", "reference_length", "action_history"}
    if set(data) - allowed:
        problems.append(f"unexpected keys {sorted(set(data) - allowed)}")
    for key in ("schema_version", "task", "task_id", "action_history", "reference_length"):
        if key not in data:
            problems.append(f"missing {key}")
    if problems:
        return problems
    if data["schema_version"] != SCHEMA:
        problems.append("schema_version")
    if not TASK_ID.match(data["task_id"]):
        problems.append("task_id pattern")
    if not isinstance(data["reference_length"], int) or data["reference_length"] < 1:
        problems.append("reference_length")
    steps = data["action_history"]
    if not steps:
        problems.append("empty action_history")
    names = []
    for i, step in enumerate(steps):
        if set(step) - {"step", "screenshot", "url", "action", "action_status", "thought"}:
            problems.append(f"step {i}: unexpected keys")
        if step.get("step") != i:
            problems.append(f"step {i}: index mismatch")
        if "thought" not in step:
            problems.append(f"step {i}: thought key missing")
        name = step.get("screenshot", "")
        if not SCREENSHOT.match(name) or not (folder / "trajectory" / name).exists():
            problems.append(f"step {i}: screenshot {name!r} missing or misnamed")
        names.append(name)
        status = step.get("action_status")
        action = step.get("action", "")
        if not action:
            problems.append(f"step {i}: empty action")
        if status and not action.endswith(f"| {status}"):
            problems.append(f"step {i}: action_status disagrees with suffix")
    if names != sorted(names):
        problems.append("screenshot names do not sort in step order")
    if steps and not steps[-1].get("action", "").startswith("TASK_COMPLETE"):
        problems.append("final step is not TASK_COMPLETE")
    answer = data.get("agent_final_answer")
    if answer is not None and steps:
        tail = steps[-1]["action"].split("TASK_COMPLETE -> ANSWER:", 1)[-1].strip()
        if " ".join(tail.split()) != " ".join(answer.split()):
            problems.append("agent_final_answer differs from TASK_COMPLETE answer")
    return problems
