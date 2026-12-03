"""EXAMPLE Group A technique (fewer calls): replay Jev's own choices from successful TRAIN-split episodes.

Mechanics template for retrieval-based trajectory prediction (Rohan/Anant). Not a tuned method.

Memory is built offline with `jevbench memory build <train-campaign> --out resources/memory.json`, which only
reads successful episodes from the train split. At decision time:
  key = (masked goal intent, page title, observed control schema)
  if the key was seen with ONE consistent action, and that action exists exactly once on the current page,
  execute it without calling Jev; otherwise fall back to Jev.
Config: {"memory": "memory.json", "min_support": 2}
"""

import hashlib
import json
import re

from ..technique import Technique, act


def intent(goal: str) -> str:
    masked = re.sub(r'"[^"]*"', "<Q>", goal.lower())
    masked = re.sub(r"[\w.+-]+@[\w.-]+", "<EMAIL>", masked)
    masked = re.sub(r"\d+", "<N>", masked)
    return " ".join(masked.split()[:3])


def schema_key(page) -> str:
    schema = sorted({(a["kind"], a.get("role", "")) for a in page["actions"] if a["kind"] in ("fill", "click", "select")})
    raw = json.dumps([page.get("title", ""), schema])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def key_for(goal, page):
    return f"{intent(goal)}|{schema_key(page)}"


class MemoryReplay(Technique):
    name = "memory_replay"
    version = "1"
    group = "A"

    def __init__(self, ctx):
        super().__init__(ctx)
        path = ctx.resources / ctx.config.get("memory", "memory.json")
        self.memory = json.loads(path.read_text())["entries"] if path.exists() else {}
        self.min_support = int(ctx.config.get("min_support", 2))
        if not path.exists():
            ctx.log("memory_missing", path=str(path))

    def decide(self, request, call_jev):
        with self.ctx.local("memory_replay.lookup"):
            entry = self.memory.get(key_for(request.task_goal, request.page))
            target = None
            if entry and entry["support"] >= self.min_support and len(entry["actions"]) == 1:
                kind, label = entry["actions"][0]
                hits = [a for a in request.page["actions"] if a["kind"] == kind and a["label"] == label]
                target = hits[0] if len(hits) == 1 else None
        if target is not None:
            return act(target, source="memory", confidence=None)
        return call_jev(request)


def build(episode_dirs, out_path):
    """Build memory from successful TRAIN episodes (each a folder with result.json and steps.jsonl)."""
    entries = {}
    used = 0
    for folder in episode_dirs:
        result = json.loads((folder / "result.json").read_text())
        if result.get("split") != "train" or not result.get("success") or result.get("warmup"):
            continue
        used += 1
        for line in (folder / "steps.jsonl").read_text().splitlines():
            step = json.loads(line)
            choice = step["decision"]["choice"]
            action = next((a for a in step["page"]["actions"] if a["id"] == choice), None)
            if action is None:
                continue
            key = key_for(step["task_goal"], step["page"])
            entry = entries.setdefault(key, {"support": 0, "actions": []})
            entry["support"] += 1
            pair = [action["kind"], action["label"]]
            if pair not in entry["actions"]:
                entry["actions"].append(pair)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source_episodes": used, "entries": entries}, indent=1))
    return used, len(entries)
