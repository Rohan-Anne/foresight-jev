"""Task suites: loading, splits, stratified sampling, hashing and schema validation."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "dev", "test")
REQUIRED = {"id", "suite", "app", "template", "split", "generalization", "goal", "eval"}
CHECK_TYPES = {"state", "url", "page", "answer", "judge", "unsupported"}


SUITES = {
    "online_mind2web": "Online-Mind2Web (300 live tasks, WebJudge). Subset v1-100 is the team's frozen test set.",
    "webarena": "WebArena (self-hosted; needs --webarena-config). Not available until hosting exists.",
    "core": "Built-in smoke-test apps. Plumbing/CI only - never report these numbers.",
}


def load_suite(name: str = "core", *, webarena_config: str | None = None, subset: str | None = None) -> list[dict]:
    if name == "core":
        from .core import tasks
        return tasks()
    if name == "online_mind2web":
        from .online_mind2web import load
        return load(subset or "v1-100")
    if name == "webarena":
        from .webarena import load
        if not webarena_config:
            raise ValueError("--webarena-config is required for the webarena suite (see docs/WEBARENA.md)")
        return load(Path(webarena_config))
    raise ValueError(f"Unknown suite {name!r}")


def validate_schema(tasks: list[dict]) -> list[str]:
    problems, seen = [], set()
    for t in tasks:
        missing = REQUIRED - set(t)
        if missing:
            problems.append(f"{t.get('id')}: missing {sorted(missing)}")
            continue
        if t["id"] in seen:
            problems.append(f"{t['id']}: duplicate id")
        seen.add(t["id"])
        if t["split"] not in SPLITS:
            problems.append(f"{t['id']}: bad split {t['split']}")
        if not t["eval"].get("checks"):
            problems.append(f"{t['id']}: no evaluator checks")
        for c in t["eval"].get("checks", []):
            if c.get("type") not in CHECK_TYPES:
                problems.append(f"{t['id']}: unknown check type {c.get('type')}")
    unseen = {t["template"] for t in tasks if t.get("generalization") == "unseen_template"}
    leaked = {t["template"] for t in tasks if t["template"] in unseen and t["split"] != "test"}
    if leaked:
        problems.append(f"unseen templates appear outside test: {sorted(leaked)}")
    return problems


def suite_hash(tasks: list[dict]) -> str:
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()[:16]


def select(tasks, *, split=None, ids=None, apps=None, templates=None, sample=None, seed=0):
    out = [t for t in tasks if (split in (None, "all") or t["split"] == split)
           and (not ids or t["id"] in ids) and (not apps or t["app"] in apps)
           and (not templates or t["template"] in templates)]
    if ids:
        missing = set(ids) - {t["id"] for t in out}
        if missing:
            raise ValueError(f"Unknown or filtered-out task ids: {sorted(missing)}")
    if sample:
        out = stratified_sample(out, sample, seed)
    return out


def stratified_sample(tasks, n, seed=0):
    """Round-robin over templates so a small sample still covers every workflow. Deterministic for a seed."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for t in sorted(tasks, key=lambda t: t["id"]):
        groups[t["template"]].append(t)
    for items in groups.values():
        rng.shuffle(items)
    order = sorted(groups)
    rng.shuffle(order)
    picked = []
    while len(picked) < min(n, len(tasks)):
        for template in order:
            if groups[template] and len(picked) < n:
                picked.append(groups[template].pop())
    return sorted(picked, key=lambda t: t["id"])


def public_view(task: dict) -> dict:
    """The only task information a technique/agent may receive."""
    return {"goal": task["goal"]}
