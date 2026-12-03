"""The contract every overhead-reduction technique implements.

A technique sits between the unmodified Jev agent loop and Jev itself. It can:

* Group A (fewer calls): return a decision WITHOUT calling Jev (prediction, retrieval, caching, action chunks).
* Group B (cheaper calls): change what Jev sees, then call Jev (prune actions, compress page text, trim history).
* Planning: rewrite the goal Jev sees (sub-goals), intercept DONE, and advance a plan.

All model access goes through the functions the harness hands you (`call_jev`, `call_text`, `ctx.llm`) or is
recorded with `ctx.local(...)`. The harness validates every decision against the REAL page before it executes.
Techniques never see task ids, templates, evaluator data, or answers.

Optional capabilities (declare them in `requires`; a runner that cannot provide one refuses to start the technique,
so nothing is ever silently ignored):

* "jev_options"   - `call_jev(req, model="...")` asks a different Jev model tier (cascades, cheaper tiers).
* "action_plans"  - a decision may carry follow-up actions (`plan(...)`); the harness re-resolves each one on the
                    new page and executes it without calling Jev, or drops the rest of the plan.
* "screenshot"    - `request.screenshot` holds the current page screenshot (base64 JPEG).
* "episode_store" - `ctx.store` is a folder that persists across the episodes of one technique within one trial of
                    a campaign (test-time memory). It never contains evaluator verdicts.
* "closed_loop"   - the technique needs real execution feedback (`on_step_result`/`on_episode_end`), i.e. a live
                    runner rather than teacher-forced step-level evaluation.
* "loop"          - a `LoopTechnique` that owns the whole agent loop (see `jevbench.loop.Env`).
"""

import copy
import json
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .metering import LocalMeter, Recorder, purpose

OPERATION_BY_KIND = {"click": "CLICK", "fill": "TYPE_TEXT", "select": "SELECT"}
TERMINAL = {"DONE", "BLOCKED"}
CAPABILITIES = frozenset({"jev_options", "action_plans", "screenshot", "episode_store", "closed_loop", "loop"})
MAX_PLAN = 10   # follow-up actions per plan


@dataclass
class DecisionRequest:
    """What the decision is about. Copies: modifying them never changes the real page or history."""

    page: dict            # {"url","title","text","actions":[{"id","kind","label","role","value",...}], ...}
    goal: str             # the goal Jev will be asked about (a planner may replace it with a sub-goal)
    history: list         # executed steps so far (agent's own record)
    step: int             # decision index within the episode (0-based)
    task_goal: str = ""   # the user's original goal (never changes)
    screenshot: str | None = None   # base64 JPEG; only for techniques that require "screenshot"

    def action(self, action_id):
        return next((a for a in self.page["actions"] if a["id"] == action_id), None)

    def replace(self, **changes) -> "DecisionRequest":
        data = {"page": copy.deepcopy(self.page), "goal": self.goal, "history": copy.deepcopy(self.history),
                "step": self.step, "task_goal": self.task_goal, "screenshot": self.screenshot}
        data.update(changes)
        return DecisionRequest(**data)


def act(action: dict, *, source: str, confidence: float | None = None) -> dict:
    """Decision that executes an observed action without calling Jev (Group A)."""
    kind = action["kind"]
    operation = OPERATION_BY_KIND.get(kind, action["id"].upper())
    return {"choice": action["id"], "operation": operation, "source": source, "confidence": confidence}


def done(*, source: str, confidence: float | None = None) -> dict:
    return {"choice": "DONE", "operation": "DONE", "source": source, "confidence": confidence}


def blocked(*, source: str) -> dict:
    return {"choice": "BLOCKED", "operation": "BLOCKED", "source": source, "confidence": None}


def plan_step(action: dict) -> dict:
    """Page-independent description of an action, re-resolved on whatever page is current when it runs."""
    step = {"kind": action["kind"], "label": action["label"], "role": action.get("role")}
    if action["kind"] == "select":
        step["value"] = action.get("value")
    return step


def plan(actions: list, *, source: str, confidence: float | None = None) -> dict:
    """Execute actions[0] now and queue the rest (requires "action_plans"). Each queued action runs WITHOUT a Jev
    call only if it still resolves to exactly one action on the page at that time; otherwise the rest of the plan
    is dropped and `decide` is called as usual. `continue_plan` can also veto any queued step."""
    if not actions:
        raise ValueError("plan() needs at least one action")
    decision = act(actions[0], source=source, confidence=confidence)
    decision["plan"] = [plan_step(a) for a in actions[1:]]
    return decision


def resolve_plan_step(step: dict, page: dict):
    """The unique action on `page` matching a queued step, or None."""
    hits = [a for a in page["actions"]
            if a["kind"] == step["kind"] and a["label"] == step["label"]
            and (step.get("role") is None or a.get("role") == step["role"])
            and (step["kind"] != "select" or a.get("value") == step.get("value"))]
    return hits[0] if len(hits) == 1 else None


def validate_plan(steps) -> list:
    if not isinstance(steps, list) or len(steps) > MAX_PLAN:
        raise InvalidDecision(f"plan must be a list of at most {MAX_PLAN} steps")
    for step in steps:
        if not (isinstance(step, dict) and isinstance(step.get("kind"), str) and isinstance(step.get("label"), str)):
            raise InvalidDecision(f"plan step {step!r} needs 'kind' and 'label' (use plan_step(action))")
    return steps


_JEV_MODEL_LOCK = threading.Lock()


def allowed_jev_models() -> set | None:
    """JEVBENCH_JEV_MODELS (comma-separated) restricts `call_jev(model=...)`; unset = any model name."""
    from . import config

    raw = config.setting("JEVBENCH_JEV_MODELS")
    return {m.strip() for m in raw.split(",") if m.strip()} if raw else None


def choose_with_options(choose: Callable, request: "DecisionRequest", *, model: str | None = None) -> dict:
    """Call upstream Jev `choose` on a request, optionally with another Jev model tier (still metered: the HTTP
    client is the harness's). The model name is recorded in events.jsonl as `model_requested`."""
    if model is None:
        return choose(request.page, request.goal, request.history)
    allowed = allowed_jev_models()
    if not isinstance(model, str) or (allowed is not None and model not in allowed):
        raise InvalidDecision(f"Jev model {model!r} is not allowed (JEVBENCH_JEV_MODELS={sorted(allowed or [])})")
    with _JEV_MODEL_LOCK:
        previous = os.environ.get("TYPESAFE_MODEL")
        os.environ["TYPESAFE_MODEL"] = model
        try:
            return choose(request.page, request.goal, request.history)
        finally:
            if previous is None:
                os.environ.pop("TYPESAFE_MODEL", None)
            else:
                os.environ["TYPESAFE_MODEL"] = previous


@dataclass
class EpisodeInfo:
    goal: str
    start_url: str
    first_page: dict


@dataclass
class Context:
    """Services the harness gives a technique."""

    config: dict
    recorder: Recorder
    llm_impl: Callable[..., Any]
    resources: Path
    seed: int
    # What the running harness supports (see CAPABILITIES). Runners that predate a feature pass nothing.
    capabilities: frozenset = frozenset()
    # Folder persisting across episodes (only with "episode_store").
    store: Path | None = None
    rng: random.Random = field(init=False)
    local: LocalMeter = field(init=False)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.local = LocalMeter(self.recorder)

    def llm(self, messages, *, model=None, json_mode=True, max_tokens=512, temperature=0, tag="aux", **extra):
        """Metered OpenAI-compatible chat call to the auxiliary model. Returns the parsed response dict."""
        with purpose(tag if tag.startswith("aux") else "aux:" + tag):
            return self.llm_impl(messages, model=model, json_mode=json_mode, max_tokens=max_tokens,
                                 temperature=temperature, **extra)

    def log(self, event: str, **data):
        self.recorder.emit("technique", name=event, **data)


class Technique:
    """Override what you need. The default implementation is exactly the Jev baseline."""

    name = "baseline"
    version = "1"
    # Declare which group you belong to; used for reporting only.
    group = "baseline"   # "A" (fewer calls), "B" (cheaper calls), "planner", "baseline"
    # Optional capabilities this technique needs (see CAPABILITIES). Empty = runs on every runner.
    requires: frozenset = frozenset()

    def __init__(self, ctx: Context):
        unknown = set(self.requires) - CAPABILITIES
        if unknown:
            raise UnsupportedTechnique(f"{self.name} requires unknown capabilities {sorted(unknown)}")
        missing = set(self.requires) - set(ctx.capabilities)
        if missing:
            raise UnsupportedTechnique(
                f"Technique {self.name!r} requires {sorted(missing)}, which this runner does not support "
                f"(it supports {sorted(ctx.capabilities) or 'none'}). Use `./jb run` (live campaigns) instead.")
        self.ctx = ctx

    def on_episode_start(self, info: EpisodeInfo) -> None:
        pass

    def decide(self, request: DecisionRequest, call_jev: Callable[[DecisionRequest], dict]) -> dict:
        return call_jev(request)

    def fill_text(self, context: dict, call_text: Callable[[dict], tuple]) -> tuple:
        """Value for a TYPE_TEXT action. `context` is upstream's field_context dict. Returns (value, helper_info)."""
        return call_text(context)

    def final_answer(self, context: dict, call_answer: Callable[[dict], tuple]) -> tuple:
        """Option-B answer step (live suites, WebArena). `context` = task, final page, actions. (answer, info)."""
        return call_answer(context)

    def continue_plan(self, step: dict, action: dict, request: DecisionRequest) -> bool:
        """Before a queued plan step runs: `step` as queued, `action` as resolved on the current page. Return False
        to drop the rest of the plan and decide normally (requires "action_plans")."""
        return True

    def on_step_result(self, step: dict) -> None:
        """Called after each executed action with the history entry (page_changed, url, ...)."""

    def on_episode_end(self, outcome: dict) -> None:
        """Agent-side outcome only (status, steps). The evaluator's verdict is never revealed to techniques."""


class LoopTechnique(Technique):
    """Owns the whole agent loop. Implement `run_episode(env)`; see `jevbench.loop.Env` for what `env` offers.

    The harness still owns everything that makes results comparable: every model call is metered, every action is
    validated against the real page and executed by Jev's own executor, safety filtering and budgets apply, and
    the evaluator's verdict is never visible. Only live campaigns (`./jb run`) can run loop techniques."""

    requires = frozenset({"loop"})

    def run_episode(self, env) -> None:
        raise NotImplementedError

    def decide(self, request, call_jev):   # pragma: no cover - loop techniques never use the decide path
        raise InvalidDecision("LoopTechnique decides inside run_episode")


class InvalidDecision(RuntimeError):
    pass


class UnsupportedTechnique(RuntimeError):
    pass


def normalize_decision(decision: Any, real_page: dict) -> dict:
    """Validate a technique's decision against the real observed page and complete the fields the agent uses."""
    if not isinstance(decision, dict) or "choice" not in decision:
        raise InvalidDecision(f"Technique returned {type(decision).__name__}, expected a decision dict")
    choice = decision["choice"]
    real_ids = {a["id"]: a for a in real_page["actions"]}
    if choice not in TERMINAL and choice not in real_ids:
        raise InvalidDecision(f"Decision chose {choice!r}, which is not an action on the current page")
    out = dict(decision)
    if choice in real_ids:
        expected = OPERATION_BY_KIND.get(real_ids[choice]["kind"], choice.upper())
        if out.get("operation") not in (None, expected):
            raise InvalidDecision(f"Operation {out.get('operation')!r} does not match action kind for {choice!r}")
        out["operation"] = expected
    else:
        out["operation"] = choice
    out.setdefault("source", "jev")
    out.setdefault("confidence", None)
    out.setdefault("target", None)
    out.setdefault("latency_ms", 0)
    out.setdefault("usage", {})
    out.setdefault("raw_answers", {})
    out.setdefault("model", out["source"])
    probabilities = dict(out.get("probabilities") or {})
    probabilities.setdefault(choice, out["confidence"])
    out["probabilities"] = probabilities
    return out


def validate_request(request: DecisionRequest, real_page: dict) -> None:
    """Group B may remove or reword actions, never invent ones the executor cannot resolve."""
    real = {a["id"]: a for a in real_page["actions"]}
    for action in request.page.get("actions", []):
        original = real.get(action.get("id"))
        if original is None:
            raise InvalidDecision(f"Request offers action {action.get('id')!r} that is not on the real page")
        for key in ("kind", "node", "value") if action.get("kind") == "select" else ("kind", "node"):
            if action.get(key) != original.get(key):
                raise InvalidDecision(f"Request changed {key!r} of action {action['id']!r}")


def load_technique(spec: str):
    """`baseline`, a built-in name (`prune_actions`), or `path/to/file.py:ClassName` / `package.module:ClassName`."""
    import importlib
    import importlib.util

    if ":" not in spec:
        module = importlib.import_module(f"jevbench.techniques.{spec}")
        classes = [v for v in vars(module).values()
                   if isinstance(v, type) and issubclass(v, Technique) and v.__module__ == module.__name__
                   and v is not LoopTechnique]
        if len(classes) != 1:
            raise ValueError(f"Built-in technique module {spec!r} must define exactly one Technique subclass")
        return classes[0]
    location, class_name = spec.rsplit(":", 1)
    if location.endswith(".py"):
        path = Path(location).resolve()
        module_spec = importlib.util.spec_from_file_location(f"jevbench_user_{path.stem}", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    cls = getattr(module, class_name)
    if not (isinstance(cls, type) and issubclass(cls, Technique)):
        raise TypeError(f"{spec} is not a jevbench Technique subclass")
    return cls


def technique_source_hash(spec: str) -> str:
    import hashlib
    import inspect

    cls = load_technique(spec)
    try:
        source = inspect.getsource(inspect.getmodule(cls))
    except (OSError, TypeError):
        source = json.dumps([cls.__module__, cls.__name__, cls.version])
    return hashlib.sha256(source.encode()).hexdigest()[:16]
